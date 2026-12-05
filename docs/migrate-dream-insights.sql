-- Optional one-time migration for existing installations.
-- Run with psql -X -v allowed_personas=persona_a,persona_b -f docs/migrate-dream-insights.sql.
-- Optionally pass -v excluded_personas=retired_persona. An empty allowlist keeps shared and tagged rows in scope.
\set ON_ERROR_STOP on
\if :{?allowed_personas}
\else
\set allowed_personas ''
\endif

\if :{?excluded_personas}
\else
\set excluded_personas ''
\endif

BEGIN;
WITH scope AS (
    SELECT ARRAY(SELECT lower(trim(label)) FROM unnest(string_to_array(:'allowed_personas', ',')) label
                 WHERE trim(label) <> '') AS allowed,
           ARRAY(SELECT lower(trim(label)) FROM unnest(string_to_array(:'excluded_personas', ',')) label
                 WHERE trim(label) <> '') AS excluded
)
DELETE FROM memory_edges e
USING memory_vectors source, memory_vectors target, scope
WHERE e.edge_type = 'dream_insight' AND source.id = e.source_id AND target.id = e.target_id
  AND EXISTS (
    SELECT 1 FROM (VALUES (source.persona, source.source_type), (target.persona, target.source_type))
    AS endpoint(persona, source_type)
    WHERE lower(trim(endpoint.source_type)) LIKE 'trade%'
       OR lower(trim(endpoint.source_type)) IN
          ('oracle_consultation', 'mistake_lesson', 'negotiation', 'capture', 'brain_dump')
       OR lower(trim(endpoint.persona)) = ANY(scope.excluded)
       OR (cardinality(scope.allowed) > 0 AND COALESCE(trim(endpoint.persona), '') <> ''
           AND lower(trim(endpoint.persona)) <> ALL(scope.allowed))
  );

-- Keep existing analogies and a single canonical copy of a legacy pair.
DELETE FROM memory_edges legacy
USING memory_edges other
WHERE legacy.edge_type = 'dream_insight'
  AND least(legacy.source_id, legacy.target_id) = least(other.source_id, other.target_id)
  AND greatest(legacy.source_id, legacy.target_id) = greatest(other.source_id, other.target_id)
  AND (other.edge_type = 'analogous_to' OR (other.edge_type = 'dream_insight' AND other.id < legacy.id));

UPDATE memory_edges
SET edge_type = 'analogous_to',
    weight = least(weight, 0.25)
WHERE edge_type = 'dream_insight';
COMMIT;
