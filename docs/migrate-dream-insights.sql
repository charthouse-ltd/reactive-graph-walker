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
CREATE TEMP TABLE scoped_dream_edges ON COMMIT DROP AS
WITH scope AS (
    SELECT ARRAY(SELECT lower(trim(label)) FROM unnest(string_to_array(:'allowed_personas', ',')) label
                 WHERE trim(label) <> '') AS allowed,
           ARRAY(SELECT lower(trim(label)) FROM unnest(string_to_array(:'excluded_personas', ',')) label
                 WHERE trim(label) <> '') AS excluded
), endpoints AS (
    SELECT e.id,
           COALESCE(lower(trim(source.persona)), '') AS source_persona,
           COALESCE(lower(trim(target.persona)), '') AS target_persona,
           lower(trim(source.source_type)) AS source_type,
           lower(trim(target.source_type)) AS target_type
    FROM memory_edges e
    JOIN memory_vectors source ON source.id = e.source_id
    JOIN memory_vectors target ON target.id = e.target_id
    WHERE e.edge_type = 'dream_insight'
)
SELECT id,
       cardinality(scope.allowed) = 0 OR
           (source_persona = '' OR source_persona = ANY(scope.allowed)) AND
           (target_persona = '' OR target_persona = ANY(scope.allowed)) AS included,
       source_persona = ANY(scope.excluded) OR target_persona = ANY(scope.excluded) AS excluded,
       EXISTS (
           SELECT 1 FROM (VALUES (source_type), (target_type)) AS endpoint(kind)
           WHERE kind LIKE 'trade%' OR kind IN
              ('oracle_consultation', 'mistake_lesson', 'negotiation', 'capture', 'brain_dump')
       ) AS quarantined
FROM endpoints CROSS JOIN scope;

DELETE FROM memory_edges e
USING scoped_dream_edges scope
WHERE e.id = scope.id AND (scope.excluded OR (scope.included AND scope.quarantined));

-- Keep an existing association, or one canonical legacy edge for each pair.
DELETE FROM memory_edges legacy
USING scoped_dream_edges scope, memory_edges other
WHERE legacy.id = scope.id AND scope.included
  AND least(legacy.source_id, legacy.target_id) = least(other.source_id, other.target_id)
  AND greatest(legacy.source_id, legacy.target_id) = greatest(other.source_id, other.target_id)
  AND (other.edge_type IN ('analogous_to', 'verified_bridge', 'contradicts')
       OR (other.edge_type = 'dream_insight' AND other.id < legacy.id));

UPDATE memory_edges e
SET edge_type = 'analogous_to',
    weight = least(e.weight, 0.25)
FROM scoped_dream_edges scope
WHERE e.id = scope.id AND scope.included;
COMMIT;
