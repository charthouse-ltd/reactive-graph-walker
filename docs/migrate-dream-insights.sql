-- Optional one-time migration for existing installations.
-- Run with psql -X -v allowed_personas=persona_a,persona_b -f docs/migrate-dream-insights.sql.
-- An empty allowlist applies the source quarantine alone.
\set ON_ERROR_STOP on
\if :{?allowed_personas}
\else
\set allowed_personas ''
\endif

BEGIN;
SELECT set_config('rgw.migration_allowed_personas', :'allowed_personas', true);

DELETE FROM memory_edges e
USING memory_vectors source, memory_vectors target
WHERE e.edge_type = 'dream_insight' AND source.id = e.source_id AND target.id = e.target_id
  AND (
    lower(trim(source.source_type)) LIKE 'trade%'
    OR lower(trim(target.source_type)) LIKE 'trade%'
    OR lower(trim(source.source_type)) IN ('oracle_consultation', 'mistake_lesson')
    OR lower(trim(target.source_type)) IN ('oracle_consultation', 'mistake_lesson')
    OR (
      current_setting('rgw.migration_allowed_personas') <> ''
      AND EXISTS (
        SELECT 1 FROM (VALUES (source.persona), (target.persona)) AS endpoint(persona)
        WHERE NOT EXISTS (
          SELECT 1 FROM unnest(string_to_array(current_setting('rgw.migration_allowed_personas'), ',')) AS allowed(persona)
          WHERE nullif(lower(trim(allowed.persona)), '') = lower(trim(endpoint.persona))
        )
      )
    )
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
