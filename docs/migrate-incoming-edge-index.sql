-- Run in autocommit mode against the graph schema, outside a transaction block.
CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_edges_target_weight
    ON memory_edges (target_id, weight DESC);
