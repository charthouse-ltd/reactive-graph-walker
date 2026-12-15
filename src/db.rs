//! Database connection and queries for the unified graph model.

use sqlx::{postgres::PgPoolOptions, PgPool, Row};

/// Graph statistics
pub struct GraphStats {
    pub nodes: i64,
    pub edges: i64,
}

/// A memory node in the graph
#[derive(Debug, Clone)]
pub struct MemoryNode {
    pub id: i32,
    pub domain: String,
    pub valence: f32,
    pub arousal: f32,
    pub importance: f32,
    pub access_count: i32,
    pub embedding: Option<Vec<f32>>,
}

/// An edge between two memory nodes
#[derive(Debug, Clone)]
pub struct MemoryEdge {
    pub id: i32,
    pub source_id: i32,
    pub target_id: i32,
    pub edge_type: String,
    pub weight: f32,
    pub emotional_charge: f32,
    pub traversal_count: i32,
}

/// A knowledge vector — immutable reference material from the compendium.
/// Walkers cross-reference these to ground cognition in verified truth.
#[derive(Debug, Clone)]
pub struct KnowledgeNode {
    pub id: i32,
    pub skill_name: String,
    pub layer: String,
    pub title: String,
}

/// Connect to PostgreSQL
pub async fn connect(url: &str) -> Result<PgPool, sqlx::Error> {
    PgPoolOptions::new()
        .max_connections(16)
        .connect(url)
        .await
}

/// Get graph statistics
pub async fn graph_stats(pool: &PgPool) -> Result<GraphStats, sqlx::Error> {
    let nodes: Option<i64> = sqlx::query_scalar("SELECT COUNT(*) FROM memory_vectors")
        .fetch_one(pool)
        .await?;

    let edges: Option<i64> = sqlx::query_scalar("SELECT COUNT(*) FROM memory_edges")
        .fetch_optional(pool)
        .await?
        .unwrap_or(Some(0));

    Ok(GraphStats {
        nodes: nodes.unwrap_or(0),
        edges: edges.unwrap_or(0),
    })
}

/// Get edges from a node (outgoing + incoming treated as bidirectional)
pub async fn edges_from(pool: &PgPool, node_id: i32) -> Result<Vec<MemoryEdge>, sqlx::Error> {
    let rows = sqlx::query(
        "SELECT id, source_id, target_id, edge_type, \
         COALESCE(weight, 0.5)::real as weight, COALESCE(emotional_charge, 0.0)::real as emotional_charge, \
         COALESCE(traversal_count, 0) as traversal_count \
         FROM memory_edges \
         WHERE source_id = $1 OR target_id = $1 \
         ORDER BY weight DESC \
         LIMIT 20"
    )
    .bind(node_id)
    .fetch_all(pool)
    .await?;

    rows.iter().map(|r| Ok(MemoryEdge {
        id: r.try_get("id")?,
        source_id: r.try_get("source_id")?,
        target_id: r.try_get("target_id")?,
        edge_type: r.try_get("edge_type")?,
        weight: r.try_get("weight")?,
        emotional_charge: r.try_get("emotional_charge")?,
        traversal_count: r.try_get("traversal_count")?,
    })).collect()
}

/// Get a node by ID (lightweight — no embedding)
pub async fn get_node(pool: &PgPool, id: i32) -> Result<Option<MemoryNode>, sqlx::Error> {
    let row = sqlx::query(
        "SELECT id, COALESCE(domain, '') as domain, \
         COALESCE(valence, 0.0)::real as valence, COALESCE(arousal, 0.5)::real as arousal, \
         COALESCE(importance, 5.0)::real as importance, COALESCE(access_count, 0) as access_count \
         FROM memory_vectors WHERE id = $1"
    )
    .bind(id)
    .fetch_optional(pool)
    .await?;

    row.map(|r| Ok(MemoryNode {
        id: r.try_get("id")?,
        domain: r.try_get("domain")?,
        valence: r.try_get("valence")?,
        arousal: r.try_get("arousal")?,
        importance: r.try_get("importance")?,
        access_count: r.try_get("access_count")?,
        embedding: None,
    })).transpose()
}

/// Get seed nodes — high importance, recently accessed
pub async fn seed_nodes(pool: &PgPool, limit: i32) -> Result<Vec<i32>, sqlx::Error> {
    let rows = sqlx::query_scalar::<_, i32>(
        "SELECT id FROM memory_vectors \
         WHERE importance >= 4.0 \
         ORDER BY access_count DESC \
         LIMIT $1"
    )
    .bind(limit)
    .fetch_all(pool)
    .await?;

    Ok(rows)
}

/// Strengthen an edge after traversal (the walk changes the graph)
pub async fn strengthen_edge(pool: &PgPool, edge_id: i32, delta: f32) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE memory_edges SET \
         weight = LEAST(1.0, weight + $1), \
         traversal_count = traversal_count + 1, \
         last_traversed = NOW() \
         WHERE id = $2"
    )
    .bind(delta)
    .bind(edge_id)
    .execute(pool)
    .await?;
    Ok(())
}

/// Batch strengthen multiple edges
/// Apply a per-edge weight delta in one statement (Hebbian: each edge gets
/// its OWN accumulated delta). Weights are capped at 1.0.
pub async fn strengthen_edges_each(pool: &PgPool, deltas: &[(i32, f32)]) -> Result<(), sqlx::Error> {
    if deltas.is_empty() {
        return Ok(());
    }
    let ids: Vec<i32> = deltas.iter().map(|(id, _)| *id).collect();
    let ds: Vec<f32> = deltas.iter().map(|(_, d)| *d).collect();
    sqlx::query(
        "UPDATE memory_edges AS e SET \
         weight = LEAST(1.0, e.weight + v.delta), \
         traversal_count = e.traversal_count + 1, \
         last_traversed = NOW() \
         FROM unnest($1::int4[], $2::real[]) AS v(id, delta) \
         WHERE e.id = v.id"
    )
    .bind(&ids)
    .bind(&ds)
    .execute(pool)
    .await?;
    Ok(())
}

/// Top `k` nodes of a domain by importance: the targets a tension pulse for a
/// prediction in that domain is aimed at. Deterministic tie-break on id.
pub async fn top_nodes_in_domain(pool: &PgPool, domain: &str, k: i64) -> Result<Vec<i32>, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT id FROM memory_vectors WHERE domain = $1 ORDER BY importance DESC, id ASC LIMIT $2",
    )
    .bind(domain)
    .bind(k)
    .fetch_all(pool)
    .await
}

/// Ids of the nodes nearest to `embedding` within `max_distance` (cosine).
/// Selects only `id`, so it works on both the backends' schema and RGW's own.
pub async fn nearest_node_ids(pool: &PgPool, embedding: &[f32], limit: i64, max_distance: f32) -> Result<Vec<i32>, sqlx::Error> {
    let emb_str = format!("[{}]", embedding.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","));
    sqlx::query_scalar(
        "SELECT id FROM memory_vectors \
         WHERE embedding IS NOT NULL AND embedding <=> $1::vector < $2 \
         ORDER BY embedding <=> $1::vector LIMIT $3",
    )
    .bind(&emb_str)
    .bind(max_distance)
    .bind(limit)
    .fetch_all(pool)
    .await
}

/// `(id, cosine similarity)` of the nodes nearest to `embedding`, most similar first.
/// The ORDER BY is the bare distance, as in `find_similar_nodes`, so a vector index stays usable;
/// `plan_seeds` breaks ties by id. Selects only `id`, so it works on the backends' schema and the test
/// schema alike. Errors (for example on a dimension mismatch) are returned, not hidden.
pub async fn similar_node_ids(pool: &PgPool, embedding: &[f32], limit: i64) -> Result<Vec<(i32, f32)>, sqlx::Error> {
    let emb_str = format!("[{}]", embedding.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","));
    let rows = sqlx::query(
        "SELECT id, (1.0 - (embedding <=> $1::vector))::real AS similarity \
         FROM memory_vectors \
         WHERE embedding IS NOT NULL \
         ORDER BY embedding <=> $1::vector \
         LIMIT $2",
    )
    .bind(&emb_str)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    rows.iter().map(|r| Ok((r.try_get("id")?, r.try_get("similarity")?))).collect()
}

/// Number of edges touching each id (0 for an id with none, or one that does not exist).
pub async fn node_degrees(pool: &PgPool, ids: &[i32]) -> Result<std::collections::HashMap<i32, u32>, sqlx::Error> {
    if ids.is_empty() {
        return Ok(std::collections::HashMap::new());
    }
    let rows = sqlx::query(
        "SELECT n.id AS id, count(e.id) AS degree \
         FROM unnest($1::int4[]) AS n(id) \
         LEFT JOIN memory_edges e ON e.source_id = n.id OR e.target_id = n.id \
         GROUP BY n.id",
    )
    .bind(ids)
    .fetch_all(pool)
    .await?;
    rows
        .iter()
        .map(|r| {
            let degree: i64 = r.try_get("degree")?;
            Ok((r.try_get::<i32, _>("id")?, degree.max(0) as u32))
        })
        .collect()
}

/// Degree at percentile `pct` (0..1) over all nodes that have an edge; 0 for an empty graph.
pub async fn degree_at_percentile(pool: &PgPool, pct: f64) -> Result<i64, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT COALESCE(percentile_disc($1) WITHIN GROUP (ORDER BY d), 0)::int8 \
         FROM (SELECT count(*) AS d \
               FROM (SELECT source_id AS id FROM memory_edges \
                     UNION ALL SELECT target_id FROM memory_edges) x \
               GROUP BY id) y",
    )
    .bind(pct.clamp(0.0, 1.0))
    .fetch_one(pool)
    .await
}

/// Create a new edge between two nodes. Returns the edge ID.
/// This is how the graph GROWS — new connections form from:
/// - Walker discovering cross-domain similarity
/// - Memory compression reinforcing patterns
/// - Web content linking to existing knowledge
pub async fn create_edge(
    pool: &PgPool,
    source_id: i32,
    target_id: i32,
    edge_type: &str,
    weight: f32,
    emotional_charge: f32,
) -> Result<i32, sqlx::Error> {
    let row = sqlx::query(
        "INSERT INTO memory_edges (source_id, target_id, edge_type, weight, emotional_charge, \
         traversal_count, last_traversed, created_at) \
         VALUES ($1, $2, $3, $4, $5, 0, NOW(), NOW()) \
         ON CONFLICT (source_id, target_id, edge_type) \
         DO UPDATE SET weight = LEAST(1.0, memory_edges.weight + $4 * 0.5), \
                       last_traversed = NOW() \
         RETURNING id"
    )
    .bind(source_id)
    .bind(target_id)
    .bind(edge_type)
    .bind(weight)
    .bind(emotional_charge)
    .fetch_one(pool)
    .await?;

    row.try_get("id")
}

/// Synaptic pruning: decay edges that haven't been traversed recently.
/// Edges lose weight over time. Dead edges (weight ≤ 0.01) are deleted.
/// This prevents the graph from becoming a dense hairball.
pub async fn prune_edges(pool: &PgPool, decay_per_day: f32, min_weight: f32) -> Result<(i64, i64), sqlx::Error> {
    // 1. Decay: reduce weight of edges not traversed in the last day
    let decayed = sqlx::query(
        "UPDATE memory_edges SET weight = GREATEST($1, weight - $2) \
         WHERE last_traversed < NOW() - INTERVAL '1 day' \
         AND weight > $1"
    )
    .bind(min_weight)
    .bind(decay_per_day)
    .execute(pool)
    .await?
    .rows_affected() as i64;

    // 2. Delete: remove edges below minimum weight (forgotten)
    let deleted = sqlx::query(
        "DELETE FROM memory_edges WHERE weight <= $1"
    )
    .bind(min_weight)
    .execute(pool)
    .await?
    .rows_affected() as i64;

    Ok((decayed, deleted))
}

/// The host application owns memory node content. Retained for source compatibility, but disabled.
pub async fn create_memory_node(
    _pool: &PgPool, _content: &str, _domain: &str, _embedding: &[f32],
    _importance: f32, _valence: f32, _arousal: f32,
) -> Result<i32, sqlx::Error> {
    Err(sqlx::Error::Protocol("memory node creation is disabled; host owns node content".into()))
}

/// Update an existing node's embedding (memory reconsolidation).
/// When the self-model's understanding of a concept changes,
/// the embedding should drift to reflect the new understanding.
pub async fn update_node_embedding(
    pool: &PgPool,
    node_id: i32,
    embedding: &[f32],
) -> Result<(), sqlx::Error> {
    let emb_str = format!(
        "[{}]",
        embedding.iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );

    sqlx::query(
        "UPDATE memory_vectors SET embedding = $1::vector, updated_at = NOW() WHERE id = $2"
    )
    .bind(&emb_str)
    .bind(node_id)
    .execute(pool)
    .await?;

    tracing::debug!("[db] Updated embedding for node {}", node_id);
    Ok(())
}

/// Find nodes with embeddings similar to the given vector.
/// Uses pgvector's cosine distance operator (<=>).
/// Returns (node_id, similarity_score) ordered by most similar.
pub async fn find_similar_nodes(
    pool: &PgPool,
    embedding: &[f32],
    limit: i32,
    threshold: f32,  // max cosine distance (0 = identical, 2 = opposite)
) -> Result<Vec<(i32, f32, String)>, sqlx::Error> {
    let emb_str = format!(
        "[{}]",
        embedding.iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>()
            .join(",")
    );

    let rows = sqlx::query(
        "SELECT id, (1.0 - (embedding <=> $1::vector))::real AS similarity, \
                COALESCE(document, '') AS content \
         FROM memory_vectors \
         WHERE embedding IS NOT NULL \
           AND embedding <=> $1::vector < $2 \
         ORDER BY embedding <=> $1::vector \
         LIMIT $3"
    )
    .bind(&emb_str)
    .bind(threshold)
    .bind(limit)
    .fetch_all(pool)
    .await?;

    rows.iter().map(|r| Ok((r.try_get("id")?, r.try_get("similarity")?, r.try_get("content")?))).collect()
}

/// [`find_similar_nodes`] for text that is going into a prompt: rows whose
/// `source_type` is in `excluded` are skipped, with the same case- and
/// whitespace-insensitive rule as the walk narrative (a NULL source type is
/// skipped too). A schema without that column, or an empty list, is unfiltered.
pub async fn find_similar_documents(
    pool: &PgPool,
    embedding: &[f32],
    limit: i32,
    threshold: f32,
    excluded: &[String],
) -> Result<Vec<(i32, f32, String)>, sqlx::Error> {
    let has_source_type: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM pg_attribute \
         WHERE attrelid = to_regclass('memory_vectors') AND attname = 'source_type' AND NOT attisdropped)",
    )
    .fetch_one(pool)
    .await?;
    if !has_source_type || excluded.is_empty() {
        return find_similar_nodes(pool, embedding, limit, threshold).await;
    }
    let emb_str = format!(
        "[{}]",
        embedding.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(",")
    );
    let rows = sqlx::query(
        "SELECT id, (1.0 - (embedding <=> $1::vector))::real AS similarity, \
                COALESCE(document, '') AS content \
         FROM memory_vectors \
         WHERE embedding IS NOT NULL \
           AND embedding <=> $1::vector < $2 \
           AND lower(trim(source_type)) <> ALL($4) \
         ORDER BY embedding <=> $1::vector \
         LIMIT $3",
    )
    .bind(&emb_str)
    .bind(threshold)
    .bind(limit)
    .bind(excluded)
    .fetch_all(pool)
    .await?;

    rows.iter().map(|r| Ok((r.try_get("id")?, r.try_get("similarity")?, r.try_get("content")?))).collect()
}

/// Update node metadata (importance, access_count, valence, arousal).
pub async fn bump_node(
    pool: &PgPool,
    node_id: i32,
    importance_delta: f32,
    valence_delta: f32,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE memory_vectors SET \
         importance = LEAST(10.0, GREATEST(0.0, importance + $1)), \
         valence = LEAST(1.0, GREATEST(-1.0, valence + $2)), \
         access_count = access_count + 1, \
         updated_at = NOW() \
         WHERE id = $3"
    )
    .bind(importance_delta)
    .bind(valence_delta)
    .bind(node_id)
    .execute(pool)
    .await?;

    Ok(())
}

/// Synaptic node pruning: remove nodes with importance below threshold,
/// or nodes that haven't been accessed in a long time.
pub async fn prune_nodes(pool: &PgPool, min_importance: f32, days_untouched: i32) -> Result<i64, sqlx::Error> {
    let deleted = sqlx::query(
        "DELETE FROM memory_vectors \
         WHERE (importance < $1 AND access_count < 3) \
            OR (updated_at < NOW() - ($2 || ' days')::INTERVAL AND importance < 2.0)"
    )
    .bind(min_importance)
    .bind(days_untouched)
    .execute(pool)
    .await?
    .rows_affected() as i64;

    if deleted > 0 {
        tracing::info!("[db] Pruned {} low-importance/stale nodes", deleted);
    }
    Ok(deleted)
}

/// Save self-model state to database (persistence across restarts)
pub async fn save_self_model(pool: &PgPool, model: &crate::core::SelfModel) -> Result<(), sqlx::Error> {
    let json_str = serde_json::to_string(model).map_err(|e| sqlx::Error::Encode(Box::new(e)))?;
    sqlx::query(
        "INSERT INTO runtime_settings (key, value, description, category, updated_at) \
         VALUES ('rgw_self_model', $1, 'RGW self-model snapshot', 'rgw', NOW()) \
         ON CONFLICT (key) DO UPDATE SET value = $1, updated_at = NOW()"
    )
    .bind(&json_str)
    .execute(pool)
    .await?;
    Ok(())
}

/// Load self-model state from database (restore on startup)
pub async fn load_self_model(pool: &PgPool) -> Result<Option<crate::core::SelfModel>, sqlx::Error> {
    let row: Option<(String,)> = sqlx::query_as(
        "SELECT value FROM runtime_settings WHERE key = 'rgw_self_model'"
    )
    .fetch_optional(pool)
    .await?;

    decode_self_model(row.map(|(s,)| s))
}

/// Get detailed graph stats for API
pub async fn detailed_stats(pool: &PgPool) -> Result<serde_json::Value, sqlx::Error> {
    let stats = graph_stats(pool).await?;

    let edge_types: Vec<(String, i64, f64)> = sqlx::query_as(
        "SELECT edge_type, COUNT(*)::bigint, AVG(weight)::float8 \
         FROM memory_edges GROUP BY edge_type ORDER BY COUNT(*) DESC"
    )
    .fetch_all(pool)
    .await?;

    let domain_dist: Vec<(String, i64)> = sqlx::query_as(
        "SELECT COALESCE(domain, 'unknown'), COUNT(*)::bigint \
         FROM memory_vectors GROUP BY domain ORDER BY COUNT(*) DESC LIMIT 15"
    )
    .fetch_all(pool)
    .await?;

    Ok(serde_json::json!({
        "nodes": stats.nodes,
        "edges": stats.edges,
        "avg_edges_per_node": stats.edges as f64 / stats.nodes.max(1) as f64,
        "edge_types": edge_types.iter().map(|(t, c, w)| serde_json::json!({
            "type": t, "count": c, "avg_weight": w
        })).collect::<Vec<_>>(),
        "domain_distribution": domain_dist.iter().map(|(d, c)| (d.clone(), *c)).collect::<std::collections::HashMap<_, _>>(),
    }))
}

/// Find knowledge vectors matching a domain (skill_name).
/// Used by walkers to cross-reference memory nodes against immutable
/// reference material — grounding cognition in verified truth.
pub async fn find_knowledge_by_domain(
    pool: &PgPool,
    domain: &str,
    limit: i32,
) -> Result<Vec<KnowledgeNode>, sqlx::Error> {
    if domain.is_empty() {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(
        "SELECT id, skill_name, layer, COALESCE(title, '') as title \
         FROM knowledge_vectors \
         WHERE skill_name = $1 \
         LIMIT $2"
    )
    .bind(domain)
    .bind(limit)
    .fetch_all(pool)
    .await?;

    rows.iter().map(|r| Ok(KnowledgeNode {
        id: r.try_get("id")?,
        skill_name: r.try_get("skill_name")?,
        layer: r.try_get("layer")?,
        title: r.try_get("title")?,
    })).collect()
}

/// Memory domains that have a semantically-matching RAG skill in
/// knowledge_vectors. Walkers/dream use this to anchor memory traversal to
/// verified compendium knowledge.
///
/// NOTE: this returns *memory* domains (e.g. "market", "travel"), NOT skill
/// names — the previous version returned skill_names ("market-brief", …),
/// which never matched node.domain, so the interlink was inert. The bridge is
/// semantic: embed each distinct memory domain and keep it if any knowledge
/// vector is within cosine 0.75. Computed once and cached (the corpus is stable
/// at runtime; restart picks up newly-ingested knowledge).
static KNOWLEDGE_DOMAINS: tokio::sync::OnceCell<std::collections::HashSet<String>> =
    tokio::sync::OnceCell::const_new();

pub async fn all_knowledge_domains(pool: &PgPool) -> Result<std::collections::HashSet<String>, sqlx::Error> {
    let set = KNOWLEDGE_DOMAINS
        .get_or_init(|| async { compute_knowledge_domains(pool).await.unwrap_or_default() })
        .await;
    Ok(set.clone())
}

async fn compute_knowledge_domains(pool: &PgPool) -> Result<std::collections::HashSet<String>, sqlx::Error> {
    let domains: Vec<(String,)> = sqlx::query_as(
        "SELECT DISTINCT domain FROM memory_vectors WHERE domain IS NOT NULL AND domain != ''"
    )
    .fetch_all(pool)
    .await?;

    let mut grounded: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (domain,) in domains {
        let emb = match crate::embed::embed_text(&domain) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let emb_str = format!("[{}]", emb.iter().map(|f| f.to_string()).collect::<Vec<_>>().join(","));
        let hit: Option<(i32,)> = sqlx::query_as(
            "SELECT 1 FROM knowledge_vectors \
             WHERE embedding IS NOT NULL AND embedding <=> $1::vector < $2 LIMIT 1"
        )
        .bind(&emb_str)
        .bind(0.75_f32)
        .fetch_optional(pool)
        .await?;
        if hit.is_some() {
            grounded.insert(domain);
        }
    }
    tracing::info!("[knowledge] {} memory domains anchored to RAG: {:?}", grounded.len(), grounded);
    Ok(grounded)
}

// ── Autobiographical recall (read-only) ─────────────────────────
// Date-anchored autobiography served from `rgw_episodes` — a table owned and
// migrated by the host application and read here via runtime `sqlx::query(...)`
// strings (no `query!` macro), so the build never needs the table to exist.
// Host-owned autobiographical content stays strictly read-only. RGW appends
// only `motor_outcome` rows via `save_motor_outcome`, using the
// (source_type, source_ref) uniqueness contract for callback retries/updates.
// The entire table remains prune-exempt: `prune_nodes`/`prune_edges` never touch it.
// See the autobiographical-timeline design (2026-06-22), §5 / §7.

/// The location in effect at a given instant — the answer to "where was he?".
#[derive(Debug, Clone, serde::Serialize)]
pub struct LocationAsOf {
    pub location: Option<String>,
    pub lat: Option<f64>,
    pub lng: Option<f64>,
    /// ISO8601 (UTC) instant the location took effect — the arrival time.
    pub occurred_at: String,
}

/// A single remembered event inside a recall window.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Episode {
    /// ISO8601 (UTC).
    pub occurred_at: String,
    pub kind: String,
    pub location: Option<String>,
    pub headline: String,
    pub detail: Option<String>,
}

/// SQL fragment shared by both recall queries: render a `timestamptz` as a
/// `2026-03-31T19:12:14Z` UTC string, matching the `/recall` contract (§7).
const OCCURRED_AT_ISO: &str =
    "to_char(occurred_at AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"')";

/// The single most-recent `kind='location'` episode with `occurred_at <= to`.
///
/// This is the key autobiographical semantic: a same-day "May 3" query returns
/// Lisbon even though the arrival was March 31, because the location *in effect*
/// at a date is the most recent arrival at-or-before it — never a later one.
/// `to` is an ISO8601 string (`'infinity'` is accepted for "as of now").
/// Returns `None` when no location is on record before `to`, so the caller can
/// fall back rather than confabulate.
pub async fn location_as_of(pool: &PgPool, to: &str) -> Result<Option<LocationAsOf>, sqlx::Error> {
    let sql = format!(
        "SELECT location, lat, lng, {OCCURRED_AT_ISO} AS occurred_at \
         FROM rgw_episodes \
         WHERE kind = 'location' AND occurred_at <= $1::timestamptz \
         ORDER BY occurred_at DESC \
         LIMIT 1"
    );
    let row = sqlx::query(&sql)
        .bind(to)
        .fetch_optional(pool)
        .await?;

    row.map(|r| Ok(LocationAsOf {
        location: r.try_get("location")?,
        lat: r.try_get("lat")?,
        lng: r.try_get("lng")?,
        occurred_at: r.try_get("occurred_at")?,
    })).transpose()
}

/// `kind` of the rows RGW writes for motor callbacks. They share the episode
/// table for its idempotency key, but they are execution records (their
/// `detail` is internal JSON), not autobiography, so recall never serves them.
pub const MOTOR_OUTCOME_KIND: &str = "motor_outcome";

/// Episodes occurring in `[from, to]`, chronological, capped at `limit`.
/// Motor and action outcome execution records are excluded.
///
/// `place`, when given, filters to a case-insensitive substring match on
/// `location` (so "Porto" matches "Porto, Portugal"). `from`/`to` are ISO8601
/// strings; `'-infinity'` / `'infinity'` are accepted for open-ended windows.
pub async fn recall_window(
    pool: &PgPool,
    from: &str,
    to: &str,
    place: Option<&str>,
    limit: i32,
) -> Result<Vec<Episode>, sqlx::Error> {
    let sql = format!(
        "SELECT {OCCURRED_AT_ISO} AS occurred_at, kind, location, headline, detail \
         FROM rgw_episodes \
         WHERE occurred_at >= $1::timestamptz AND occurred_at <= $2::timestamptz \
           AND kind NOT IN ('{MOTOR_OUTCOME_KIND}', 'action_outcome') \
           AND ($3::text IS NULL OR location ILIKE $3) \
         ORDER BY occurred_at ASC \
         LIMIT $4"
    );
    let pattern = place
        .filter(|p| !p.is_empty())
        .map(|p| format!("%{p}%"));

    let rows = sqlx::query(&sql)
        .bind(from)
        .bind(to)
        .bind(pattern)
        .bind(limit.clamp(1, 200))
        .fetch_all(pool)
        .await?;

    rows.iter().map(|r| Ok(Episode {
        occurred_at: r.try_get("occurred_at")?,
        kind: r.try_get("kind")?,
        location: r.try_get("location")?,
        headline: r.try_get("headline")?,
        detail: r.try_get("detail")?,
    })).collect()
}

#[cfg(test)]
mod tests {
    //! `location_as_of`'s selection runs in Postgres (`WHERE kind='location'
    //! AND occurred_at <= to ORDER BY occurred_at DESC LIMIT 1`). `cargo test`
    //! has no live database, so this mirrors that exact rule over in-memory
    //! episodes to lock the *semantic*: the location in effect at a date is the
    //! most recent arrival at-or-before it — never a later arrival, and never a
    //! guess. Instants are modeled as day-of-year for legibility.

    /// In-memory twin of the SQL: most-recent `(location, day)` with `day <= to`.
    fn location_as_of_rule<'a>(episodes: &[(&'a str, f64)], to: f64) -> Option<&'a str> {
        episodes
            .iter()
            .filter(|(_, day)| *day <= to)
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(loc, _)| *loc)
    }

    // Ground truth from the design: Lisbon arrived 2026-03-31 (~day 90),
    // Chiang Mai arrived 2026-05-06 (~day 126); "50 days ago" = 2026-05-03 (~day 123).
    const LISBON_ARRIVAL: f64 = 90.0;
    const CHIANG_MAI_ARRIVAL: f64 = 126.0;
    const MAY_3: f64 = 123.0;

    fn seeded() -> [(&'static str, f64); 2] {
        [
            ("Lisbon, Portugal", LISBON_ARRIVAL),
            ("Chiang Mai, Thailand", CHIANG_MAI_ARRIVAL),
        ]
    }

    #[test]
    fn returns_location_in_effect_not_a_later_arrival() {
        // The bug: "where were you 50 days ago?" → must be Lisbon (arrived
        // Mar 31), NOT Chiang Mai (arrived May 6, after the cutoff), NOT Fiji.
        assert_eq!(location_as_of_rule(&seeded(), MAY_3), Some("Lisbon, Portugal"));
    }

    #[test]
    fn includes_an_arrival_exactly_at_the_cutoff() {
        // `<=`: querying as-of the arrival instant returns that location.
        assert_eq!(
            location_as_of_rule(&seeded(), CHIANG_MAI_ARRIVAL),
            Some("Chiang Mai, Thailand")
        );
        assert_eq!(
            location_as_of_rule(&seeded(), LISBON_ARRIVAL),
            Some("Lisbon, Portugal")
        );
    }

    #[test]
    fn most_recent_wins_among_several_before_the_cutoff() {
        // Well after May 6, the latest arrival on record is Chiang Mai.
        assert_eq!(location_as_of_rule(&seeded(), 200.0), Some("Chiang Mai, Thailand"));
    }

    #[test]
    fn none_before_the_first_arrival() {
        // No location on record yet → None; the caller must not confabulate.
        assert_eq!(location_as_of_rule(&seeded(), 1.0), None);
    }

    #[test]
    fn none_when_no_episodes() {
        assert_eq!(location_as_of_rule(&[], MAY_3), None);
    }
}

#[cfg(test)]
mod restore_tests {
    #[tokio::test]
    async fn outcome_schema_and_writer_propagate_unavailable_storage() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy_with(sqlx::postgres::PgConnectOptions::new());
        pool.close().await;
        assert!(super::episodes_outcome_schema_ready(&pool).await.is_err());
        assert!(super::schema_ready(&pool).await.is_err());
        let record = serde_json::from_value(serde_json::json!({
            "correlation_id": uuid::Uuid::new_v4(), "outcome": "done",
            "success": true, "lesson": null,
            "origin": {"action":"search", "domain":"science", "target":"test"},
            "received_at": 0, "reflected": false
        })).unwrap();
        assert!(super::save_motor_outcome(&pool, &record).await.is_err());
    }

    #[test]
    fn malformed_snapshot_is_not_confirmed_empty() {
        assert!(super::decode_self_model(Some("broken".into())).is_err());
        assert!(super::decode_self_model(None).unwrap().is_none());
        let mut model = crate::core::SelfModel::new();
        model.total_signals_processed = 42;
        let restored = super::decode_self_model(Some(serde_json::to_string(&model).unwrap())).unwrap().unwrap();
        assert_eq!(restored.total_signals_processed, 42);
    }
}

/// Decode errors must never masquerade as an empty database.
fn decode_self_model(saved: Option<String>) -> Result<Option<crate::core::SelfModel>, sqlx::Error> {
    saved.map(|json| serde_json::from_str(&json).map_err(|e| sqlx::Error::Decode(Box::new(e)))).transpose()
}

/// Startup fails closed on database or decoding errors, before any writer starts.
pub async fn restore_self_model(pool: &PgPool) -> Result<crate::core::SelfModel, sqlx::Error> {
    Ok(load_self_model(pool).await?.unwrap_or_default())
}

/// Version of the columns/types RGW consumes, not the host's full migration head.
pub const RGW_SCHEMA_CONTRACT: &str = "julian-rgw-1";

pub async fn schema_ready(pool: &PgPool) -> Result<(), sqlx::Error> {
    // Zero-row selects check resolution, permissions and required columns without reading data.
    sqlx::query("SELECT document, embedding FROM memory_vectors LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT id, source_id, target_id, edge_type, weight, emotional_charge, traversal_count, last_traversed, created_at FROM memory_edges LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT key, value, description, category, updated_at FROM runtime_settings LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT occurred_at, kind, location, lat, lng, headline, detail, source_type, source_ref FROM rgw_episodes LIMIT 0").execute(pool).await?;
    episodes_outcome_schema_ready(pool).await?;
    let valid: bool = sqlx::query_scalar(
        "SELECT (SELECT atttypid = 'text'::regtype FROM pg_attribute WHERE attrelid = 'runtime_settings'::regclass AND attname = 'value' AND NOT attisdropped)
         AND (SELECT t.typname = 'vector' AND a.atttypmod = 768 FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid WHERE a.attrelid = 'memory_vectors'::regclass AND a.attname = 'embedding' AND NOT a.attisdropped)")
        .fetch_one(pool).await?;
    if !valid { return Err(sqlx::Error::Protocol("incompatible schema contract".into())); }
    Ok(())
}

/// ON CONFLICT needs an immediate, valid, non-partial unique index on exactly
/// these two key columns. INCLUDE columns and reversed key order are allowed.
async fn episodes_outcome_schema_ready(pool: &PgPool) -> Result<(), sqlx::Error> {
    sqlx::query("SELECT source_type, source_ref FROM rgw_episodes LIMIT 0")
        .execute(pool).await?;
    let valid: bool = sqlx::query_scalar(
        "SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_index i
            WHERE i.indrelid = 'rgw_episodes'::regclass
              AND i.indisunique AND i.indisvalid AND i.indimmediate
              AND i.indpred IS NULL AND i.indexprs IS NULL
              AND i.indnkeyatts = 2
              AND (SELECT array_agg(a.attname::text ORDER BY a.attname::text)
                   FROM unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
                   JOIN pg_catalog.pg_attribute a
                     ON a.attrelid = i.indrelid AND a.attnum = k.attnum
                   WHERE k.ord <= i.indnkeyatts AND NOT a.attisdropped)
                  = ARRAY['source_ref', 'source_type']::text[]
        )")
        .fetch_one(pool).await?;
    if !valid {
        return Err(sqlx::Error::Protocol("rgw_episodes requires a valid non-partial unique index on (source_type, source_ref)".into()));
    }
    Ok(())
}

// The episode provenance constraint gives callbacks a durable idempotency key.
// `detail` is TEXT in Alembic; only our source_type contains this version's JSON.
pub(crate) async fn save_motor_outcome(
    pool: &PgPool,
    record: &crate::motor::OutcomeRecord,
) -> anyhow::Result<()> {
    sqlx::query("INSERT INTO rgw_episodes (occurred_at, kind, headline, detail, source_type, source_ref)
        VALUES (NOW() AT TIME ZONE 'UTC', 'motor_outcome', $1, $2, 'motor_outcome', $3)
        ON CONFLICT (source_type, source_ref) DO UPDATE SET
            occurred_at = EXCLUDED.occurred_at, headline = EXCLUDED.headline, detail = EXCLUDED.detail")
        .bind(&record.callback.outcome).bind(serde_json::to_string(record)?)
        .bind(record.callback.correlation_id.to_string()).execute(pool).await?;
    Ok(())
}

pub(crate) async fn load_motor_outcome(
    pool: &PgPool,
    id: uuid::Uuid,
) -> anyhow::Result<Option<crate::motor::OutcomeRecord>> {
    let detail: Option<String> = sqlx::query_scalar(
        "SELECT detail FROM rgw_episodes WHERE source_type = 'motor_outcome' AND source_ref = $1",
    )
    .bind(id.to_string())
    .fetch_optional(pool)
    .await?;
    Ok(detail.map(|s| serde_json::from_str(&s)).transpose()?)
}

pub(crate) async fn recent_motor_outcomes(pool: &PgPool) -> anyhow::Result<Vec<String>> {
    Ok(sqlx::query_scalar(
        "SELECT detail FROM rgw_episodes WHERE source_type = 'motor_outcome'
        AND detail IS NOT NULL ORDER BY occurred_at DESC, id DESC LIMIT $1",
    )
    .bind(crate::motor::PROPOSAL_CAP as i64)
    .fetch_all(pool)
    .await?)
}

// ── RGW-JEPA sidecar (optional, `RGW_JEPA_MODE=observe`) ─────────
// Two tables owned by RGW, created idempotently and only when the predictor
// is enabled. They hold derived learning state: decision snapshots with what
// was predicted and later observed, and the frozen projection that makes
// their latents comparable across restarts. `rgw_episodes` stays the
// authoritative outcome record and its schema is untouched. A failure of
// anything in this section never affects walking, motor dispatch or callbacks.

/// Graph size the predictor loads at boot.
pub const PREDICTOR_MAX_NODES: i64 = 8192;
pub const PREDICTOR_MAX_EDGES: i64 = 65536;

const PREDICTOR_DDL: &str = "
CREATE TABLE IF NOT EXISTS rgw_world_transitions (
    persona_key       TEXT NOT NULL,
    correlation_id    UUID NOT NULL,
    decision_at       TIMESTAMPTZ NOT NULL,
    sent_at           TIMESTAMPTZ,
    observed_at       TIMESTAMPTZ,
    action            TEXT NOT NULL,
    domain            TEXT NOT NULL,
    model_revision    BIGINT NOT NULL,
    encoder_version   INTEGER NOT NULL,
    predictor         TEXT NOT NULL,
    state_history     REAL[] NOT NULL,
    history_len       SMALLINT NOT NULL,
    affect            REAL[],
    goal_vector       REAL[],
    predicted_next    REAL[] NOT NULL,
    observed_next     REAL[],
    prediction_error  REAL,
    baseline_error    REAL,
    surprise          REAL,
    walk_surprise     REAL,
    walk_control      REAL,
    success           BOOLEAN,
    status            TEXT NOT NULL,
    outcome_revision  BIGINT NOT NULL DEFAULT 0,
    surprise_applied  BOOLEAN NOT NULL DEFAULT FALSE,
    shadow            JSONB,
    PRIMARY KEY (persona_key, correlation_id),
    CHECK (cardinality(state_history) = 96),
    CHECK (cardinality(predicted_next) = 32),
    CHECK (observed_next IS NULL OR cardinality(observed_next) = 32)
);
CREATE INDEX IF NOT EXISTS ix_rgw_world_transitions_status
    ON rgw_world_transitions (persona_key, status, decision_at);
CREATE TABLE IF NOT EXISTS rgw_world_models (
    persona_key       TEXT NOT NULL,
    revision          BIGINT NOT NULL,
    encoder_version   INTEGER NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    embedding_dim     INTEGER NOT NULL,
    latent_rank       INTEGER NOT NULL,
    fitted_nodes      INTEGER NOT NULL,
    mean              REAL[] NOT NULL,
    basis             REAL[] NOT NULL,
    PRIMARY KEY (persona_key, revision)
);
";

/// Create the sidecar tables if they are missing. Safe to run on every boot.
pub async fn ensure_predictor_schema(pool: &PgPool) -> Result<(), sqlx::Error> {
    sqlx::raw_sql(PREDICTOR_DDL).execute(pool).await?;
    Ok(())
}

/// Nodes (with embeddings) and edges for fitting the predictor, in one batch
/// each: never fetched per candidate.
pub async fn predictor_graph(
    pool: &PgPool,
    max_nodes: i64,
    max_edges: i64,
) -> Result<(Vec<crate::predictor::NodeInput>, Vec<crate::predictor::EdgeInput>), sqlx::Error> {
    let node_rows = sqlx::query(
        "SELECT id, COALESCE(domain, '') AS domain, embedding::real[] AS embedding \
         FROM memory_vectors WHERE embedding IS NOT NULL ORDER BY id LIMIT $1",
    )
    .bind(max_nodes)
    .fetch_all(pool)
    .await?;
    let mut nodes = Vec::with_capacity(node_rows.len());
    for r in &node_rows {
        nodes.push(crate::predictor::NodeInput {
            id: r.try_get("id")?,
            domain: r.try_get("domain")?,
            embedding: r.try_get("embedding")?,
        });
    }
    drop(node_rows);
    let edge_rows = sqlx::query("SELECT source_id, target_id, edge_type FROM memory_edges ORDER BY id LIMIT $1")
        .bind(max_edges)
        .fetch_all(pool)
        .await?;
    let mut edges = Vec::with_capacity(edge_rows.len());
    for r in &edge_rows {
        edges.push(crate::predictor::EdgeInput {
            source: r.try_get("source_id")?,
            target: r.try_get("target_id")?,
            edge_type: r.try_get("edge_type")?,
        });
    }
    Ok((nodes, edges))
}

/// Insert a decision snapshot, or update its lifecycle and outcome fields.
/// The snapshot itself (state, prediction, model revision) is written once.
pub async fn save_world_transition(pool: &PgPool, t: &crate::predictor::Transition) -> Result<(), sqlx::Error> {
    if !t.well_formed() {
        return Err(sqlx::Error::Protocol("malformed world transition".into()));
    }
    sqlx::query(
        "INSERT INTO rgw_world_transitions (persona_key, correlation_id, decision_at, sent_at, observed_at, \
            action, domain, model_revision, encoder_version, predictor, state_history, history_len, affect, \
            goal_vector, predicted_next, observed_next, prediction_error, baseline_error, surprise, \
            walk_surprise, walk_control, success, status, outcome_revision, shadow) \
         VALUES ($1, $2::uuid, to_timestamp($3::float8), to_timestamp($4::float8), to_timestamp($5::float8), \
            $6, $7, $8, $9, $10, $11::real[], $12, $13::real[], $14::real[], $15::real[], $16::real[], \
            $17, $18, $19, $20, $21, $22, $23, $24, $25::jsonb) \
         ON CONFLICT (persona_key, correlation_id) DO UPDATE SET \
            sent_at = EXCLUDED.sent_at, observed_at = EXCLUDED.observed_at, \
            observed_next = EXCLUDED.observed_next, prediction_error = EXCLUDED.prediction_error, \
            baseline_error = EXCLUDED.baseline_error, surprise = EXCLUDED.surprise, \
            success = EXCLUDED.success, status = EXCLUDED.status, \
            outcome_revision = EXCLUDED.outcome_revision",
    )
    .bind(&t.persona_key)
    .bind(t.correlation_id.to_string())
    .bind(t.decision_at)
    .bind(t.sent_at)
    .bind(t.observed_at)
    .bind(&t.action)
    .bind(&t.domain)
    .bind(t.model_revision)
    .bind(t.encoder_version)
    .bind(&t.predictor)
    .bind(&t.state_history)
    .bind(t.history_len)
    .bind(&t.affect)
    .bind(&t.goal_vector)
    .bind(&t.predicted_next)
    .bind(&t.observed_next)
    .bind(t.prediction_error)
    .bind(t.baseline_error)
    .bind(t.surprise)
    .bind(t.walk_surprise)
    .bind(t.walk_control)
    .bind(t.success)
    .bind(t.status.as_str())
    .bind(t.outcome_revision)
    .bind(t.shadow.as_ref().map(|v| v.to_string()))
    .execute(pool)
    .await?;
    Ok(())
}

/// The most recent snapshots of one namespace and encoder revision, oldest first.
pub async fn recent_world_transitions(
    pool: &PgPool,
    persona_key: &str,
    model_revision: i64,
    limit: i64,
) -> Result<Vec<crate::predictor::Transition>, sqlx::Error> {
    let rows = sqlx::query(
        "SELECT persona_key, correlation_id::text AS correlation_id, \
            extract(epoch FROM decision_at)::float8 AS decision_at, \
            extract(epoch FROM sent_at)::float8 AS sent_at, \
            extract(epoch FROM observed_at)::float8 AS observed_at, \
            action, domain, model_revision, encoder_version, predictor, state_history, history_len, affect, \
            goal_vector, predicted_next, observed_next, prediction_error, baseline_error, surprise, \
            walk_surprise, walk_control, success, status, outcome_revision, shadow::text AS shadow \
         FROM rgw_world_transitions \
         WHERE persona_key = $1 AND model_revision = $2 AND encoder_version = $3 \
         ORDER BY decision_at DESC LIMIT $4",
    )
    .bind(persona_key)
    .bind(model_revision)
    .bind(crate::predictor::ENCODER_VERSION)
    .bind(limit)
    .fetch_all(pool)
    .await?;
    let mut out = Vec::with_capacity(rows.len());
    for r in rows.iter().rev() {
        let id: String = r.try_get("correlation_id")?;
        let status: String = r.try_get("status")?;
        let shadow: Option<String> = r.try_get("shadow")?;
        out.push(crate::predictor::Transition {
            persona_key: r.try_get("persona_key")?,
            correlation_id: uuid::Uuid::parse_str(&id).map_err(|e| sqlx::Error::Decode(Box::new(e)))?,
            decision_at: r.try_get("decision_at")?,
            sent_at: r.try_get("sent_at")?,
            observed_at: r.try_get("observed_at")?,
            action: r.try_get("action")?,
            domain: r.try_get("domain")?,
            model_revision: r.try_get("model_revision")?,
            encoder_version: r.try_get("encoder_version")?,
            predictor: r.try_get("predictor")?,
            state_history: r.try_get("state_history")?,
            history_len: r.try_get("history_len")?,
            affect: r.try_get("affect")?,
            goal_vector: r.try_get("goal_vector")?,
            predicted_next: r.try_get("predicted_next")?,
            observed_next: r.try_get("observed_next")?,
            prediction_error: r.try_get("prediction_error")?,
            baseline_error: r.try_get("baseline_error")?,
            surprise: r.try_get("surprise")?,
            walk_surprise: r.try_get("walk_surprise")?,
            walk_control: r.try_get("walk_control")?,
            success: r.try_get("success")?,
            status: crate::predictor::TransitionStatus::parse(&status)
                .ok_or_else(|| sqlx::Error::Protocol("unknown world transition status".into()))?,
            outcome_revision: r.try_get("outcome_revision")?,
            shadow: shadow.and_then(|s| serde_json::from_str(&s).ok()),
        });
    }
    Ok(out)
}

/// Store a fitted projection under its revision.
pub async fn save_projection(
    pool: &PgPool,
    persona_key: &str,
    p: &crate::predictor::Projection,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
            fitted_nodes, mean, basis) \
         VALUES ($1, $2, $3, $4, $5, $6, $7::real[], $8::real[]) \
         ON CONFLICT (persona_key, revision) DO NOTHING",
    )
    .bind(persona_key)
    .bind(p.revision())
    .bind(crate::predictor::ENCODER_VERSION)
    .bind(p.dim() as i32)
    .bind(p.rank() as i32)
    .bind(p.fitted_nodes() as i32)
    .bind(p.mean().to_vec())
    .bind(p.basis().to_vec())
    .execute(pool)
    .await?;
    Ok(())
}

/// The newest stored projection of this namespace and encoder version.
/// `None` when there is none, or when the stored one is malformed.
pub async fn load_projection(
    pool: &PgPool,
    persona_key: &str,
) -> Result<Option<crate::predictor::Projection>, sqlx::Error> {
    let row = sqlx::query(
        "SELECT revision, embedding_dim, latent_rank, fitted_nodes, mean, basis FROM rgw_world_models \
         WHERE persona_key = $1 AND encoder_version = $2 ORDER BY revision DESC LIMIT 1",
    )
    .bind(persona_key)
    .bind(crate::predictor::ENCODER_VERSION)
    .fetch_optional(pool)
    .await?;
    let Some(r) = row else { return Ok(None) };
    let dim: i32 = r.try_get("embedding_dim")?;
    let rank: i32 = r.try_get("latent_rank")?;
    let fitted_nodes: i32 = r.try_get("fitted_nodes")?;
    let revision: i64 = r.try_get("revision")?;
    let mean: Vec<f32> = r.try_get("mean")?;
    let basis: Vec<f32> = r.try_get("basis")?;
    Ok(crate::predictor::Projection::from_parts(
        dim.max(0) as usize,
        rank.max(0) as usize,
        revision,
        fitted_nodes.max(0) as usize,
        mean,
        basis,
    ))
}

/// Writes snapshots in order from one background task, so a caller never
/// waits on the database and a slow write cannot reorder two updates.
pub struct PgTransitionStore {
    tx: tokio::sync::mpsc::Sender<crate::predictor::Transition>,
    engine: std::sync::Weak<crate::predictor::Engine>,
}

impl PgTransitionStore {
    /// Must be called inside a Tokio runtime: it starts the writer task.
    pub fn new(pool: PgPool, engine: &std::sync::Arc<crate::predictor::Engine>) -> Self {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<crate::predictor::Transition>(256);
        let weak = std::sync::Arc::downgrade(engine);
        let failures = weak.clone();
        tokio::spawn(async move {
            while let Some(t) = rx.recv().await {
                let saved = tokio::time::timeout(
                    std::time::Duration::from_millis(750),
                    save_world_transition(&pool, &t),
                )
                .await;
                if !matches!(saved, Ok(Ok(()))) {
                    tracing::warn!(correlation_id = %t.correlation_id, "[jepa] transition persistence failed");
                    if let Some(e) = failures.upgrade() {
                        e.note_storage_failure();
                    }
                }
            }
        });
        Self { tx, engine: weak }
    }
}

impl crate::predictor::TransitionStore for PgTransitionStore {
    fn save(&self, transition: &crate::predictor::Transition) {
        if self.tx.try_send(transition.clone()).is_err()
            && let Some(e) = self.engine.upgrade()
        {
            e.note_storage_failure();
        }
    }
}

/// Fit and publish the predictor in the background: create the sidecar, load
/// the graph, reuse or fit the projection, fit the model on a blocking
/// thread, and rehydrate the ledger. Each step degrades on failure (no
/// durable storage, or no model) and none of them can stop the server.
pub fn start_predictor(
    pool: PgPool,
    engine: std::sync::Arc<crate::predictor::Engine>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let durable = ensure_predictor_schema(&pool).await.is_ok();
        if !durable {
            tracing::warn!("[jepa] sidecar tables unavailable; transitions stay in memory");
        }
        let (nodes, edges) = match predictor_graph(&pool, PREDICTOR_MAX_NODES, PREDICTOR_MAX_EDGES).await {
            Ok(graph) => graph,
            Err(_) => {
                tracing::warn!("[jepa] graph unavailable; predictor stays unfitted");
                return;
            }
        };
        // Reuse the stored projection unless the graph has since doubled.
        let stored = if durable { load_projection(&pool, engine.persona_key()).await.ok().flatten() } else { None };
        let stored = stored.filter(|p| nodes.len() < p.fitted_nodes().max(1) * 2);
        let stored_revision = stored.as_ref().map(|p| p.revision());
        let fitted = tokio::task::spawn_blocking(move || crate::predictor::Model::fit(&nodes, &edges, stored)).await;
        let Ok(model) = fitted else {
            tracing::warn!("[jepa] model fitting failed; predictor stays unfitted");
            return;
        };
        if durable
            && let Some(p) = model.projection()
            && stored_revision != Some(p.revision())
            && save_projection(&pool, engine.persona_key(), p).await.is_err()
        {
            tracing::warn!("[jepa] projection checkpoint not saved");
        }
        let skill = model.skill().clone();
        let revision = model.revision();
        engine.publish(model);
        if durable {
            let rows = recent_world_transitions(&pool, engine.persona_key(), revision, crate::predictor::LEDGER_CAP as i64)
                .await
                .unwrap_or_default();
            engine.restore(rows);
            engine.attach_store(std::sync::Arc::new(PgTransitionStore::new(pool.clone(), &engine)));
        }
        tracing::info!(
            nodes = skill.nodes, edges = skill.edges, queries = skill.queries,
            baseline_mrr = skill.baseline_mrr, predictor_mrr = skill.predictor_mrr,
            skilled = skill.skilled, reason = skill.reason,
            "[jepa] predictor fitted (observe only)"
        );
    })
}
