//! Database connection and queries for the unified graph model.

pub fn format_vector(embedding: &[f32]) -> String {
    use std::fmt::Write;

    let mut result = String::with_capacity(embedding.len() * 12 + 2);
    result.push('[');
    for (index, value) in embedding.iter().enumerate() {
        if index > 0 {
            result.push(',');
        }
        let _ = write!(result, "{value}");
    }
    result.push(']');
    result
}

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
        .after_connect(|connection, _| Box::pin(async move {
            sqlx::query("SET TimeZone = 'UTC'").execute(connection).await?;
            Ok(())
        }))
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

pub(crate) struct GraphScope {
    pub excluded: Vec<String>,
    pub exclude_trade_prefix: bool,
    pub personas: Option<Vec<String>>,
    pub excluded_personas: Vec<String>,
}

impl GraphScope {
    pub fn from_env() -> Self {
        let mut excluded = crate::walker::narrative_excluded_source_types();
        excluded.push("mistake_lesson".into());
        Self {
            exclude_trade_prefix: excluded.iter().any(|source| source == "trade"),
            excluded,
            personas: std::env::var("RGW_ALLOWED_PERSONAS").ok().as_deref().and_then(persona_list),
            excluded_personas: std::env::var("RGW_EXCLUDED_PERSONAS").ok().as_deref()
                .and_then(persona_list).unwrap_or_default(),
        }
    }

    pub fn predicate(&self, alias: &str, first: usize) -> String {
        let second = first + 1;
        let third = first + 2;
        let persona = format!("COALESCE(lower(trim({alias}.persona)), '')");
        let trade_filter = if self.exclude_trade_prefix {
            format!(" AND COALESCE(lower(trim({alias}.source_type)), '') NOT LIKE 'trade%'")
        } else {
            String::new()
        };
        format!("COALESCE(lower(trim({alias}.source_type)), '') <> ALL(${first}::text[]) \
                 AND (${second}::text[] IS NULL OR {persona} = '' OR {persona} = ANY(${second})) \
                 AND {persona} <> ALL(${third}::text[]){trade_filter}")
    }

    pub fn for_documents(excluded: &[String]) -> Self {
        let mut scope = Self::from_env();
        scope.excluded = excluded.iter().map(|value| value.trim().to_lowercase())
            .filter(|value| !value.is_empty()).collect();
        scope.exclude_trade_prefix = scope.excluded.iter().any(|source| source == "trade");
        scope.excluded.push("mistake_lesson".into());
        scope
    }
}

fn persona_list(value: &str) -> Option<Vec<String>> {
    let labels: Vec<_> = value.split(',').map(str::trim).filter(|s| !s.is_empty())
        .map(str::to_lowercase).collect();
    (!labels.is_empty()).then_some(labels)
}

const EPISODIC_SOURCES: &[&str] = &[
    "travel", "autonomous", "manual", "tweet", "thread", "experience", "activity",
    "episode", "lived_episode",
];
const REFERENCE_SOURCES: &[&str] = &["library", "reference", "ingestion", "article", "library_book", "record"];
const ASSOCIATIVE_SOURCES: &[&str] = &["dream_insight", "analogous_to", "analogy", "dream_residue"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceClass {
    Episodic,
    Reference,
    Associative,
    Mistake,
    Other,
}

/// When narrative exclusions opt these sources in, records render as library reading
/// notes and manual entries render as episodes.
pub(crate) fn classify_source(source: &str) -> SourceClass {
    let source = source.trim().to_ascii_lowercase();
    match source.as_str() {
        source if EPISODIC_SOURCES.contains(&source) => SourceClass::Episodic,
        source if REFERENCE_SOURCES.contains(&source) => SourceClass::Reference,
        source if ASSOCIATIVE_SOURCES.contains(&source) => SourceClass::Associative,
        "mistake_lesson" => SourceClass::Mistake,
        _ => SourceClass::Other,
    }
}

#[derive(Clone, Debug, sqlx::FromRow)]
pub(crate) struct GraphNode {
    pub id: i32,
    pub domain: String,
    pub source_type: String,
    pub occurred_at: String,
    pub access_count: i32,
    pub valence: f32,
    pub arousal: f32,
}

impl GraphNode {
    pub fn affect_weight(&self, now: chrono::DateTime<chrono::Utc>) -> f32 {
        match classify_source(&self.source_type) {
            SourceClass::Episodic if self.age_days(now).is_some_and(|age| (0..30).contains(&age)) => 1.0,
            SourceClass::Episodic => 0.55,
            SourceClass::Reference => 0.20,
            SourceClass::Associative | SourceClass::Other => 0.15,
            SourceClass::Mistake => 0.0,
        }
    }

    pub fn grounded(&self) -> bool {
        matches!(classify_source(&self.source_type), SourceClass::Episodic | SourceClass::Reference)
    }

    pub fn occurred_at(&self) -> Option<chrono::DateTime<chrono::Utc>> {
        parse_occurrence(&self.occurred_at)
    }

    pub fn age_days(&self, now: chrono::DateTime<chrono::Utc>) -> Option<i64> {
        age_days(&self.occurred_at, now)
    }
}

fn parse_occurrence(value: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let original = value.trim();
    let value = original.replace('T', " ");
    chrono::DateTime::parse_from_rfc3339(original)
        .or_else(|_| chrono::DateTime::parse_from_str(&value, "%Y-%m-%d %H:%M:%S%.f%#z"))
        .or_else(|_| chrono::DateTime::parse_from_str(&value, "%Y-%m-%d %H:%M%#z"))
        .map(|date| date.with_timezone(&chrono::Utc))
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(&value, "%Y-%m-%d %H:%M:%S%.f").map(|date| date.and_utc()))
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(&value, "%Y-%m-%d %H:%M").map(|date| date.and_utc()))
        .or_else(|_| chrono::NaiveDate::parse_from_str(&value, "%Y-%m-%d").map(|date| date.and_time(chrono::NaiveTime::MIN).and_utc()))
        .ok()
}

pub(crate) fn age_days(value: &str, now: chrono::DateTime<chrono::Utc>) -> Option<i64> {
    let occurred = parse_occurrence(value)?;
    Some(if occurred > now + chrono::TimeDelta::seconds(300) { -1 } else { (now - occurred).num_days() })
}

pub(crate) async fn graph_nodes(pool: &PgPool, ids: &[i32], scope: &GraphScope) -> Result<Vec<GraphNode>, sqlx::Error> {
    let filter = scope.predicate("n", 2);
    let rows = sqlx::query(&format!(
        "SELECT id, COALESCE(domain, '') AS domain, COALESCE(lower(trim(source_type)), '') AS source_type,
         published_at, created_at::text AS created_at, COALESCE(access_count, 0) AS access_count,
         COALESCE(valence, 0.0)::real AS valence, COALESCE(arousal, 0.3)::real AS arousal
         FROM memory_vectors n WHERE id = ANY($1) AND {filter}"
    )).bind(ids).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_all(pool).await?;
    rows.into_iter().map(|row| Ok(GraphNode {
        id: row.try_get("id")?, domain: row.try_get("domain")?,
        source_type: row.try_get("source_type")?, occurred_at: node_occurrence(&row)?,
        access_count: row.try_get("access_count")?,
        valence: row.try_get("valence")?, arousal: row.try_get("arousal")?,
    })).collect()
}

fn node_occurrence(row: &sqlx::postgres::PgRow) -> Result<String, sqlx::Error> {
    let published: Option<String> = row.try_get("published_at")?;
    let created: Option<String> = row.try_get("created_at")?;
    Ok(published.filter(|value| parse_occurrence(value).is_some()).or(created).unwrap_or_default())
}

pub(crate) async fn edge_neighborhoods(
    pool: &PgPool, ids: &[i32], scope: &GraphScope,
) -> Result<std::collections::HashMap<i32, Vec<MemoryEdge>>, sqlx::Error> {
    let source = scope.predicate("s", 2);
    let target = scope.predicate("t", 2);
    let rows = sqlx::query(&format!(
        "SELECT node, e.* FROM unnest($1::int[]) AS nodes(node)
         CROSS JOIN LATERAL (
           SELECT id, source_id, target_id, edge_type, weight, emotional_charge, traversal_count
           FROM (
             SELECT candidates.*, row_number() OVER (
                 PARTITION BY associative ORDER BY weight DESC, id
             ) AS slot
             FROM (
               SELECT e.id, e.source_id, e.target_id, e.edge_type,
                      COALESCE(e.weight, 0.5)::real AS weight,
                      COALESCE(e.emotional_charge, 0.0)::real AS emotional_charge,
                      COALESCE(e.traversal_count, 0) AS traversal_count,
                      e.edge_type IN ('analogous_to', 'verified_bridge') AS associative
               FROM (
                 SELECT * FROM memory_edges WHERE source_id = node
                 UNION ALL
                 SELECT * FROM memory_edges WHERE target_id = node AND source_id <> node
               ) e JOIN memory_vectors s ON s.id = e.source_id
               JOIN memory_vectors t ON t.id = e.target_id
               WHERE {source} AND {target}
             ) candidates
           ) ranked
           WHERE NOT associative OR slot <= 4
           ORDER BY (slot <= CASE WHEN associative THEN 4 ELSE 16 END) DESC, weight DESC, id
           LIMIT 20
         ) e ORDER BY node, e.weight DESC, e.id"
    )).bind(ids).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_all(pool).await?;
    let mut neighborhoods: std::collections::HashMap<i32, Vec<MemoryEdge>> = Default::default();
    for row in rows {
        neighborhoods.entry(row.try_get("node")?).or_default().push(MemoryEdge {
            id: row.try_get("id")?, source_id: row.try_get("source_id")?,
            target_id: row.try_get("target_id")?, edge_type: row.try_get("edge_type")?,
            weight: row.try_get("weight")?, emotional_charge: row.try_get("emotional_charge")?,
            traversal_count: row.try_get("traversal_count")?,
        });
    }
    Ok(neighborhoods)
}

/// Get edges from a node (outgoing + incoming treated as bidirectional).
pub async fn edges_from(pool: &PgPool, node_id: i32) -> Result<Vec<MemoryEdge>, sqlx::Error> {
    Ok(edge_neighborhoods(pool, &[node_id], &GraphScope::from_env()).await?
        .remove(&node_id).unwrap_or_default())
}

pub(crate) async fn node_texts(pool: &PgPool, ids: &[i32]) -> Result<std::collections::HashMap<i32, crate::walker::NodeText>, sqlx::Error> {
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 3);
    let rows = sqlx::query(&format!(
        "SELECT id, COALESCE(title, '') AS title, COALESCE(left(document, $2), '') AS excerpt,
         COALESCE(domain, '') AS domain, COALESCE(location, '') AS location,
         COALESCE(lower(trim(source_type)), '') AS source_type,
         published_at, created_at::text AS created_at
         FROM memory_vectors n WHERE id = ANY($1) AND {filter}"
    )).bind(ids).bind(crate::walker::NARRATIVE_EXCERPT_CHARS as i32)
        .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_all(pool).await?;
    rows.into_iter().map(|row| Ok((row.try_get("id")?, crate::walker::NodeText {
        title: row.try_get("title")?, excerpt: row.try_get("excerpt")?, domain: row.try_get("domain")?,
        location: row.try_get("location")?, source_type: row.try_get("source_type")?,
        occurred_at: node_occurrence(&row)?,
    }))).collect()
}

/// Get a node by ID (lightweight — no embedding)
pub async fn get_node(pool: &PgPool, id: i32) -> Result<Option<MemoryNode>, sqlx::Error> {
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 2);
    let row = sqlx::query(
        &format!("SELECT id, COALESCE(domain, '') as domain, \
         COALESCE(valence, 0.0)::real as valence, COALESCE(arousal, 0.5)::real as arousal, \
         COALESCE(importance, 5.0)::real as importance, COALESCE(access_count, 0) as access_count \
         FROM memory_vectors n WHERE id = $1 AND {filter}")
    )
    .bind(id)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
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
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 2);
    let rows = sqlx::query_scalar::<_, i32>(
        &format!("SELECT id FROM memory_vectors n \
         WHERE importance >= 4.0 AND {filter} \
         ORDER BY access_count DESC, id \
         LIMIT $1")
    )
    .bind(limit)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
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
         last_traversed = timezone('UTC', now()) \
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
         last_traversed = timezone('UTC', now()) \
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
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 3);
    sqlx::query_scalar(
        &format!("SELECT id FROM memory_vectors n WHERE domain = $1 AND {filter} ORDER BY importance DESC, id ASC LIMIT $2"),
    )
    .bind(domain)
    .bind(k)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
    .fetch_all(pool)
    .await
}

/// Ids of the nodes nearest to `embedding` within `max_distance` (cosine).
/// Selects only `id`, so it works on both the backends' schema and RGW's own.
pub async fn nearest_node_ids(pool: &PgPool, embedding: &[f32], limit: i64, max_distance: f32) -> Result<Vec<i32>, sqlx::Error> {
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 4);
    let emb_str = format_vector(embedding);
    sqlx::query_scalar(
        &format!("SELECT id FROM memory_vectors n \
         WHERE embedding IS NOT NULL AND embedding <=> $1::vector < $2 AND {filter} \
         ORDER BY embedding <=> $1::vector, id LIMIT $3"),
    )
    .bind(&emb_str)
    .bind(max_distance)
    .bind(limit)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
    .fetch_all(pool)
    .await
}

/// `(id, cosine similarity)` of the nodes nearest to `embedding`, most similar first.
/// The ORDER BY is the bare distance, as in `find_similar_nodes`, so a vector index stays usable;
/// `plan_seeds` breaks ties by id. Selects only `id`, so it works on the backends' schema and the test
/// schema alike. Errors (for example on a dimension mismatch) are returned, not hidden.
pub async fn similar_node_ids(pool: &PgPool, embedding: &[f32], limit: i64) -> Result<Vec<(i32, f32)>, sqlx::Error> {
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 3);
    let emb_str = format_vector(embedding);
    let rows = sqlx::query(
        &format!("SELECT id, (1.0 - (embedding <=> $1::vector))::real AS similarity \
         FROM memory_vectors n \
         WHERE embedding IS NOT NULL AND {filter} \
         ORDER BY embedding <=> $1::vector, id \
         LIMIT $2"),
    )
    .bind(&emb_str)
    .bind(limit)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
    .fetch_all(pool)
    .await?;
    rows.iter().map(|r| Ok((r.try_get("id")?, r.try_get("similarity")?))).collect()
}

/// Number of edges touching each id (0 for an id with none, or one that does not exist).
pub async fn node_degrees(pool: &PgPool, ids: &[i32]) -> Result<std::collections::HashMap<i32, u32>, sqlx::Error> {
    if ids.is_empty() {
        return Ok(std::collections::HashMap::new());
    }
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 2);
    let target = scope.predicate("t", 2);
    let rows = sqlx::query(&format!(
        "SELECT n.id, count(visible.id) AS degree
         FROM unnest($1::int4[]) AS n(id)
         LEFT JOIN LATERAL (
           SELECT e.id FROM memory_edges e
           JOIN memory_vectors s ON s.id = e.source_id
           JOIN memory_vectors t ON t.id = e.target_id
           WHERE (e.source_id = n.id OR e.target_id = n.id) AND {source} AND {target}
         ) visible ON true
         GROUP BY n.id"
    ))
    .bind(ids)
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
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
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 2);
    let target = scope.predicate("t", 2);
    sqlx::query_scalar(&format!(
        "SELECT COALESCE(percentile_disc($1) WITHIN GROUP (ORDER BY d), 0)::int8
         FROM (SELECT count(*) AS d FROM memory_edges e
               JOIN memory_vectors s ON s.id = e.source_id
               JOIN memory_vectors t ON t.id = e.target_id
               CROSS JOIN LATERAL (VALUES (e.source_id), (e.target_id)) AS x(id)
               WHERE {source} AND {target} GROUP BY x.id) y"
    ))
    .bind(pct.clamp(0.0, 1.0))
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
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
    if !(weight.is_finite() && emotional_charge.is_finite()) {
        return Err(sqlx::Error::Protocol("edge scores must be finite".into()));
    }
    if source_id <= 0 || target_id <= 0 || source_id == target_id {
        return Err(sqlx::Error::Protocol("self-loop or invalid node id".into()));
    }
    let edge_type = edge_type.trim();
    if edge_type.is_empty() || edge_type.len() > 30 || matches!(
        edge_type.to_ascii_lowercase().as_str(),
        "verified_bridge" | "happened_before" | "co_occurred" | "mistake_lesson"
    ) {
        return Err(sqlx::Error::Protocol("invalid or reserved edge type".into()));
    }
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 6);
    let target = scope.predicate("t", 6);
    let row = sqlx::query(&format!(
        "INSERT INTO memory_edges (source_id, target_id, edge_type, weight, emotional_charge,
         traversal_count, last_traversed, created_at)
         SELECT s.id, t.id, $3, $4, $5, 0, timezone('UTC', now()), timezone('UTC', now())
         FROM memory_vectors s, memory_vectors t
         WHERE s.id = $1 AND t.id = $2 AND {source} AND {target}
         ON CONFLICT (source_id, target_id, edge_type)
         DO UPDATE SET weight = GREATEST(0.01, LEAST(1.0, memory_edges.weight + $4 * 0.5)),
                       last_traversed = timezone('UTC', now())
         RETURNING id"
    ))
    .bind(source_id)
    .bind(target_id)
    .bind(edge_type)
    .bind(weight.clamp(0.01, 1.0))
    .bind(emotional_charge.clamp(-1.0, 1.0))
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
    .fetch_one(pool)
    .await?;

    row.try_get("id")
}

/// Synaptic pruning: decay edges that haven't been traversed recently.
/// Edges lose weight over time. Dead edges (weight ≤ 0.01) are deleted.
/// This prevents the graph from becoming a dense hairball.
pub async fn prune_edges(pool: &PgPool, decay_per_day: f32, min_weight: f32) -> Result<(i64, i64), sqlx::Error> {
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 3);
    let target = scope.predicate("t", 3);
    let endpoints = format!("e.source_id = s.id AND e.target_id = t.id AND {source} AND {target}
        AND e.edge_type NOT IN ('happened_before', 'co_occurred', 'verified_bridge')");
    let mut tx = pool.begin().await?;
    let decayed = sqlx::query(&format!(
        "UPDATE memory_edges e SET weight = GREATEST($1, e.weight - $2)
         FROM memory_vectors s, memory_vectors t
         WHERE {endpoints} AND e.last_traversed < timezone('UTC', now()) - INTERVAL '1 day' AND e.weight > $1"
    )).bind(min_weight).bind(decay_per_day)
        .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .execute(&mut *tx).await?.rows_affected() as i64;

    let source = scope.predicate("s", 2);
    let target = scope.predicate("t", 2);
    let deleted = sqlx::query(&format!(
        "DELETE FROM memory_edges e USING memory_vectors s, memory_vectors t
         WHERE e.source_id = s.id AND e.target_id = t.id AND {source} AND {target}
           AND e.edge_type NOT IN ('happened_before', 'co_occurred', 'verified_bridge')
           AND e.weight <= $1"
    )).bind(min_weight)
        .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .execute(&mut *tx).await?.rows_affected() as i64;
    tx.commit().await?;

    Ok((decayed, deleted))
}

/// The host owns memory node content. Retained for source compatibility, but disabled.
pub async fn create_memory_node(
    _pool: &PgPool, _content: &str, _domain: &str, _embedding: &[f32],
    _importance: f32, _valence: f32, _arousal: f32,
) -> Result<i32, sqlx::Error> {
    Err(sqlx::Error::Protocol("memory node creation is disabled; the host owns node content".into()))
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
        "UPDATE memory_vectors SET embedding = $1::vector, updated_at = timezone('UTC', now()) WHERE id = $2"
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
    find_similar_documents(pool, embedding, limit, threshold, &crate::walker::narrative_excluded_source_types()).await
}

/// Retrieve persona-scoped documents with the caller’s source exclusions.
/// Mistake lessons are always excluded.
pub async fn find_similar_documents(
    pool: &PgPool,
    embedding: &[f32],
    limit: i32,
    threshold: f32,
    excluded: &[String],
) -> Result<Vec<(i32, f32, String)>, sqlx::Error> {
    let scope = GraphScope::for_documents(excluded);
    let filter = scope.predicate("n", 4);
    let emb_str = format_vector(embedding);
    let rows = sqlx::query(&format!(
        "SELECT id, (1.0 - (embedding <=> $1::vector))::real AS similarity,
                COALESCE(document, '') AS content
         FROM memory_vectors n
         WHERE embedding IS NOT NULL AND embedding <=> $1::vector < $2 AND {filter}
         ORDER BY embedding <=> $1::vector LIMIT $3"
    )).bind(&emb_str).bind(threshold).bind(limit)
        .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .fetch_all(pool).await?;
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
         updated_at = timezone('UTC', now()) \
         WHERE id = $3"
    )
    .bind(importance_delta)
    .bind(valence_delta)
    .bind(node_id)
    .execute(pool)
    .await?;

    Ok(())
}

/// Node content and retention are owned by the host.
pub async fn prune_nodes(_pool: &PgPool, _min_importance: f32, _days_untouched: i32) -> Result<i64, sqlx::Error> {
    Err(sqlx::Error::Protocol("memory node pruning is disabled; the host owns node content".into()))
}

/// Save self-model state to database (persistence across restarts)
pub async fn save_self_model(pool: &PgPool, model: &crate::core::SelfModel) -> Result<(), sqlx::Error> {
    save_self_model_with_floor(pool, model, 0).await
}

pub(crate) async fn save_self_model_with_floor(
    pool: &PgPool,
    model: &crate::core::SelfModel,
    restored_signals: u64,
) -> Result<(), sqlx::Error> {
    let key = self_model_key();
    let previous_key = format!("{key}:prev");
    let signals = model.total_signals_processed;
    check_self_model_signal_count(signals, restored_signals)?;
    let json_str = crate::finite_json::to_string(model)
        .map_err(|error| sqlx::Error::Encode(Box::new(error)))?;
    let mut tx = pool.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL READ COMMITTED").execute(&mut *tx).await?;
    let inserted = sqlx::query(
        "INSERT INTO runtime_settings (key, value, description, category, updated_at)
         VALUES ($1, $2, 'RGW self-model snapshot', 'rgw', timezone('UTC', statement_timestamp()))
         ON CONFLICT (key) DO NOTHING"
    ).bind(&key).bind(&json_str).execute(&mut *tx).await?;
    if inserted.rows_affected() == 1 {
        return tx.commit().await;
    }

    let current: String = sqlx::query_scalar(
        "SELECT value FROM runtime_settings WHERE key = $1 FOR UPDATE"
    ).bind(&key).fetch_one(&mut *tx).await?;
    let current: crate::core::SelfModel = serde_json::from_str(&current)
        .map_err(|error| sqlx::Error::Decode(Box::new(error)))?;
    check_self_model_signal_count(signals, current.total_signals_processed)?;
    sqlx::query(
        "INSERT INTO runtime_settings (key, value, description, category, updated_at)
         SELECT $2, value, 'Previous RGW self-model snapshot', 'rgw', updated_at
         FROM runtime_settings WHERE key = $1
         ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at"
    ).bind(&key).bind(&previous_key).execute(&mut *tx).await?;
    sqlx::query(
        "UPDATE runtime_settings SET value = $1, updated_at = timezone('UTC', statement_timestamp()) WHERE key = $2"
    ).bind(&json_str).bind(&key).execute(&mut *tx).await?;
    tx.commit().await
}

fn check_self_model_signal_count(signals: u64, minimum: u64) -> Result<(), sqlx::Error> {
    if signals < minimum {
        return Err(sqlx::Error::Protocol(format!(
            "self-model save refused: {signals} signals is below the snapshot floor of {minimum}"
        )));
    }
    Ok(())
}

/// Load self-model state from database (restore on startup)
pub async fn load_self_model(pool: &PgPool) -> Result<Option<crate::core::SelfModel>, sqlx::Error> {
    let row = self_model_snapshot(pool).await?;
    decode_self_model(row.map(|(value, _)| value))
}

fn self_model_key() -> String {
    format!("rgw_self_model:{}", crate::core::persona_id())
}

async fn self_model_snapshot(pool: &PgPool) -> Result<Option<(String, String)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT value, updated_at::text FROM runtime_settings WHERE key = $1 OR ($2 AND key = 'rgw_self_model')
         ORDER BY (key = $1) DESC LIMIT 1",
    )
    .bind(self_model_key())
    .bind(crate::core::persona_id() == "default"
        || std::env::var("RGW_MIGRATE_LEGACY_SELF_MODEL").as_deref() == Ok("1"))
    .fetch_optional(pool)
    .await
}

/// Get detailed graph stats for API
pub async fn detailed_stats(pool: &PgPool) -> Result<serde_json::Value, sqlx::Error> {
    let scope = GraphScope::from_env();
    let node = scope.predicate("n", 1);
    let source = scope.predicate("s", 1);
    let target = scope.predicate("t", 1);
    let nodes: i64 = sqlx::query_scalar(&format!(
        "SELECT COUNT(*) FROM memory_vectors n WHERE {node}"
    )).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_one(pool).await?;
    let edge_types: Vec<(String, i64, f64)> = sqlx::query_as(&format!(
        "SELECT e.edge_type, COUNT(*), COALESCE(AVG(e.weight), 0)::float8
         FROM memory_edges e JOIN memory_vectors s ON s.id = e.source_id
         JOIN memory_vectors t ON t.id = e.target_id
         WHERE {source} AND {target} GROUP BY e.edge_type ORDER BY COUNT(*) DESC"
    )).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_all(pool).await?;
    let edges: i64 = edge_types.iter().map(|(_, count, _)| count).sum();
    let domain_dist: Vec<(String, i64)> = sqlx::query_as(&format!(
        "SELECT COALESCE(domain, 'unknown'), COUNT(*)
         FROM memory_vectors n WHERE {node} GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT 15"
    )).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).fetch_all(pool).await?;

    Ok(serde_json::json!({
        "nodes": nodes,
        "edges": edges,
        "avg_edges_per_node": edges as f64 / nodes.max(1) as f64,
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
        .get_or_try_init(|| compute_knowledge_domains(pool))
        .await?;
    Ok(set.clone())
}

async fn compute_knowledge_domains(pool: &PgPool) -> Result<std::collections::HashSet<String>, sqlx::Error> {
    let exists: bool = sqlx::query_scalar("SELECT to_regclass('knowledge_vectors') IS NOT NULL")
        .fetch_one(pool).await?;
    if !exists {
        return Ok(Default::default());
    }
    let scope = GraphScope::from_env();
    let filter = scope.predicate("n", 1);
    let domains: Vec<(String,)> = sqlx::query_as(&format!(
        "SELECT DISTINCT domain FROM memory_vectors n WHERE domain IS NOT NULL AND domain != '' AND {filter}"
    ))
    .bind(&scope.excluded)
    .bind(&scope.personas)
    .bind(&scope.excluded_personas)
    .fetch_all(pool)
    .await?;

    let mut grounded: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (domain,) in domains {
        let emb = match crate::embed::embed_text_async(&domain).await {
            Ok(e) => e,
            Err(_) => continue,
        };
        let emb_str = format_vector(&emb);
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
// migrated by the host and read here via runtime `sqlx::query(...)`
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

/// Render the stored UTC timestamp for both recall queries.
const OCCURRED_AT_ISO: &str =
    "to_char(occurred_at, 'YYYY-MM-DD\"T\"HH24:MI:SS\"Z\"')";

/// The single most-recent `kind='location'` episode with `occurred_at <= to`.
///
/// This is the key autobiographical semantic: a same-day "May 3" query returns
/// Lisbon even though the arrival was March 31, because the location *in effect*
/// at a date is the most recent arrival at-or-before it — never a later one.
/// `to` is an ISO8601 string (`'infinity'` is accepted for "as of now").
/// Returns `None` when no location is on record before `to`, so the caller can
/// fall back rather than confabulate.
pub async fn location_as_of(pool: &PgPool, to: &str) -> Result<Option<LocationAsOf>, sqlx::Error> {
    let excluded = crate::walker::narrative_excluded_source_types();
    let exclude_trade = excluded.iter().any(|source| source == "trade");
    let sql = format!(
        "SELECT location, lat, lng, {OCCURRED_AT_ISO} AS occurred_at \
         FROM rgw_episodes \
         WHERE kind = 'location' AND occurred_at <= ($1::timestamptz AT TIME ZONE 'UTC') \
           AND COALESCE(lower(trim(source_type)), '') <> ALL($2::text[])
           AND (NOT $3 OR COALESCE(lower(trim(source_type)), '') NOT LIKE 'trade%')
         ORDER BY occurred_at DESC \
         LIMIT 1"
    );
    let row = sqlx::query(&sql)
        .bind(to)
        .bind(&excluded)
        .bind(exclude_trade)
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
    let excluded = crate::walker::narrative_excluded_source_types();
    let exclude_trade = excluded.iter().any(|source| source == "trade");
    let sql = format!(
        "SELECT {OCCURRED_AT_ISO} AS occurred_at, kind, location, headline, detail \
         FROM rgw_episodes \
         WHERE occurred_at >= ($1::timestamptz AT TIME ZONE 'UTC') AND occurred_at <= ($2::timestamptz AT TIME ZONE 'UTC') \
           AND kind NOT IN ('{MOTOR_OUTCOME_KIND}', 'action_outcome', 'mistake_lesson', 'walk_outcome') \
           AND ($3::text IS NULL OR location ILIKE $3 ESCAPE E'\\\\') \
           AND COALESCE(lower(trim(source_type)), '') <> ALL($5::text[])
           AND (NOT $6 OR COALESCE(lower(trim(source_type)), '') NOT LIKE 'trade%')
         ORDER BY occurred_at ASC \
         LIMIT $4"
    );
    let pattern = place
        .filter(|p| !p.is_empty())
        .map(|p| format!("%{}%", p.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")));

    let rows = sqlx::query(&sql)
        .bind(from)
        .bind(to)
        .bind(pattern)
        .bind(limit.clamp(1, 200))
        .bind(&excluded)
        .bind(exclude_trade)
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
    use super::*;
    use crate::core::{AudienceBeliefs, Belief, ExpectedOutcome, Noticing, SelfModel, WorkingMemorySlot};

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

    #[test]
    fn snapshot_round_trip_preserves_learned_state() {
        let mut model = SelfModel::new();
        model.valence = 0.4;
        model.arousal = 0.6;
        model.energy = 0.8;
        model.started_at = 1.0;
        model.beliefs.push(Belief {
            first_formed: 1.0,
            last_reinforced: 2.0,
            ..Belief::new("evidence matters", "science")
        });
        model.noticings.push(Noticing {
            kind: "pattern".into(),
            observation: "similar results".into(),
            domain: "science".into(),
            significance: 0.5,
            valence: 0.4,
            timestamp: 10.0,
        });
        model.learned_biases.push(crate::graph::LearnedBias {
            sessions_learned: 3,
            ..Default::default()
        });
        model.attention_patterns.insert("science".into(), 5.0);
        model.audience_model.insert("reader".into(), AudienceBeliefs {
            last_interaction: 2.0,
            first_seen: 1.0,
            ..AudienceBeliefs::new("reader")
        });

        let encoded = serde_json::to_string(&model).unwrap();
        let decoded = decode_self_model(Some(encoded)).unwrap().unwrap();
        assert_eq!(serde_json::to_value(&decoded).unwrap(), serde_json::to_value(&model).unwrap());
    }

    #[test]
    fn older_snapshot_defaults_missing_field_and_ignores_unknown_field() {
        let mut snapshot = serde_json::to_value(SelfModel::new()).unwrap();
        let fields = snapshot.as_object_mut().unwrap();
        assert!(fields.remove("predictions_resolved_total").is_some());
        fields.insert("rule_rollback_ring".into(), serde_json::json!([{"old": true}]));
        let decoded = decode_self_model(Some(snapshot.to_string())).unwrap().unwrap();
        assert_eq!(decoded.predictions_resolved_total, 0);
    }

    #[test]
    fn wrong_type_is_a_decode_error() {
        let mut snapshot = serde_json::to_value(SelfModel::new()).unwrap();
        snapshot["valence"] = serde_json::json!("unreadable");
        assert!(matches!(decode_self_model(Some(snapshot.to_string())), Err(sqlx::Error::Decode(_))));
    }

    #[test]
    fn restart_keeps_predictions_at_cutoff_and_newest_working_memory() {
        let mut model = SelfModel::new();
        let now = 100_000.0;
        for (domain, age) in [("stale", 86_401.0), ("cutoff", 86_400.0), ("recent", 1.0)] {
            model.predictions.insert(domain.into(), ExpectedOutcome {
                domain: domain.into(),
                predicted: "result".into(),
                predicted_at: now - age,
                confidence: 0.5,
            });
        }
        model.predictions_made_total = 10;
        model.predictions_resolved_total = 5;
        model.last_prediction_error = 50.0;
        for i in 0..7 {
            model.working_memory.push_back(WorkingMemorySlot {
                content: i.to_string(),
                domain: "science".into(),
                activation: 0.5,
                since: f64::from(i),
            });
        }
        model.uptime = 99.0;
        model.prepare_for_restart(now);
        assert_eq!(model.started_at, now);
        assert_eq!(model.uptime, 0.0);
        assert_eq!(model.predictions.len(), 2);
        assert!(model.predictions.contains_key("cutoff"));
        assert!(model.predictions.contains_key("recent"));
        assert_eq!(model.predictions_made_total, 10);
        assert_eq!(model.predictions_resolved_total, 5);
        assert_eq!(model.last_prediction_error, 50.0);
        let kept: Vec<_> = model.working_memory.iter().map(|slot| slot.content.as_str()).collect();
        assert_eq!(kept, ["2", "3", "4", "5", "6"]);
    }

    #[tokio::test]
    async fn restore_propagates_database_failure() {
        let pool = PgPoolOptions::new().connect_lazy_with(sqlx::postgres::PgConnectOptions::new());
        pool.close().await;
        assert!(matches!(restore_self_model(&pool).await, Err(sqlx::Error::PoolClosed)));
    }
}

/// Decode errors must never masquerade as an empty database.
fn decode_self_model(saved: Option<String>) -> Result<Option<crate::core::SelfModel>, sqlx::Error> {
    saved.map(|json| serde_json::from_str(&json).map_err(|e| sqlx::Error::Decode(Box::new(e)))).transpose()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RestoreStatus {
    Restored,
    #[default]
    FreshEmpty,
}

impl RestoreStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Restored => "restored",
            Self::FreshEmpty => "fresh_empty",
        }
    }
}

#[derive(Debug)]
pub struct RestoredSelfModel {
    pub model: crate::core::SelfModel,
    pub status: RestoreStatus,
    pub updated_at: Option<String>,
}

/// Startup fails closed on database or decoding errors, before any writer starts.
pub async fn restore_self_model(pool: &PgPool) -> Result<RestoredSelfModel, sqlx::Error> {
    let (value, updated_at) = match self_model_snapshot(pool).await? {
        Some((value, updated_at)) => (Some(value), Some(updated_at)),
        None => (None, None),
    };
    match decode_self_model(value)? {
        Some(mut model) => {
            model.prepare_for_restart(crate::core::now());
            Ok(RestoredSelfModel { model, status: RestoreStatus::Restored, updated_at })
        }
        None => Ok(RestoredSelfModel {
            model: crate::core::SelfModel::new(),
            status: RestoreStatus::FreshEmpty,
            updated_at: None,
        }),
    }
}

/// Version of the database contract consumed by RGW.
pub const RGW_SCHEMA_CONTRACT: &str = "rgw-1";

pub async fn schema_ready(pool: &PgPool) -> Result<(), sqlx::Error> {
    // Zero-row selects check resolution, permissions and required columns without reading data.
    sqlx::query("SELECT id, document, embedding, domain, title, source_type, persona, location, published_at, created_at, updated_at, access_count, importance, valence, arousal FROM memory_vectors LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT id, source_id, target_id, edge_type, weight, emotional_charge, traversal_count, last_traversed, created_at FROM memory_edges LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT key, value, description, category, updated_at FROM runtime_settings LIMIT 0").execute(pool).await?;
    sqlx::query("SELECT id, occurred_at, kind, location, lat, lng, headline, detail, source_type, source_ref FROM rgw_episodes LIMIT 0").execute(pool).await?;
    episodes_outcome_schema_ready(pool).await?;
    require_unique_index(pool, "memory_edges", &["edge_type", "source_id", "target_id"]).await?;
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
    require_unique_index(pool, "rgw_episodes", &["source_ref", "source_type"]).await
}

async fn require_unique_index(pool: &PgPool, table: &str, columns: &[&str]) -> Result<(), sqlx::Error> {
    let valid: bool = sqlx::query_scalar(
        "SELECT EXISTS (
            SELECT 1 FROM pg_catalog.pg_index i
            WHERE i.indrelid = to_regclass($1)
              AND i.indisunique AND i.indisvalid AND i.indimmediate
              AND i.indpred IS NULL AND i.indexprs IS NULL
              AND i.indnkeyatts = cardinality($2::text[])
              AND (SELECT array_agg(a.attname::text ORDER BY a.attname::text)
                   FROM unnest(i.indkey) WITH ORDINALITY AS k(attnum, ord)
                   JOIN pg_catalog.pg_attribute a
                     ON a.attrelid = i.indrelid AND a.attnum = k.attnum
                   WHERE k.ord <= i.indnkeyatts AND NOT a.attisdropped)
                  = $2::text[]
        )")
        .bind(table).bind(columns).fetch_one(pool).await?;
    if !valid {
        return Err(sqlx::Error::Protocol(format!(
            "{table} requires a valid non-partial unique index on ({})", columns.join(", ")
        )));
    }
    Ok(())
}

// The episode provenance constraint gives callbacks a durable idempotency key.
// `detail` is TEXT in Alembic; only our source_type contains this version's JSON.
fn motor_outcome_prefix() -> Option<String> {
    use sha2::{Digest, Sha256};

    let persona = crate::core::persona_id();
    if persona == "default" {
        return None;
    }
    let digest = format!("{:x}", Sha256::digest(persona.as_bytes()));
    Some(format!("{}:", &digest[..32]))
}

fn motor_outcome_ref(id: uuid::Uuid) -> String {
    format!("{}{id}", motor_outcome_prefix().unwrap_or_default())
}

pub(crate) async fn save_motor_outcome(
    pool: &PgPool,
    record: &crate::motor::OutcomeRecord,
) -> anyhow::Result<()> {
    sqlx::query("INSERT INTO rgw_episodes (occurred_at, kind, headline, detail, source_type, source_ref)
        VALUES (timezone('UTC', now()), 'motor_outcome', $1, $2, 'motor_outcome', $3)
        ON CONFLICT (source_type, source_ref) DO UPDATE SET
            occurred_at = EXCLUDED.occurred_at, headline = EXCLUDED.headline, detail = EXCLUDED.detail")
        .bind(&record.callback.outcome).bind(serde_json::to_string(record)?)
        .bind(motor_outcome_ref(record.callback.correlation_id)).execute(pool).await?;
    Ok(())
}

pub(crate) async fn load_motor_outcome(
    pool: &PgPool,
    id: uuid::Uuid,
) -> anyhow::Result<Option<crate::motor::OutcomeRecord>> {
    let detail: Option<String> = sqlx::query_scalar(
        "SELECT detail FROM rgw_episodes WHERE source_type = 'motor_outcome' AND source_ref = $1",
    )
    .bind(motor_outcome_ref(id))
    .fetch_optional(pool)
    .await?;
    Ok(detail.map(|s| serde_json::from_str(&s)).transpose()?)
}

pub(crate) async fn recent_motor_outcomes(pool: &PgPool) -> anyhow::Result<Vec<String>> {
    Ok(sqlx::query_scalar(
        "SELECT detail FROM rgw_episodes WHERE source_type = 'motor_outcome'
        AND detail IS NOT NULL
        AND CASE WHEN $2::text IS NULL THEN position(':' IN source_ref) = 0
                 ELSE starts_with(source_ref, $2) END
        ORDER BY occurred_at DESC, id DESC LIMIT $1",
    )
    .bind(crate::motor::PROPOSAL_CAP as i64)
    .bind(motor_outcome_prefix())
    .fetch_all(pool)
    .await?)
}

async fn begin_graph_write(pool: &PgPool) -> Result<sqlx::Transaction<'static, sqlx::Postgres>, sqlx::Error> {
    let mut tx = pool.begin().await?;
    sqlx::query("SELECT set_config('lock_timeout', '1s', true), set_config('statement_timeout', '5s', true)")
        .execute(&mut *tx).await?;
    Ok(tx)
}

pub(crate) async fn reinforce_wake_consensus(pool: &PgPool, ids: &[i32]) -> Result<(), sqlx::Error> {
    if ids.is_empty() {
        return Ok(());
    }
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 2);
    let target = scope.predicate("t", 2);
    let mut tx = begin_graph_write(pool).await?;
    sqlx::query(&format!(
        "UPDATE memory_edges e SET weight = GREATEST(e.weight,
            LEAST(CASE WHEN e.edge_type = 'analogous_to' THEN 0.45 ELSE 1.0 END, e.weight + 0.015)),
            last_traversed = timezone('UTC', now()), traversal_count = e.traversal_count + 1
         FROM memory_vectors s, memory_vectors t
         WHERE e.id = ANY($1) AND e.source_id = s.id AND e.target_id = t.id
           AND {source} AND {target}
           AND e.edge_type <> 'contradicts'
           AND (lower(trim(s.source_type)) = ANY($5) OR lower(trim(t.source_type)) = ANY($5))",
    )).bind(ids).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .bind([EPISODIC_SOURCES, REFERENCE_SOURCES].concat()).execute(&mut *tx).await?;
    tx.commit().await
}

pub(crate) async fn sleep_homeostasis(pool: &PgPool) -> Result<(), sqlx::Error> {
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 1);
    let target = scope.predicate("t", 1);
    let mut tx = begin_graph_write(pool).await?;
    let endpoints = format!("e.source_id = s.id AND e.target_id = t.id AND {source} AND {target}");
    let associative = "e.edge_type IN ('similar','reminds_of','dream_insight','analogous_to')
                       AND COALESCE(e.last_traversed, e.created_at) < timezone('UTC', now()) - interval '7 days'";
    sqlx::query(&format!(
        "UPDATE memory_edges e SET weight = CASE
           WHEN e.edge_type IN ('happened_before','co_occurred') THEN 0.25
           ELSE e.weight * 0.985 END
         FROM memory_vectors s, memory_vectors t WHERE {endpoints}
         AND ((e.edge_type IN ('happened_before','co_occurred') AND e.weight < 0.25)
              OR ({associative}))"
    )).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).execute(&mut *tx).await?;
    sqlx::query(&format!(
        "DELETE FROM memory_edges e USING memory_vectors s, memory_vectors t
         WHERE {endpoints} AND ({associative}) AND e.weight <= 0.05"
    )).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).execute(&mut *tx).await?;
    tx.commit().await
}

pub(crate) async fn dream_verification(pool: &PgPool, a: i32, b: i32) -> Result<Option<f32>, sqlx::Error> {
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 3);
    let target = scope.predicate("t", 3);
    // Validate the calendar date in Rust before using it. A well-formed
    // timestamp can still name an impossible day such as February 30.
    const ISO_DATE: &str = r"^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])([T ]([01][0-9]|2[0-3]):[0-5][0-9](:[0-5][0-9](\.[0-9]+)?)?(Z|[+-]([01][0-9]|2[0-3])(:?[0-5][0-9])?)?)?$";
    let row = sqlx::query(&format!(
        "SELECT (1 - (s.embedding <=> t.embedding))::real AS cosine,
                CASE WHEN trim(s.published_at) ~ $6 THEN s.published_at END AS a_published,
                CASE WHEN trim(t.published_at) ~ $6 THEN t.published_at END AS b_published,
                s.created_at::text AS a_created, t.created_at::text AS b_created,
                EXISTS (SELECT 1 FROM memory_edges WHERE source_id = $1 AND target_id = $2
                        AND edge_type = 'happened_before') AS a_first,
                EXISTS (SELECT 1 FROM memory_edges WHERE source_id = $2 AND target_id = $1
                        AND edge_type = 'happened_before') AS b_first
         FROM memory_vectors s, memory_vectors t
         WHERE s.id = $1 AND t.id = $2 AND {source} AND {target}
           AND s.embedding IS NOT NULL AND t.embedding IS NOT NULL
           AND nullif(trim(s.document),'') IS NOT NULL AND nullif(trim(t.document),'') IS NOT NULL
           AND NOT EXISTS (
               SELECT 1 FROM memory_edges e
               WHERE ((e.source_id = s.id AND e.target_id = t.id)
                   OR (e.source_id = t.id AND e.target_id = s.id))
               AND e.edge_type IN ('contradicts', 'analogous_to', 'verified_bridge')
           )"
    )).bind(a).bind(b).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .bind(ISO_DATE).fetch_optional(pool).await?;
    let Some(row) = row else { return Ok(None) };
    let occurrence = |published, created| -> Result<_, sqlx::Error> {
        let published: Option<&str> = row.try_get(published)?;
        let created: Option<&str> = row.try_get(created)?;
        Ok(published.and_then(parse_occurrence).or_else(|| created.and_then(parse_occurrence)))
    };
    if let (Some(a_time), Some(b_time)) = (occurrence("a_published", "a_created")?, occurrence("b_published", "b_created")?)
        && ((row.try_get::<bool, _>("a_first")? && a_time > b_time)
            || (row.try_get::<bool, _>("b_first")? && b_time > a_time))
    {
        return Ok(None);
    }
    row.try_get("cosine")
}

pub(crate) async fn persist_dream_bridges(pool: &PgPool, pairs: &[(i32, i32)], limit: usize) -> Result<usize, sqlx::Error> {
    if limit == 0 || pairs.is_empty() {
        return Ok(0);
    }
    let scope = GraphScope::from_env();
    let source = scope.predicate("s", 3);
    let target = scope.predicate("t", 3);
    let mut tx = begin_graph_write(pool).await?;
    let mut inserted = 0;
    for &(a, b) in pairs {
        if inserted == limit {
            break;
        }
        inserted += sqlx::query(&format!(
            "INSERT INTO memory_edges (source_id,target_id,edge_type,weight,emotional_charge,traversal_count,last_traversed,created_at)
             SELECT s.id,t.id,'analogous_to',0.22,0,0,timezone('UTC', now()),timezone('UTC', now())
             FROM memory_vectors s, memory_vectors t
             WHERE s.id = $1 AND t.id = $2 AND {source} AND {target}
               AND NOT EXISTS (SELECT 1 FROM memory_edges WHERE edge_type IN ('contradicts','verified_bridge','analogous_to')
                   AND ((source_id = $1 AND target_id = $2) OR (source_id = $2 AND target_id = $1)))
             ON CONFLICT DO NOTHING"
        )).bind(a).bind(b).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
            .execute(&mut *tx).await?.rows_affected() as usize;
    }
    tx.commit().await?;
    Ok(inserted)
}

pub(crate) async fn wake_feedback_exists(pool: &PgPool, id: uuid::Uuid) -> Result<bool, sqlx::Error> {
    let scoped = motor_outcome_ref(id);
    let legacy = id.to_string();
    let rows = tokio::time::timeout(std::time::Duration::from_secs(2), sqlx::query_as::<_, (String, Option<String>)>(
        "SELECT source_ref, detail FROM rgw_episodes
         WHERE source_type = 'walk_outcome' AND source_ref IN ($1, $2)",
    ).bind(&scoped).bind(&legacy).fetch_all(pool)).await
        .map_err(|_| sqlx::Error::PoolTimedOut)??;
    let persona = crate::core::persona_id();
    Ok(rows.into_iter().any(|(reference, detail)| {
        (scoped != legacy && reference == scoped) || detail
            .and_then(|value| serde_json::from_str::<serde_json::Value>(&value).ok())
            .is_some_and(|value| value["persona"].as_str() == Some(&persona))
    }))
}

pub(crate) async fn persist_wake_feedback(
    pool: &PgPool, id: uuid::Uuid, feedback: &crate::consolidation::WakeFeedback,
) -> Result<bool, sqlx::Error> {
    let scope = GraphScope::from_env();
    if wake_feedback_exists(pool, id).await? {
        return Ok(false);
    }
    let mut tx = begin_graph_write(pool).await?;
    let inserted = sqlx::query(
        "INSERT INTO rgw_episodes (occurred_at,kind,headline,detail,source_type,source_ref)
         VALUES (timezone('UTC', now()),$1,$2,$3,'walk_outcome',$4)
         ON CONFLICT (source_type,source_ref) DO NOTHING"
    ).bind(if feedback.success { "walk_outcome" } else { "mistake_lesson" })
        .bind(&feedback.outcome)
        .bind(serde_json::to_string(feedback).map_err(|error| sqlx::Error::Encode(Box::new(error)))?)
        .bind(motor_outcome_ref(id)).execute(&mut *tx).await?.rows_affected() != 0;
    if !inserted {
        tx.rollback().await?;
        return Ok(false);
    }
    let source = scope.predicate("s", 3);
    let target = scope.predicate("t", 3);
    sqlx::query(&format!(
        "UPDATE memory_edges e SET weight = CASE WHEN $2 THEN
            GREATEST(e.weight, LEAST(CASE WHEN e.edge_type = 'analogous_to' THEN 0.45 ELSE 1.0 END, e.weight + 0.05))
            ELSE LEAST(e.weight, GREATEST(
                CASE WHEN e.edge_type IN ('happened_before', 'co_occurred') THEN 0.25 ELSE 0.05 END,
                e.weight - 0.06)) END,
            last_traversed = CASE WHEN $2 THEN timezone('UTC', now()) ELSE e.last_traversed END
         FROM memory_vectors s, memory_vectors t
         WHERE e.id = ANY($1) AND e.edge_type <> 'contradicts'
           AND e.source_id = s.id AND e.target_id = t.id AND {source} AND {target}"
    )).bind(&feedback.edge_ids).bind(feedback.success).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .execute(&mut *tx).await?;
    for &(a, b) in &feedback.bridges {
        let promoted = sqlx::query(&format!(
            "INSERT INTO memory_edges (source_id,target_id,edge_type,weight,emotional_charge,traversal_count,last_traversed,created_at)
             SELECT s.id,t.id,'verified_bridge',0.35,0,0,timezone('UTC', now()),timezone('UTC', now())
             FROM memory_vectors s, memory_vectors t
             WHERE s.id = $1 AND t.id = $2 AND s.domain <> t.domain AND {source} AND {target}
             AND NOT EXISTS (SELECT 1 FROM memory_edges
                WHERE edge_type IN ('contradicts','verified_bridge')
                AND ((source_id = $1 AND target_id = $2) OR (source_id = $2 AND target_id = $1)))
             ON CONFLICT DO NOTHING"
        )).bind(a).bind(b).bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas).execute(&mut *tx).await?;
        if promoted.rows_affected() != 0 {
            sqlx::query(
                "DELETE FROM memory_edges WHERE edge_type = 'analogous_to'
                 AND ((source_id = $1 AND target_id = $2) OR (source_id = $2 AND target_id = $1))"
            ).bind(a).bind(b).execute(&mut *tx).await?;
        }
    }
    tx.commit().await?;
    Ok(true)
}

pub async fn active_mistake_lessons(pool: &PgPool) -> Result<Vec<crate::core::MistakeLesson>, sqlx::Error> {
    let records: Vec<(i32, String)> = sqlx::query_as(
        "SELECT id, (payload->'lesson')::text
         FROM (
             SELECT id, occurred_at,
                 CASE WHEN pg_input_is_valid(detail, 'jsonb') THEN detail::jsonb END AS payload
             FROM rgw_episodes
             WHERE source_type = 'walk_outcome' AND kind = 'mistake_lesson'
               AND occurred_at > timezone('UTC', now()) - interval '72 hours'
         ) AS recent
         WHERE payload->>'persona' = $1 AND jsonb_typeof(payload->'lesson') = 'object'
         ORDER BY occurred_at DESC, id DESC LIMIT 256"
    ).bind(crate::core::persona_id()).fetch_all(pool).await?;
    let mut lessons = Vec::new();
    for (id, value) in records {
        match serde_json::from_str(&value) {
            Ok(lesson) => lessons.push(lesson),
            Err(error) => tracing::warn!(id, %error, "skipping malformed mistake lesson"),
        }
    }
    lessons.reverse();
    Ok(lessons)
}

#[cfg(test)]
mod audit_db_tests {
    use super::*;

    #[test]
    fn persona_lists_normalize_whitespace_and_empty_entries() {
        for value in ["", " ", ",   ,"] {
            assert_eq!(persona_list(value), None);
        }
        assert_eq!(persona_list(" Reader, , Retired "), Some(vec!["reader".into(), "retired".into()]));
    }

    #[test]
    fn trade_exclusion_matches_the_prefix_only_when_enabled() {
        let mut scope = GraphScope {
            excluded: Vec::new(), exclude_trade_prefix: false, personas: None, excluded_personas: Vec::new(),
        };
        assert!(!scope.predicate("n", 2).contains("NOT LIKE"));
        scope.excluded.push("trade".into());
        scope.exclude_trade_prefix = true;
        assert!(scope.predicate("n", 2).contains("lower(trim(n.source_type)), '') NOT LIKE 'trade%'"));
        assert!(classify_source("record") == SourceClass::Reference);
        assert!(classify_source("manual") == SourceClass::Episodic);
        let excluded = crate::walker::DEFAULT_NARRATIVE_EXCLUDED_SOURCE_TYPES;
        assert!(excluded.contains(&"record") && excluded.contains(&"manual"));
    }

    #[test]
    fn canonical_source_classes_drive_grounding() {
        for (sources, grounded) in [(EPISODIC_SOURCES, true), (REFERENCE_SOURCES, true),
                                    (ASSOCIATIVE_SOURCES, false), (&["mistake_lesson", "fixture"][..], false)] {
            for source in sources {
                let node = GraphNode {
                    id: 1, domain: "travel".into(), source_type: format!(" {source} ").to_ascii_uppercase(),
                    occurred_at: String::new(), access_count: 0, valence: 0.0, arousal: 0.3,
                };
                assert_eq!(node.grounded(), grounded, "{source}");
            }
        }
    }

    #[test]
    fn utc_occurrence_parses_supported_formats_and_near_future_skew() {
        let expected = parse_occurrence("2026-12-05T13:20:00.123456Z").unwrap();
        for value in ["2026-12-05T13:20:00.123456", "2026-12-05T13:20:00.123456+0000",
                      "2026-12-05 13:20:00.123456"] {
            assert_eq!(parse_occurrence(value), Some(expected), "{value}");
        }
        assert_eq!(age_days("2026-12-05T13:20:00.123456", expected - chrono::Duration::seconds(300)), Some(0));
        assert_eq!(age_days("2026-12-05T13:20:00.123456", expected - chrono::Duration::seconds(301)), Some(-1));
    }
}
