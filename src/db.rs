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
        self.visibility(alias, first, true)
    }

    fn visibility(&self, alias: &str, first: usize, has_persona: bool) -> String {
        let second = first + 1;
        let third = first + 2;
        let persona = if has_persona {
            format!("COALESCE(lower(trim({alias}.persona)), '')")
        } else {
            "''::text".to_owned()
        };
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

/// Stage an untrusted proposal. Weight is independent of evidence, which
/// must meet the wake gate before the proposal can be committed.
pub async fn stage_proposed_edge(pool: &PgPool, source: i32, target: i32, relation: &str, weight: f32, charge: f32, coherence: f32, error: Option<f32>) -> Result<(i64, crate::sandbox::SandboxStatus), sqlx::Error> {
    use crate::sandbox::{self, EdgeCandidate, SandboxOrigin};
    if !sandbox::enabled_from_env_value(std::env::var("RGW_SANDBOX_ENABLED").ok().as_deref()) {
        return Err(sqlx::Error::Protocol("sandbox disabled".into()));
    }
    let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let key = predictor_graph_key(pool, &scope).await?;
    let candidate = EdgeCandidate {
        origin: SandboxOrigin::Hypothesis, source_node: source, target_node: target,
        relation: relation.trim().to_owned(), coherence, prediction_error: error, ttl_secs: None,
    };
    update_sandbox(pool, &sandbox::persona_key_from_env(), &key, |graph| {
        let id = graph.stage_weighted_edge(candidate, crate::core::now(), weight, charge)?;
        Ok((id, graph.edges().iter().find(|e| e.id == id).unwrap().status))
    }).await?.map_err(sandbox_refused)
}

/// Trusted host ingestion only. Returns the edge ID.
/// Requests, tools and dreams must stage candidates instead.
pub async fn create_edge(
    pool: &PgPool,
    source_id: i32,
    target_id: i32,
    edge_type: &str,
    weight: f32,
    emotional_charge: f32,
) -> Result<i32, sqlx::Error> {
    if crate::sandbox::speculative_relation(edge_type) {
        return Err(sqlx::Error::Protocol("speculative edges require sandbox staging".into()));
    }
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

/// Decay runs in the same ownership snapshot as the update. A deployment
/// with multiple owners must explicitly select the graph to maintain.
async fn decay_snapshot(pool: &PgPool) -> Result<(sqlx::Transaction<'static, sqlx::Postgres>, Option<String>, bool), sqlx::Error> {
    let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let mut tx = pool.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ").execute(&mut *tx).await?;
    sqlx::query("SET LOCAL statement_timeout = '5s'").execute(&mut *tx).await?;
    sqlx::query("SET LOCAL lock_timeout = '1s'").execute(&mut *tx).await?;
    let has_persona = check_graph_owner(&mut tx, &scope, true).await?;
    Ok((tx, scope.persona, has_persona))
}

/// Returns (weights reduced, rows deleted). The latter is always zero.
pub async fn prune_edges(pool: &PgPool, decay_per_day: f32, min_weight: f32) -> Result<(i64, i64), sqlx::Error> {
    if !decay_per_day.is_finite() || decay_per_day <= 0.0 {
        return Ok((0, 0));
    }
    let (mut tx, owner, has_persona) = decay_snapshot(pool).await?;
    let scope = GraphScope::from_env();
    let source = scope.visibility("s", 4, has_persona);
    let target = scope.visibility("t", 4, has_persona);
    let filter = if owner.is_some() { "s.persona = $3 AND t.persona = $3" } else { "$3::text IS NULL" };
    let decayed = sqlx::query(&format!(
        "UPDATE memory_edges e SET weight = GREATEST($1::float8, e.weight * $2::float8)
         FROM memory_vectors s, memory_vectors t
         WHERE e.source_id = s.id AND e.target_id = t.id AND {source} AND {target} AND {filter}
           AND e.edge_type NOT IN ('happened_before', 'co_occurred', 'verified_bridge')
           AND e.last_traversed < timezone('UTC', now()) - INTERVAL '1 day' AND e.weight > $1"
    ))
    .bind(min_weight.max(crate::dream::MIN_WEIGHT_FLOOR) as f64)
    .bind(1.0 - decay_per_day.min(1.0) as f64)
    .bind(owner)
    .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
    .execute(&mut *tx).await?.rows_affected() as i64;
    tx.commit().await?;
    Ok((decayed, 0))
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

/// Reduce retrieval importance without changing content, timestamps or references.
pub async fn prune_nodes(pool: &PgPool, min_importance: f32, days_untouched: i32) -> Result<i64, sqlx::Error> {
    let (mut tx, owner, has_persona) = decay_snapshot(pool).await?;
    let scope = GraphScope::from_env();
    let visible = scope.visibility("v", 4, has_persona);
    let filter = if owner.is_some() { "persona = $3" } else { "$3::text IS NULL" };
    let decayed = sqlx::query(&format!(
        "UPDATE memory_vectors v SET importance = GREATEST(0.05, importance * 0.95)
         WHERE importance > 0.05 AND {visible} AND {filter} AND ((importance < $1::float8 AND access_count < 3)
            OR (updated_at < NOW() - make_interval(days => $2) AND importance < 2.0))"
    ))
    .bind(min_importance as f64)
    .bind(days_untouched.max(0))
    .bind(owner)
    .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
    .execute(&mut *tx).await?.rows_affected() as i64;
    tx.commit().await?;
    Ok(decayed)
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

// ── RGW-JEPA sidecar (optional, `RGW_JEPA_MODE=observe`) ─────────
// Two tables owned by RGW, created idempotently and only when the predictor
// is enabled. They hold derived learning state: decision snapshots with what
// was predicted and later observed, and the frozen projection that makes
// their latents comparable across restarts. `rgw_episodes` stays the
// authoritative outcome record and its schema is untouched. A failure of
// anything in this section never affects walking, motor dispatch or callbacks.

/// Graph size the predictor loads at boot.
pub const PREDICTOR_MAX_NODES: i64 = 32768;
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
    lifecycle_revision BIGINT NOT NULL DEFAULT 0,
    surprise_applied  BOOLEAN NOT NULL DEFAULT FALSE,
    shadow            JSONB,
    graph_key         TEXT NOT NULL DEFAULT '',
    outcome_fingerprint TEXT,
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
    graph_key         TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (persona_key, graph_key, revision)
);
ALTER TABLE rgw_world_transitions ADD COLUMN IF NOT EXISTS lifecycle_revision BIGINT NOT NULL DEFAULT 0;
ALTER TABLE rgw_world_models ADD COLUMN IF NOT EXISTS graph_key TEXT NOT NULL DEFAULT '';
ALTER TABLE rgw_world_transitions ADD COLUMN IF NOT EXISTS graph_key TEXT NOT NULL DEFAULT '';
ALTER TABLE rgw_world_transitions ADD COLUMN IF NOT EXISTS outcome_fingerprint TEXT;
-- A checkpoint is addressed per graph: (persona_key, graph_key, revision).
-- Tables created before that carry the key (persona_key, revision), under
-- which two graphs with the same encoder could store only one row. Rows that
-- were unique under the old key are unique under the new one, so the key is
-- replaced in place. Checked again under the lock, so two processes booting
-- at once replace it once; a table that already has the key is left alone.
DO $$
DECLARE
    models CONSTANT regclass := to_regclass('rgw_world_models');
    wanted CONSTANT text[] := ARRAY['persona_key', 'graph_key', 'revision'];
    held text;
    held_columns text[];
BEGIN
    FOR attempt IN 1..2 LOOP
        held := NULL;
        held_columns := NULL;
        SELECT c.conname,
               (SELECT array_agg(a.attname::text ORDER BY k.ord)
                  FROM unnest(c.conkey) WITH ORDINALITY AS k(attnum, ord)
                  JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum)
          INTO held, held_columns
          FROM pg_constraint c
         WHERE c.conrelid = models AND c.contype = 'p';
        EXIT WHEN held_columns IS NOT DISTINCT FROM wanted;
        IF attempt = 1 THEN
            EXECUTE format('LOCK TABLE %s IN ACCESS EXCLUSIVE MODE', models);
        ELSE
            IF held IS NOT NULL THEN
                EXECUTE format('ALTER TABLE %s DROP CONSTRAINT %I', models, held);
            END IF;
            EXECUTE format('ALTER TABLE %s ADD PRIMARY KEY (persona_key, graph_key, revision)', models);
        END IF;
    END LOOP;
END
$$;
-- OFFSET prevents automatic updates through this compatibility view.
CREATE OR REPLACE VIEW rgw_world_decisions AS SELECT * FROM rgw_world_transitions OFFSET 0;
";

/// Connections the predictor may hold. The motor gate, the walker and every
/// request handler use the main pool; nothing the predictor does can take a
/// connection from them.
const PREDICTOR_POOL_CONNECTIONS: u32 = 2;
/// Server-side limits on every predictor statement.
const PREDICTOR_STATEMENT_TIMEOUT_MS: u64 = 5_000;
const PREDICTOR_LOCK_TIMEOUT_MS: u64 = 2_000;
/// Client-side limits on the steps of the predictor's boot.
const PREDICTOR_STEP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const PREDICTOR_GRAPH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
/// Rows per page when loading the graph: each page is decoded in a short
/// burst and the task yields between pages.
const PREDICTOR_NODE_PAGE: i64 = 256;
const PREDICTOR_EDGE_PAGE: i64 = 4096;

/// A small pool of the predictor's own, to the same database as `main`, with
/// statement and lock timeouts on every connection. Opens no connection until
/// it is first used.
pub fn predictor_pool(main: &PgPool) -> PgPool {
    PgPoolOptions::new()
        .max_connections(PREDICTOR_POOL_CONNECTIONS)
        .min_connections(0)
        .acquire_timeout(std::time::Duration::from_secs(2))
        .after_connect(|conn, _meta| {
            Box::pin(async move {
                sqlx::query(&format!("SET statement_timeout = {PREDICTOR_STATEMENT_TIMEOUT_MS}"))
                    .execute(&mut *conn)
                    .await?;
                sqlx::query(&format!("SET lock_timeout = {PREDICTOR_LOCK_TIMEOUT_MS}")).execute(&mut *conn).await?;
                Ok(())
            })
        })
        .connect_lazy_with((*main.connect_options()).clone())
}

/// `Err` for a step that failed or did not finish in time.
async fn bounded<T>(
    budget: std::time::Duration,
    step: impl std::future::Future<Output = Result<T, sqlx::Error>>,
) -> Result<T, sqlx::Error> {
    tokio::time::timeout(budget, step).await.unwrap_or(Err(sqlx::Error::PoolTimedOut))
}

/// Create the sidecar tables if they are missing. Safe to run on every boot.
pub async fn ensure_predictor_schema(pool: &PgPool) -> Result<(), sqlx::Error> {
    ensure_sidecar_schema(pool, true).await
}

// ── Live loop sidecar: durable learning and node metadata ────────
// Two more tables owned by RGW. `rgw_world_learning` holds the learning
// engine as one validated JSON document per (persona_key, graph_key).
// `rgw_world_node_meta` holds what RGW needs to know about a host node and
// the host schema has no column for: its reasoning status, and whether a
// text may be spoken to which listener. Host tables are read, never altered.

const LIVE_LOOP_DDL: &str = "
CREATE TABLE IF NOT EXISTS rgw_world_learning (
    persona_key TEXT NOT NULL,
    graph_key   TEXT NOT NULL,
    payload     JSONB NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (persona_key, graph_key)
);
CREATE TABLE IF NOT EXISTS rgw_world_node_meta (
    persona_key    TEXT NOT NULL,
    node_id        INT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'observed_active',
    approved       BOOLEAN NOT NULL DEFAULT FALSE,
    listener_scope TEXT NOT NULL DEFAULT '',
    utterance_text TEXT,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (persona_key, node_id)
);
";

/// Only the two live-loop tables. This is what a first save creates when the
/// predictor is off and [`ensure_predictor_schema`] never ran.
pub async fn ensure_live_loop_schema(pool: &PgPool) -> Result<(), sqlx::Error> {
    ensure_sidecar_schema(pool, false).await
}

async fn ensure_sidecar_schema(pool: &PgPool, predictor: bool) -> Result<(), sqlx::Error> {
    // Concurrent CREATE TABLE IF NOT EXISTS can still race in pg_type.
    let mut tx = pool.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('rgw_world_schema')::bigint)").execute(&mut *tx).await?;
    if predictor {
        sqlx::Executor::execute(&mut *tx, PREDICTOR_DDL).await?;
    }
    sqlx::Executor::execute(&mut *tx, LIVE_LOOP_DDL).await?;
    tx.commit().await
}

async fn table_exists(pool: &PgPool, table: &str) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar("SELECT to_regclass($1) IS NOT NULL").bind(table).fetch_one(pool).await
}

// ── Sandbox sidecar: staged dreams, counterfactuals and hypotheses ──
// Two more RGW-owned tables, one row per staged entry, isolated by
// (persona_key, graph_key). They exist so that speculation has somewhere to
// be staged separately. Only a wake commit inserts lived edges.
// The tables are created by the first
// write and by nothing else; a read of a database that never staged anything
// creates nothing.

const SANDBOX_DDL: &str = "
CREATE TABLE IF NOT EXISTS rgw_world_sandbox_nodes (
    persona_key      TEXT NOT NULL,
    graph_key        TEXT NOT NULL,
    id               BIGINT NOT NULL,
    origin           TEXT NOT NULL,
    epoch            TEXT NOT NULL DEFAULT 'hypothetical',
    node_id          INT NOT NULL,
    label            TEXT NOT NULL DEFAULT '',
    assumed_status   TEXT NOT NULL DEFAULT 'unknown',
    coherence        REAL NOT NULL,
    prediction_error REAL,
    created_at_secs  DOUBLE PRECISION NOT NULL,
    expires_at_secs  DOUBLE PRECISION NOT NULL,
    status           TEXT NOT NULL DEFAULT 'staged',
    PRIMARY KEY (persona_key, graph_key, id)
);
CREATE TABLE IF NOT EXISTS rgw_world_sandbox_edges (
    persona_key      TEXT NOT NULL,
    graph_key        TEXT NOT NULL,
    id               BIGINT NOT NULL,
    origin           TEXT NOT NULL,
    epoch            TEXT NOT NULL DEFAULT 'hypothetical',
    source_node      INT NOT NULL,
    target_node      INT NOT NULL,
    relation         TEXT NOT NULL,
    coherence        REAL NOT NULL,
    prediction_error REAL,
    created_at_secs  DOUBLE PRECISION NOT NULL,
    expires_at_secs  DOUBLE PRECISION NOT NULL,
    status           TEXT NOT NULL DEFAULT 'staged',
    PRIMARY KEY (persona_key, graph_key, id)
);
ALTER TABLE rgw_world_sandbox_edges ADD COLUMN IF NOT EXISTS weight REAL NOT NULL DEFAULT 0.5,
    ADD COLUMN IF NOT EXISTS emotional_charge REAL NOT NULL DEFAULT 0;
";

/// Create the two sandbox tables if they are missing. Called by the first
/// write to a sandbox; safe to call again.
pub async fn ensure_sandbox_schema(pool: &PgPool) -> Result<(), sqlx::Error> {
    let mut tx = pool.begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('rgw_world_schema')::bigint)").execute(&mut *tx).await?;
    sqlx::Executor::execute(&mut *tx, SANDBOX_DDL).await?;
    // A bounded, unique slot per scope also protects against concurrent
    // inserts outside the application. Backfill earlier schemas atomically.
    for (table, limit) in [
        ("rgw_world_sandbox_nodes", crate::sandbox::MAX_SANDBOX_NODES),
        ("rgw_world_sandbox_edges", crate::sandbox::MAX_SANDBOX_EDGES),
    ] {
        let installed = sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS (SELECT FROM pg_attribute WHERE attrelid = to_regclass($1) AND attname = 'slot' AND NOT attisdropped)",
        ).bind(table).fetch_one(&mut *tx).await?;
        if !installed {
            let migration = format!("
                ALTER TABLE {table} ADD COLUMN slot integer CHECK (slot BETWEEN 1 AND {limit});
                WITH numbered AS (
                    SELECT persona_key, graph_key, id, row_number() OVER (PARTITION BY persona_key, graph_key ORDER BY id)::integer AS slot
                    FROM {table}
                )
                UPDATE {table} AS t SET slot = n.slot FROM numbered AS n
                WHERE t.persona_key = n.persona_key AND t.graph_key = n.graph_key AND t.id = n.id;
                ALTER TABLE {table} ALTER COLUMN slot SET NOT NULL, ADD UNIQUE (persona_key, graph_key, slot);
            ");
            sqlx::Executor::execute(&mut *tx, migration.as_str()).await?;
        }
    }
    tx.commit().await
}

fn sandbox_refused(error: crate::sandbox::SandboxError) -> sqlx::Error {
    sqlx::Error::Decode(Box::new(error))
}

fn sandbox_unreadable(column: &str, value: &str) -> sqlx::Error {
    sqlx::Error::Decode(format!("sandbox row has an unreadable {column}: {value:?}").into())
}

async fn read_sandbox(conn: &mut sqlx::PgConnection, persona_key: &str, graph_key: &str) -> Result<crate::sandbox::SandboxGraph, sqlx::Error> {
    use crate::reasoning::{NodeStatus, TemporalEpoch};
    use crate::sandbox::{MAX_SANDBOX_EDGES, MAX_SANDBOX_NODES, SandboxEdge, SandboxGraph, SandboxNode, SandboxOrigin, SandboxStatus};
    let origin = |text: String| SandboxOrigin::from_stored(&text).ok_or_else(|| sandbox_unreadable("origin", &text));
    let status = |text: String| SandboxStatus::from_stored(&text).ok_or_else(|| sandbox_unreadable("status", &text));
    // One row over the cap is fetched, so that an oversized sandbox is
    // refused by `from_parts` instead of being silently cut.
    let rows = sqlx::query(
        "SELECT id, origin, epoch, node_id, label, assumed_status, coherence, prediction_error, created_at_secs, expires_at_secs, status \
         FROM rgw_world_sandbox_nodes WHERE persona_key = $1 AND graph_key = $2 ORDER BY id LIMIT $3",
    )
    .bind(persona_key)
    .bind(graph_key)
    .bind(MAX_SANDBOX_NODES as i64 + 1)
    .fetch_all(&mut *conn)
    .await?;
    let mut nodes = Vec::with_capacity(rows.len());
    for row in &rows {
        nodes.push(SandboxNode {
            id: row.try_get("id")?,
            origin: origin(row.try_get("origin")?)?,
            epoch: TemporalEpoch::from_stored(&row.try_get::<String, _>("epoch")?),
            node: row.try_get("node_id")?,
            label: row.try_get("label")?,
            assumed_status: NodeStatus::from_stored(&row.try_get::<String, _>("assumed_status")?),
            coherence: row.try_get("coherence")?,
            prediction_error: row.try_get("prediction_error")?,
            created_at_secs: row.try_get("created_at_secs")?,
            expires_at_secs: row.try_get("expires_at_secs")?,
            status: status(row.try_get("status")?)?,
        });
    }
    let rows = sqlx::query(
        "SELECT id, origin, epoch, source_node, target_node, relation,
                COALESCE((to_jsonb(e)->>'weight')::real, 0.5)::real AS weight,
                COALESCE((to_jsonb(e)->>'emotional_charge')::real, 0)::real AS emotional_charge, coherence, prediction_error, created_at_secs, expires_at_secs, status \
         FROM rgw_world_sandbox_edges e WHERE persona_key = $1 AND graph_key = $2 ORDER BY id LIMIT $3",
    )
    .bind(persona_key)
    .bind(graph_key)
    .bind(MAX_SANDBOX_EDGES as i64 + 1)
    .fetch_all(&mut *conn)
    .await?;
    let mut edges = Vec::with_capacity(rows.len());
    for row in &rows {
        edges.push(SandboxEdge {
            id: row.try_get("id")?,
            origin: origin(row.try_get("origin")?)?,
            epoch: TemporalEpoch::from_stored(&row.try_get::<String, _>("epoch")?),
            source_node: row.try_get("source_node")?,
            target_node: row.try_get("target_node")?,
            relation: row.try_get("relation")?,
            weight: row.try_get("weight")?,
            emotional_charge: row.try_get("emotional_charge")?,
            coherence: row.try_get("coherence")?,
            prediction_error: row.try_get("prediction_error")?,
            created_at_secs: row.try_get("created_at_secs")?,
            expires_at_secs: row.try_get("expires_at_secs")?,
            status: status(row.try_get("status")?)?,
        });
    }
    SandboxGraph::from_parts(nodes, edges).map_err(sandbox_refused)
}

/// The stored sandbox of this namespace and graph; empty when nothing was
/// ever staged (including: the tables do not exist). Reads only, creates
/// nothing. Fails closed: rows that do not decode or break a bound of the
/// sandbox are an `Err`, never a partly loaded sandbox.
pub async fn load_sandbox(pool: &PgPool, persona_key: &str, graph_key: &str) -> Result<crate::sandbox::SandboxGraph, sqlx::Error> {
    let mut tx = predictor_graph_snapshot(pool).await?;
    let tables = sqlx::query_as::<_, (bool, bool)>(
        "SELECT to_regclass('rgw_world_sandbox_nodes') IS NOT NULL, to_regclass('rgw_world_sandbox_edges') IS NOT NULL",
    ).fetch_one(&mut *tx).await?;
    let graph = match tables {
        (false, false) => crate::sandbox::SandboxGraph::new(),
        (true, true) => read_sandbox(&mut tx, persona_key, graph_key).await?,
        _ => return Err(sqlx::Error::Protocol("incomplete sandbox schema".into())),
    };
    tx.commit().await?;
    Ok(graph)
}

/// Load the sandbox, apply `change`, and store what it left, as one
/// transaction under a lock on `(persona_key, graph_key)`: two writers never
/// interleave, and a reader never sees half a change.
///
/// Staging changes sidecar rows only.
/// Creates the tables on first use. When `change` leaves the sandbox as it
/// was, nothing is written.
pub async fn update_sandbox<T>(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
    change: impl FnOnce(&mut crate::sandbox::SandboxGraph) -> T,
) -> Result<T, sqlx::Error> {
    ensure_sandbox_schema(pool).await?;
    let mut tx = pool.begin().await?;
    lock_sandbox(&mut tx, persona_key, graph_key).await?;
    let mut sandbox = read_sandbox(&mut tx, persona_key, graph_key).await?;
    let before = sandbox.clone();
    let out = change(&mut sandbox);
    if sandbox != before {
        store_sandbox(&mut tx, persona_key, graph_key, &sandbox).await?;
    }
    tx.commit().await?;
    Ok(out)
}

async fn lock_sandbox(tx: &mut sqlx::PgConnection, persona_key: &str, graph_key: &str) -> Result<(), sqlx::Error> {
    sqlx::query("SELECT pg_advisory_xact_lock(hashtext('rgw_world_sandbox/' || $1 || '/' || $2)::bigint)")
        .bind(persona_key)
        .bind(graph_key)
        .execute(&mut *tx)
        .await?;
    Ok(())
}

async fn store_sandbox(tx: &mut sqlx::PgConnection, persona_key: &str, graph_key: &str, sandbox: &crate::sandbox::SandboxGraph) -> Result<(), sqlx::Error> {
    let encode = |error: serde_json::Error| sqlx::Error::Encode(Box::new(error));
    let nodes = serde_json::to_string(sandbox.nodes()).map_err(encode)?;
    let edges = serde_json::to_string(sandbox.edges()).map_err(encode)?;
    for table in ["rgw_world_sandbox_nodes", "rgw_world_sandbox_edges"] {
        sqlx::query(&format!("DELETE FROM {table} WHERE persona_key = $1 AND graph_key = $2")).bind(persona_key).bind(graph_key).execute(&mut *tx).await?;
    }
    // The rows travel as one JSON document each; the column list is fixed here.
    sqlx::query(
        "INSERT INTO rgw_world_sandbox_nodes (persona_key, graph_key, id, origin, epoch, node_id, label, assumed_status, \
            coherence, prediction_error, created_at_secs, expires_at_secs, status, slot) \
         SELECT $1, $2, r.id, r.origin, r.epoch, r.node, r.label, r.assumed_status, \
            r.coherence, r.prediction_error, r.created_at_secs, r.expires_at_secs, r.status, row_number() OVER (ORDER BY r.id)::integer \
         FROM jsonb_to_recordset($3::text::jsonb) AS r(id BIGINT, origin TEXT, epoch TEXT, node INT, label TEXT, assumed_status TEXT, \
            coherence REAL, prediction_error REAL, created_at_secs DOUBLE PRECISION, expires_at_secs DOUBLE PRECISION, status TEXT)",
    )
    .bind(persona_key)
    .bind(graph_key)
    .bind(&nodes)
    .execute(&mut *tx)
    .await?;
    sqlx::query(
        "INSERT INTO rgw_world_sandbox_edges (persona_key, graph_key, id, origin, epoch, source_node, target_node, relation, weight, emotional_charge, \
            coherence, prediction_error, created_at_secs, expires_at_secs, status, slot) \
         SELECT $1, $2, r.id, r.origin, r.epoch, r.source_node, r.target_node, r.relation, r.weight, r.emotional_charge, \
            r.coherence, r.prediction_error, r.created_at_secs, r.expires_at_secs, r.status, row_number() OVER (ORDER BY r.id)::integer \
         FROM jsonb_to_recordset($3::text::jsonb) AS r(id BIGINT, origin TEXT, epoch TEXT, source_node INT, target_node INT, relation TEXT, weight REAL, emotional_charge REAL, \
            coherence REAL, prediction_error REAL, created_at_secs DOUBLE PRECISION, expires_at_secs DOUBLE PRECISION, status TEXT)",
    )
    .bind(persona_key)
    .bind(graph_key)
    .bind(&edges)
    .execute(&mut *tx)
    .await?;
    Ok(())
}

/// A commit serializes with staging and freezes lived edges, endpoints and
/// observed statuses until both the inserts and verdicts are durable.
pub async fn wake_edges(
    pool: &PgPool, persona: &str, key: &str, observed: Option<&[i32]>,
    gate: &crate::sandbox::PromotionGate, commit: bool,
) -> Result<(crate::sandbox::PromotionBatch, crate::sandbox::SandboxCounts), sqlx::Error> {
    use crate::reasoning::{CausalRelation, MAX_REASONING_EDGES};
    use crate::sandbox::{PromotionBatch, SandboxStatus};
    if commit {
        ensure_sandbox_schema(pool).await?;
    }
    let mut tx = pool.begin().await?;
    sqlx::query("SET LOCAL statement_timeout = '5s'").execute(&mut *tx).await?;
    if commit {
        lock_sandbox(&mut tx, persona, key).await?;
        sqlx::query("LOCK TABLE memory_vectors IN SHARE MODE").execute(&mut *tx).await?;
        sqlx::query("LOCK TABLE memory_edges IN SHARE ROW EXCLUSIVE MODE").execute(&mut *tx).await?;
        if sqlx::query_scalar::<_, bool>("SELECT to_regclass('rgw_world_node_meta') IS NOT NULL").fetch_one(&mut *tx).await? {
            sqlx::query("LOCK TABLE rgw_world_node_meta IN SHARE MODE").execute(&mut *tx).await?;
        }
    } else {
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY").execute(&mut *tx).await?;
        if sqlx::query_scalar::<_, bool>("SELECT to_regclass('rgw_world_sandbox_edges') IS NULL AND to_regclass('rgw_world_sandbox_nodes') IS NULL").fetch_one(&mut *tx).await? {
            return Ok(Default::default());
        }
    }
    let mut sandbox = read_sandbox(&mut tx, persona, key).await?;
    let before = sandbox.clone();
    let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let has_persona = check_graph_owner(&mut tx, &scope, true).await?;
    // Include every causal component. A hop-limited walk could miss the
    // far end of a cycle. Refuse an oversized graph instead of sampling.
    let filter = if scope.persona.is_some() {
        "AND EXISTS (SELECT 1 FROM memory_vectors WHERE id = e.source_id AND persona = $3)
         AND EXISTS (SELECT 1 FROM memory_vectors WHERE id = e.target_id AND persona = $3)"
    } else { "AND $3::text IS NULL" };
    let causal: Vec<_> = CausalRelation::ALL.iter().map(|r| r.as_str()).collect();
    let rows: Vec<(i32, i32)> = sqlx::query_as(&format!(
        "SELECT source_id, target_id FROM memory_edges e WHERE lower(btrim(edge_type)) = ANY($1) {filter} LIMIT $2"
    )).bind(causal).bind(MAX_REASONING_EDGES as i64 + 1).bind(&scope.persona).fetch_all(&mut *tx).await?;
    let mut seeds: Vec<_> = rows.iter().flat_map(|&(a, b)| [a, b]).collect();
    seeds.extend(sandbox.edges().iter().filter(|e| e.status == SandboxStatus::Staged && e.expires_at_secs > crate::core::now())
        .flat_map(|e| [e.source_node, e.target_node]));
    seeds.sort_unstable();
    seeds.dedup();
    let refused = PromotionBatch { refused: true, ..Default::default() };
    if rows.len() > MAX_REASONING_EDGES || seeds.len() > MAX_REASONING_EDGES {
        return Ok((refused, sandbox.counts()));
    }
    let lived = read_reasoning_graph(&mut tx, scope.persona, has_persona, persona, &seeds, 0).await?;
    if lived.truncated || lived.graph.edges.len() != rows.len() {
        return Ok((refused, sandbox.counts()));
    }
    let mut batch = sandbox.validate_lived_edges(&lived.graph, observed, gate, crate::core::now());
    if commit && !batch.refused && before != sandbox {
        for edge in &batch.edges {
            batch.host_writes += sqlx::query(
                "INSERT INTO memory_edges (source_id, target_id, edge_type, weight, emotional_charge, traversal_count, last_traversed, created_at)
                 VALUES ($1, $2, $3, $4, $5, 0, NOW(), NOW())
                 ON CONFLICT (source_id, target_id, edge_type) DO NOTHING"
            ).bind(edge.source_node).bind(edge.target_node).bind(&edge.relation)
                .bind(edge.weight).bind(edge.emotional_charge).execute(&mut *tx).await?.rows_affected() as u32;
        }
        store_sandbox(&mut tx, persona, key, &sandbox).await?;
    }
    tx.commit().await?;
    Ok((batch, sandbox.counts()))
}

/// The stored learning engine of this namespace and graph. `Ok(None)` when
/// nothing was ever saved (including: the table does not exist yet).
///
/// Fails closed: a document that is too large is not fetched, and one that
/// does not decode or breaks a bound of the engine is an `Err`, never a
/// partly loaded engine and never mistaken for "nothing stored".
pub async fn load_learning_state(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
) -> Result<Option<crate::learning::LearningEngine>, sqlx::Error> {
    Ok(load_learning_snapshot(pool, persona_key, graph_key).await?.map(|(engine, _)| engine))
}

// Read the row version in the same statement as the document it identifies.
async fn load_learning_snapshot(
    pool: &PgPool, persona_key: &str, graph_key: &str,
) -> Result<Option<(crate::learning::LearningEngine, String)>, sqlx::Error> {
    if !table_exists(pool, "rgw_world_learning").await? {
        return Ok(None);
    }
    let limit = crate::learning::MAX_LEARNING_PAYLOAD_BYTES as i64;
    // The size is decided by the server, so an oversized row never crosses the wire.
    let row = sqlx::query(
        "SELECT s.version, s.bytes, CASE WHEN s.bytes <= $3 THEN s.body END AS body \
         FROM (SELECT xmin::text AS version, octet_length(payload::text)::bigint AS bytes, payload::text AS body \
               FROM rgw_world_learning WHERE persona_key = $1 AND graph_key = $2) s",
    )
    .bind(persona_key)
    .bind(graph_key)
    .bind(limit)
    .fetch_optional(pool)
    .await?;
    let Some(row) = row else { return Ok(None) };
    let bytes: i64 = row.try_get("bytes")?;
    let body: Option<String> = row.try_get("body")?;
    let refused = |error: crate::learning::PersistError| sqlx::Error::Decode(Box::new(error));
    let Some(body) = body else {
        return Err(refused(crate::learning::PersistError::TooLarge { bytes: bytes.max(0) as usize, limit: limit as usize }));
    };
    let version = row.try_get("version")?;
    let engine = crate::learning::LearningEngine::from_payload(&body).map_err(refused)?;
    Ok(Some((engine, version)))
}

// A missing snapshot permits only creation. An existing snapshot permits
// only replacement of that exact row version, never recreation after deletion.
async fn write_learning_snapshot(
    pool: &PgPool, persona_key: &str, graph_key: &str, payload: &str, expected: Option<&str>,
) -> Result<Option<String>, sqlx::Error> {
    let limit = crate::learning::MAX_LEARNING_PAYLOAD_BYTES;
    if payload.len() > limit {
        return Err(sqlx::Error::Encode(Box::new(crate::learning::PersistError::TooLarge { bytes: payload.len(), limit })));
    }
    // JSONB expands whitespace and numeric exponents. Check the actual
    // restart representation before writing, in the same statement.
    let sql = if expected.is_some() {
        "UPDATE rgw_world_learning SET payload = $3::text::jsonb, updated_at = NOW()
         WHERE persona_key = $1 AND graph_key = $2 AND xmin::text = $5
           AND octet_length(($3::text::jsonb)::text) <= $4 RETURNING xmin::text"
    } else {
        "INSERT INTO rgw_world_learning (persona_key, graph_key, payload)
         SELECT $1, $2, $3::text::jsonb WHERE octet_length(($3::text::jsonb)::text) <= $4
         ON CONFLICT (persona_key, graph_key) DO NOTHING RETURNING xmin::text"
    };
    let mut query = sqlx::query_scalar(sql).bind(persona_key).bind(graph_key).bind(payload).bind(limit as i32);
    if let Some(version) = expected {
        query = query.bind(version);
    }
    query.fetch_optional(pool).await
}

/// Initial import only. Replacements require the snapshot held by LearningStore.
pub async fn save_learning_payload(pool: &PgPool, persona_key: &str, graph_key: &str, payload: &str) -> Result<(), sqlx::Error> {
    crate::learning::LearningEngine::from_payload(payload).map_err(|e| sqlx::Error::Encode(Box::new(e)))?;
    write_learning_snapshot(pool, persona_key, graph_key, payload, None).await?
        .map(|_| ()).ok_or_else(|| sqlx::Error::Protocol("learning row exists or exceeds storage limit".into()))
}

/// Initial import of a validated engine.
pub async fn save_learning_state(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
    engine: &crate::learning::LearningEngine,
) -> Result<(), sqlx::Error> {
    let payload = engine.to_payload().map_err(|e| sqlx::Error::Encode(Box::new(e)))?;
    save_learning_payload(pool, persona_key, graph_key, &payload).await
}

/// Where the running learning engine is kept, and whether it may be written.
///
/// It is written only after it changed, so an instance nobody teaches never
/// creates a table or a row. And it is never written after a failed load:
/// state that could not be read (database error, oversized or invalid
/// document) is left exactly as it is for an operator to look at, instead of
/// being replaced by the empty engine the process then started with.
pub struct LearningStore {
    pool: PgPool,
    persona_key: String,
    graph_key: String,
    blocked: std::sync::Arc<std::sync::atomic::AtomicBool>,
    version: tokio::sync::Mutex<Option<String>>,
    schema_ready: std::sync::atomic::AtomicBool,
    saved_generation: std::sync::atomic::AtomicU64,
}

impl LearningStore {
    /// Load the stored engine, or start empty. Never fails the boot: an
    /// unreadable state is reported and the store becomes read-only.
    pub async fn open(pool: PgPool, persona_key: &str, graph_key: &str) -> (LearningStore, crate::learning::LearningEngine) {
        let loaded = if graph_key.is_empty() {
            Err(sqlx::Error::Protocol("no verified learning graph identity".into()))
        } else {
            bounded(PREDICTOR_STEP_TIMEOUT, load_learning_snapshot(&pool, persona_key, graph_key)).await
        };
        let (engine, version, writable) = match loaded {
            Ok(Some((engine, version))) => {
                tracing::info!(observations = engine.stats().external_observations, vocabulary = engine.stats().vocabulary_entries,
                    rendered = engine.stats().rendered_expressions, "[learning] state restored");
                (engine, Some(version), true)
            }
            Ok(None) => (Default::default(), None, true),
            Err(error) => {
                tracing::error!(%error, "[learning] stored state could not be loaded; starting empty and NOT saving over it \
                    (repair or delete the rgw_world_learning row, then restart)");
                (Default::default(), None, false)
            }
        };
        engine.save_blocked.store(!writable, std::sync::atomic::Ordering::Release);
        let store = LearningStore {
            pool,
            persona_key: persona_key.to_string(),
            graph_key: graph_key.to_string(),
            blocked: engine.save_blocked.clone(),
            version: tokio::sync::Mutex::new(version),
            schema_ready: Default::default(),
            saved_generation: std::sync::atomic::AtomicU64::new(engine.generation()),
        };
        (store, engine)
    }

    pub fn writable(&self) -> bool {
        !self.blocked.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Save the engine if it changed since the last save. `Ok(true)` when a
    /// document was written. The lock is held only to serialize.
    pub async fn save_if_changed(&self, learning: &std::sync::Mutex<crate::learning::LearningEngine>) -> Result<bool, sqlx::Error> {
        use std::sync::atomic::Ordering;
        // Serialize the entire snapshot/write sequence, including shutdown.
        let mut version = self.version.lock().await;
        if !self.writable() {
            return Ok(false);
        }
        let (generation, payload) = {
            let engine = learning.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if engine.generation() == self.saved_generation.load(Ordering::SeqCst) {
                return Ok(false);
            }
            (engine.generation(), engine.to_payload().map_err(|e| {
                self.blocked.store(true, Ordering::Release);
                sqlx::Error::Encode(Box::new(e))
            })?)
        };
        if !self.schema_ready.load(Ordering::SeqCst) {
            bounded(PREDICTOR_STEP_TIMEOUT, ensure_live_loop_schema(&self.pool)).await?;
            self.schema_ready.store(true, Ordering::SeqCst);
        }
        let saved = bounded(PREDICTOR_STEP_TIMEOUT, write_learning_snapshot(
            &self.pool, &self.persona_key, &self.graph_key, &payload, version.as_deref(),
        )).await?;
        let Some(next) = saved else {
            self.blocked.store(true, Ordering::Release);
            return Err(sqlx::Error::Protocol("learning snapshot changed or exceeds JSONB limit; saves blocked".into()));
        };
        *version = Some(next);
        self.saved_generation.store(generation, Ordering::SeqCst);
        Ok(true)
    }
}

/// What RGW records about one host node. The row is RGW's; the node is not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeMeta {
    pub node_id: i32,
    pub status: crate::reasoning::NodeStatus,
    /// Whether `utterance_text` may be spoken at all. Closed by default.
    pub approved: bool,
    /// The one listener scope it may be spoken to.
    pub listener_scope: String,
    pub utterance_text: Option<String>,
}

/// Insert or replace the metadata of one node in this namespace.
pub async fn save_node_meta(pool: &PgPool, persona_key: &str, meta: &NodeMeta) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO rgw_world_node_meta (persona_key, node_id, status, approved, listener_scope, utterance_text, updated_at) \
         VALUES ($1, $2, $3, $4, $5, $6, NOW()) \
         ON CONFLICT (persona_key, node_id) DO UPDATE SET status = EXCLUDED.status, approved = EXCLUDED.approved, \
            listener_scope = EXCLUDED.listener_scope, utterance_text = EXCLUDED.utterance_text, updated_at = NOW()",
    )
    .bind(persona_key)
    .bind(meta.node_id)
    .bind(meta.status.as_str())
    .bind(meta.approved)
    .bind(&meta.listener_scope)
    .bind(&meta.utterance_text)
    .execute(pool)
    .await?;
    Ok(())
}

/// Most hops [`load_reasoning_graph_for_nodes`] follows from its seeds.
pub const MAX_REASONING_HOPS: u32 = 8;

/// A graph loaded from the database, and whether it is all there is.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedReasoningGraph {
    pub graph: crate::reasoning::ReasoningGraph,
    /// A node or edge within reach was left out because a size limit was
    /// hit. A deduction over such a graph may miss a blocker, so a caller
    /// that decides legality from it must not treat it as complete.
    pub truncated: bool,
}

// These readers also expose nodes without embeddings, so check every owner.
async fn live_graph_snapshot(pool: &PgPool) -> Result<(sqlx::Transaction<'static, sqlx::Postgres>, Option<String>, bool), sqlx::Error> {
    let scope = crate::predictor::GraphScope::from_env_value(std::env::var("RGW_JEPA_GRAPH_PERSONA").ok().as_deref());
    let mut tx = predictor_graph_snapshot(pool).await?;
    sqlx::query("SET LOCAL statement_timeout = '5s'").execute(&mut *tx).await?;
    let has_persona = check_graph_owner(&mut tx, &scope, true).await?;
    Ok((tx, scope.persona, has_persona))
}

/// Restrict speculative walks to the same owner as the live graph.
pub async fn dream_nodes(pool: &PgPool, ids: &[i32]) -> Result<std::collections::HashSet<i32>, sqlx::Error> {
    let (mut tx, owner, has_persona) = live_graph_snapshot(pool).await?;
    let scope = GraphScope::from_env();
    let visible = scope.visibility("v", 3, has_persona);
    let filter = if owner.is_some() { "persona = $2" } else { "$2::text IS NULL" };
    let nodes = sqlx::query_scalar::<_, i32>(&format!("SELECT v.id FROM memory_vectors v WHERE v.id = ANY($1::integer[]) AND {filter} AND {visible}"))
        .bind(ids)
        .bind(owner.as_deref())
        .bind(&scope.excluded).bind(&scope.personas).bind(&scope.excluded_personas)
        .fetch_all(&mut *tx)
        .await?;
    tx.commit().await?;
    Ok(nodes.into_iter().collect())
}

/// The typed neighbourhood of `seed_node_ids`: every node reachable in at
/// most `max_hops` steps along a causal edge, in either direction, with the
/// causal edges among those nodes. At most
/// [`MAX_REASONING_NODES`](crate::reasoning::MAX_REASONING_NODES) nodes and
/// [`MAX_REASONING_EDGES`](crate::reasoning::MAX_REASONING_EDGES) edges.
///
/// Nodes come from `memory_vectors`, edges from `memory_edges`, and the
/// status of a node from `rgw_world_node_meta` in `persona_key`'s namespace:
/// a node without a row there is `unknown`. An edge counts only if its
/// `edge_type` is one of the seven names of
/// [`CausalRelation::from_edge_type`](crate::reasoning::CausalRelation::from_edge_type),
/// read as `source relation target`; any other edge type is associative and
/// is not followed. Deterministic: nodes ascending by id, edges by hop and id.
pub async fn load_reasoning_graph_for_nodes(
    pool: &PgPool,
    persona_key: &str,
    seed_node_ids: &[i32],
    max_hops: u32,
) -> Result<LoadedReasoningGraph, sqlx::Error> {
    let (mut tx, owner, has_persona) = live_graph_snapshot(pool).await?;
    read_reasoning_graph(&mut tx, owner, has_persona, persona_key, seed_node_ids, max_hops).await
}

async fn read_reasoning_graph(tx: &mut sqlx::PgConnection, owner: Option<String>, has_persona: bool, persona_key: &str, seed_node_ids: &[i32], max_hops: u32) -> Result<LoadedReasoningGraph, sqlx::Error> {
    use crate::reasoning::{CausalEdge, CausalRelation, FactNode, MAX_NODE_LABEL_CHARS, MAX_REASONING_EDGES, MAX_REASONING_NODES, NodeStatus, ReasoningGraph};
    use std::collections::BTreeSet;

    if seed_node_ids.len() > MAX_REASONING_EDGES {
        return Err(sqlx::Error::Protocol("too many reasoning seeds".into()));
    }
    let visibility = GraphScope::from_env();
    let visible = visibility.visibility("v", 4, has_persona);
    let filter = if owner.is_some() { "v.persona = $3" } else { "$3::text IS NULL" };
    let mut truncated = false;
    let mut seeds: Vec<i32> = seed_node_ids.to_vec();
    seeds.sort_unstable();
    seeds.dedup();
    // Only nodes that exist: an id nobody stored is not a fact.
    let mut admitted: BTreeSet<i32> =
        sqlx::query_scalar::<_, i32>(&format!("SELECT id::integer FROM memory_vectors v WHERE id = ANY($1::integer[]) AND {filter} AND {visible} ORDER BY id LIMIT $2"))
            .bind(&seeds)
            .bind(MAX_REASONING_NODES as i64 + 1)
            .bind(owner.as_deref())
            .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
            .fetch_all(&mut *tx)
            .await?
            .into_iter()
            .collect();
    while admitted.len() > MAX_REASONING_NODES {
        admitted.pop_last();
        truncated = true;
    }

    let causal: Vec<String> = CausalRelation::ALL.iter().map(|relation| relation.as_str().to_string()).collect();
    let mut edges: Vec<CausalEdge> = Vec::new();
    let mut seen_edges: Vec<i64> = Vec::new();
    let mut frontier: Vec<i32> = admitted.iter().copied().collect();
    for _ in 0..max_hops.min(MAX_REASONING_HOPS) {
        if frontier.is_empty() {
            break;
        }
        let budget = MAX_REASONING_EDGES - edges.len();
        // Both endpoints must be visible before the edge can consume budget
        // or expand the frontier. The snapshot keeps admitted IDs valid for labels.
        let tenant = if owner.is_some() { "v.persona = $5" } else { "$5::text IS NULL" };
        let visible = visibility.visibility("v", 6, has_persona);
        let filter = format!(
            "EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = memory_edges.source_id AND {tenant} AND {visible})
             AND EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = memory_edges.target_id AND {tenant} AND {visible})"
        );
        let rows = sqlx::query(&format!(
            "SELECT id::bigint AS id, source_id::integer AS source_id, target_id::integer AS target_id, edge_type FROM memory_edges \
             WHERE (source_id = ANY($1::integer[]) OR target_id = ANY($1::integer[])) AND source_id <> target_id \
               AND lower(btrim(edge_type)) = ANY($2) AND id <> ALL($3::bigint[]) \
             AND {filter} ORDER BY memory_edges.id LIMIT $4",
        ))
        .bind(&frontier)
        .bind(&causal)
        .bind(&seen_edges)
        .bind(budget as i64 + 1)
        .bind(owner.as_deref())
        .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
        .fetch_all(&mut *tx)
        .await?;
        truncated |= rows.len() > budget;
        let mut next = Vec::new();
        for row in rows.iter().take(budget) {
            let (id, from, to): (i64, i32, i32) = (row.try_get("id")?, row.try_get("source_id")?, row.try_get("target_id")?);
            let edge_type: String = row.try_get("edge_type")?;
            let Some(relation) = CausalRelation::from_edge_type(&edge_type) else { continue };
            let new: Vec<i32> = [from, to].into_iter().filter(|node| !admitted.contains(node)).collect();
            if admitted.len() + new.len() > MAX_REASONING_NODES {
                truncated = true;
                continue;
            }
            for node in new {
                admitted.insert(node);
                next.push(node);
            }
            seen_edges.push(id);
            edges.push(CausalEdge { from, relation, to });
        }
        frontier = next;
    }
    // Close the neighbourhood: the nodes reached last have not been expanded,
    // so the edges between two of them (or among the seeds, with no hops)
    // are still missing. This admits no new node.
    let ids: Vec<i32> = admitted.iter().copied().collect();
    if !frontier.is_empty() {
        let budget = MAX_REASONING_EDGES - edges.len();
        let rows = sqlx::query(
            "SELECT source_id::integer AS source_id, target_id::integer AS target_id, edge_type FROM memory_edges \
             WHERE source_id = ANY($1::integer[]) AND target_id = ANY($1::integer[]) AND source_id <> target_id \
               AND lower(btrim(edge_type)) = ANY($2) AND id <> ALL($3::bigint[]) \
             ORDER BY id LIMIT $4",
        )
        .bind(&ids)
        .bind(&causal)
        .bind(&seen_edges)
        .bind(budget as i64 + 1)
        .fetch_all(&mut *tx)
        .await?;
        truncated |= rows.len() > budget;
        for row in rows.iter().take(budget) {
            let edge_type: String = row.try_get("edge_type")?;
            if let Some(relation) = CausalRelation::from_edge_type(&edge_type) {
                edges.push(CausalEdge { from: row.try_get("source_id")?, relation, to: row.try_get("target_id")? });
            }
        }
    }

    // Labels and statuses in one read. The metadata table may not exist yet.
    let node_sql = if sqlx::query_scalar::<_, bool>("SELECT to_regclass('rgw_world_node_meta') IS NOT NULL").fetch_one(&mut *tx).await? {
        "SELECT v.id::integer AS id, left(COALESCE(v.document, ''), $3) AS label, left(m.status, 64) AS status \
         FROM memory_vectors v LEFT JOIN rgw_world_node_meta m ON m.persona_key = $2 AND m.node_id = v.id \
         WHERE v.id = ANY($1::integer[]) ORDER BY v.id"
    } else {
        "SELECT v.id::integer AS id, left(COALESCE(v.document, ''), $3) AS label, NULL::text AS status \
         FROM memory_vectors v WHERE v.id = ANY($1::integer[]) AND $2::text IS NOT NULL ORDER BY v.id"
    };
    let rows = sqlx::query(node_sql).bind(&ids).bind(persona_key).bind(MAX_NODE_LABEL_CHARS as i32).fetch_all(&mut *tx).await?;
    let mut nodes = Vec::with_capacity(rows.len());
    for row in &rows {
        let status: Option<String> = row.try_get("status")?;
        nodes.push(FactNode::new(
            row.try_get("id")?,
            row.try_get::<String, _>("label")?,
            status.as_deref().map_or(NodeStatus::Unknown, NodeStatus::from_stored),
        ));
    }
    // A node deleted while the graph was being read takes its edges with it.
    let present: BTreeSet<i32> = nodes.iter().map(|node| node.id).collect();
    edges.retain(|edge| present.contains(&edge.from) && present.contains(&edge.to));
    Ok(LoadedReasoningGraph { graph: ReasoningGraph { nodes, edges }, truncated })
}

/// Utterance candidates recorded for these nodes in `persona_key`'s
/// namespace: one per node that has an `utterance_text`, grounded in that
/// node, ascending by id. `approved` and `listener_scope` are returned as
/// stored, so the expression gate decides and reports as for any candidate;
/// loading never approves anything. Text longer than an utterance may be is
/// cut one character past the limit, which is enough for the gate to refuse
/// it as too long without loading the rest.
pub async fn load_utterance_candidates(
    pool: &PgPool,
    persona_key: &str,
    seed_node_ids: &[i32],
) -> Result<Vec<crate::expression::Candidate>, sqlx::Error> {
    use crate::expression::{Candidate, Intent, MAX_CANDIDATES, MAX_UTTERANCE_CHARS, Utterance};
    if seed_node_ids.len() > MAX_CANDIDATES {
        return Err(sqlx::Error::Protocol("too many utterance seeds".into()));
    }
    let (mut tx, owner, has_persona) = live_graph_snapshot(pool).await?;
    let visibility = GraphScope::from_env();
    let visible = visibility.visibility("v", 7, has_persona);
    let filter = if owner.is_some() { "v.persona = $5" } else { "$5::text IS NULL" };
    if seed_node_ids.is_empty() || !sqlx::query_scalar::<_, bool>("SELECT to_regclass('rgw_world_node_meta') IS NOT NULL").fetch_one(&mut *tx).await? {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(&format!(
        "SELECT m.node_id, left(m.utterance_text, $3) AS text, m.approved, left(m.listener_scope, $6) AS listener_scope \
         FROM rgw_world_node_meta m JOIN memory_vectors v ON v.id = m.node_id \
         WHERE m.persona_key = $1 AND m.node_id = ANY($2) AND m.utterance_text IS NOT NULL \
         AND {filter} AND {visible} ORDER BY m.node_id LIMIT $4",
    ))
    .bind(persona_key)
    .bind(seed_node_ids)
    .bind(MAX_UTTERANCE_CHARS as i32 + 1)
    .bind(MAX_CANDIDATES as i64 + 1)
    .bind(owner.as_deref())
    .bind(crate::learning::MAX_CONTEXT_CHARS as i32 + 1)
    .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
    .fetch_all(&mut *tx)
    .await?;
    rows.iter()
        .map(|row| {
            let node: i32 = row.try_get("node_id")?;
            Ok(Candidate::new(Utterance {
                id: node as i64,
                source_nodes: vec![node],
                text: row.try_get("text")?,
                intent: Intent::Recall,
                approved: row.try_get("approved")?,
                listener_scope: row.try_get("listener_scope")?,
            }))
        })
        .collect()
}

/// Stable identity of the graph a model is fitted on: database, schema and
/// scope. A projection checkpoint is only ever reused for the same identity.
pub async fn predictor_graph_key(pool: &PgPool, scope: &crate::predictor::GraphScope) -> Result<String, sqlx::Error> {
    let place: String = sqlx::query_scalar("SELECT current_database()::text || '/' || COALESCE(current_schema()::text, '')")
        .fetch_one(pool)
        .await?;
    Ok(format!("{place}/{}", scope.label()))
}

/// Enforce the graph ownership contract before anything is loaded.
///
/// With a persona in `scope`, the graph tables may be shared: only that
/// persona's rows are read. Without one the graph must be deployment-local,
/// so a `memory_vectors` that holds more than one persona is refused instead
/// of being trained across. A host table without a `persona` column cannot be
/// shared in this way and is deployment-local by construction.
///
/// The answer holds for the snapshot `conn` reads from. Ask inside the
/// transaction the graph is then loaded in ([`predictor_graph_snapshot`]):
/// asked on its own, another persona can arrive before the load.
pub async fn predictor_graph_owned(
    conn: &mut sqlx::PgConnection,
    scope: &crate::predictor::GraphScope,
) -> Result<(), sqlx::Error> {
    check_graph_owner(conn, scope, false).await.map(|_| ())
}

async fn check_graph_owner(
    conn: &mut sqlx::PgConnection,
    scope: &crate::predictor::GraphScope,
    all_nodes: bool,
) -> Result<bool, sqlx::Error> {
    let has_persona: bool = sqlx::query_scalar(
        "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_attribute \
         WHERE attrelid = 'memory_vectors'::regclass AND attname = 'persona' AND NOT attisdropped)",
    )
    .fetch_one(&mut *conn)
    .await?;
    match (&scope.persona, has_persona) {
        (Some(_), false) => Err(sqlx::Error::Protocol(
            "RGW_JEPA_GRAPH_PERSONA is set but memory_vectors has no persona column".into(),
        )),
        (Some(_), true) | (None, false) => Ok(has_persona),
        (None, true) => {
            let personas: i64 =
                sqlx::query_scalar(if all_nodes {
                    "SELECT count(*) FROM (SELECT DISTINCT persona FROM memory_vectors LIMIT 2) owners"
                } else {
                    "SELECT count(*) FROM (SELECT DISTINCT persona FROM memory_vectors WHERE embedding IS NOT NULL LIMIT 2) owners"
                })
                    .fetch_one(&mut *conn)
                    .await?;
            if personas > 1 {
                return Err(sqlx::Error::Protocol(
                    "memory_vectors holds several personas; set RGW_JEPA_GRAPH_PERSONA to train on one".into(),
                ));
            }
            Ok(has_persona)
        }
    }
}

/// Nodes (with embeddings) and edges for fitting the predictor, restricted to
/// `scope`: with a persona, only its memories and the edges whose two
/// endpoints are both its own. Loaded in pages, never per candidate.
///
/// The ownership check and every page read one database snapshot: a persona
/// that arrives while the graph is being loaded is not in it.
pub async fn predictor_graph(
    pool: &PgPool,
    scope: &crate::predictor::GraphScope,
    max_nodes: i64,
    max_edges: i64,
) -> Result<(Vec<crate::predictor::NodeInput>, Vec<crate::predictor::EdgeInput>), sqlx::Error> {
    let mut snapshot = predictor_graph_snapshot(pool).await?;
    let graph = predictor_graph_within(&mut snapshot, scope, max_nodes, max_edges).await;
    // Read-only: there is nothing to commit.
    let _ = snapshot.rollback().await;
    graph
}

/// A read-only transaction whose statements all see the database as of its
/// first query (`REPEATABLE READ`). It holds one connection until dropped.
pub async fn predictor_graph_snapshot(pool: &PgPool) -> Result<sqlx::Transaction<'static, sqlx::Postgres>, sqlx::Error> {
    let mut snapshot = pool.begin().await?;
    sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY").execute(&mut *snapshot).await?;
    Ok(snapshot)
}

/// [`predictor_graph`] on one connection: pass a [`predictor_graph_snapshot`].
pub async fn predictor_graph_within(
    conn: &mut sqlx::PgConnection,
    scope: &crate::predictor::GraphScope,
    max_nodes: i64,
    max_edges: i64,
) -> Result<(Vec<crate::predictor::NodeInput>, Vec<crate::predictor::EdgeInput>), sqlx::Error> {
    let config = crate::predictor::DynamicsConfig::from_env();
    let (nodes, edges, _) = predictor_graph_configured(conn, scope, max_nodes, max_edges, &config).await?;
    Ok((nodes, edges))
}

async fn predictor_graph_configured(
    conn: &mut sqlx::PgConnection,
    scope: &crate::predictor::GraphScope,
    max_nodes: i64,
    max_edges: i64,
    config: &crate::predictor::DynamicsConfig,
) -> Result<(Vec<crate::predictor::NodeInput>, Vec<crate::predictor::EdgeInput>, usize), sqlx::Error> {
    let has_persona = check_graph_owner(conn, scope, false).await?;
    let visibility = GraphScope::from_env();
    let node_visible = visibility.visibility("v", 4, has_persona);
    let edge_visible = visibility.visibility("v", 6, has_persona);
    let tenant = if scope.persona.is_some() { "v.persona = $3" } else { "$3::text IS NULL" };
    let node_filter = format!("AND {tenant} AND {node_visible}");
    let count_edge_filter = format!(
        "AND EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = e.source_id AND v.embedding IS NOT NULL AND {tenant} AND {node_visible})
         AND EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = e.target_id AND v.embedding IS NOT NULL AND {tenant} AND {node_visible})"
    );
    let edge_filter = format!(
        "AND EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = e.source_id AND v.embedding IS NOT NULL AND {tenant} AND {edge_visible})
         AND EXISTS (SELECT 1 FROM memory_vectors v WHERE v.id = e.target_id AND v.embedding IS NOT NULL AND {tenant} AND {edge_visible})"
    );
    // Only fixed SQL fragments are selected by the catalog. Older graphs
    // may omit timestamps or store Unix seconds in a numeric column.
    let mut node_ts = "NULL::float8";
    let mut edge_ts = "NULL::float8";
    let mut weight = "NULL::real";
    let columns = sqlx::query(
        "SELECT attrelid = 'memory_vectors'::regclass AS node, attname::text AS name,
                atttypid IN ('timestamp'::regtype, 'timestamptz'::regtype, 'date'::regtype) AS temporal,
                atttypid IN ('int4'::regtype,'int8'::regtype,'float4'::regtype,'float8'::regtype,'numeric'::regtype) AS numeric_type
         FROM pg_attribute WHERE attrelid IN ('memory_vectors'::regclass, 'memory_edges'::regclass)
         AND NOT attisdropped AND attname IN ('created_at', 'weight')"
    ).fetch_all(&mut *conn).await?;
    for column in columns {
        let node: bool = column.try_get("node")?;
        let numeric: bool = column.try_get("numeric_type")?;
        match column.try_get::<String, _>("name")?.as_str() {
            "created_at" => {
                if node {
                    node_ts = if column.try_get::<bool, _>("temporal")? {
                        "EXTRACT(EPOCH FROM v.created_at)::float8"
                    } else if numeric { "v.created_at::float8" } else { continue };
                } else {
                    edge_ts = if column.try_get::<bool, _>("temporal")? {
                        "EXTRACT(EPOCH FROM e.created_at)::float8"
                    } else if numeric { "e.created_at::float8" } else { continue };
                }
            }
            "weight" if !node && numeric => weight = "e.weight::real",
            _ => {}
        }
    }
    let node_sql = format!(
        "SELECT v.id, COALESCE(v.domain, '') AS domain, v.embedding::real[] AS embedding, {node_ts} AS created_at \
         FROM memory_vectors v WHERE v.embedding IS NOT NULL AND v.id > $1 {node_filter} ORDER BY v.id LIMIT $2"
    );
    let prefix = config.excluded_edge_types.iter().any(|e| e == "knn_*");
    let excluded = "(e.edge_type = ANY($1::text[]) OR ($2 AND left(e.edge_type, 4) = 'knn_'))";
    let edge_sql = format!(
        "SELECT e.id, e.source_id, e.target_id, e.edge_type, {edge_ts} AS created_at, {weight} AS weight \
         FROM memory_edges e WHERE e.id > $4 {edge_filter} AND NOT {excluded} ORDER BY e.id LIMIT $5"
    );
    let count_sql = format!(
        "SELECT count(*) FROM memory_edges e WHERE TRUE {count_edge_filter} AND {excluded}"
    );
    let excluded_count: i64 = sqlx::query_scalar(&count_sql)
        .bind(&config.excluded_edge_types).bind(prefix).bind(&scope.persona)
        .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
        .fetch_one(&mut *conn).await?;

    let mut nodes: Vec<crate::predictor::NodeInput> = Vec::new();
    let mut after = i32::MIN;
    while (nodes.len() as i64) < max_nodes {
        let page = PREDICTOR_NODE_PAGE.min(max_nodes - nodes.len() as i64);
        let rows = sqlx::query(&node_sql).bind(after).bind(page).bind(&scope.persona)
            .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
            .fetch_all(&mut *conn).await?;
        let fetched = rows.len() as i64;
        for r in &rows {
            let id: i32 = r.try_get("id")?;
            after = id;
            nodes.push(crate::predictor::NodeInput { created_at: r.try_get("created_at")?, id, domain: r.try_get("domain")?, embedding: r.try_get("embedding")? });
        }
        if fetched < page {
            break;
        }
        tokio::task::yield_now().await;
    }

    let mut edges: Vec<crate::predictor::EdgeInput> = Vec::new();
    let mut after = i32::MIN;
    while (edges.len() as i64) < max_edges {
        let page = PREDICTOR_EDGE_PAGE.min(max_edges - edges.len() as i64);
        let rows = sqlx::query(&edge_sql).bind(&config.excluded_edge_types).bind(prefix)
            .bind(&scope.persona).bind(after).bind(page)
            .bind(&visibility.excluded).bind(&visibility.personas).bind(&visibility.excluded_personas)
            .fetch_all(&mut *conn).await?;
        let fetched = rows.len() as i64;
        for r in &rows {
            after = r.try_get("id")?;
            edges.push(crate::predictor::EdgeInput {
                created_at: r.try_get("created_at")?,
                weight: r.try_get("weight")?,
                source: r.try_get("source_id")?,
                target: r.try_get("target_id")?,
                edge_type: r.try_get("edge_type")?,
            });
        }
        if fetched < page {
            break;
        }
        tokio::task::yield_now().await;
    }
    Ok((nodes, edges, excluded_count as usize))
}

/// Insert a decision snapshot, or move its row forward.
///
/// The snapshot itself (state, prediction, model revision) is written once.
/// The mutable fields change only when the incoming row is strictly newer in
/// its lifecycle, never older in its outcome, and of the same encoder: a
/// delayed or replayed write of an earlier state (a `sent` arriving after
/// `ready`, from this process or another) changes nothing. Returns whether
/// the row was inserted or advanced.
pub async fn save_world_transition(pool: &PgPool, t: &crate::predictor::Transition) -> Result<bool, sqlx::Error> {
    if !t.well_formed() {
        return Err(sqlx::Error::Protocol("malformed world transition".into()));
    }
    let written = sqlx::query(
        "INSERT INTO rgw_world_transitions (persona_key, correlation_id, decision_at, sent_at, observed_at, \
            action, domain, model_revision, encoder_version, predictor, state_history, history_len, affect, \
            goal_vector, predicted_next, observed_next, prediction_error, baseline_error, surprise, \
            walk_surprise, walk_control, success, status, outcome_revision, shadow, lifecycle_revision, \
            graph_key, outcome_fingerprint) \
         VALUES ($1, $2::uuid, to_timestamp($3::float8), to_timestamp($4::float8), to_timestamp($5::float8), \
            $6, $7, $8, $9, $10, $11::real[], $12, $13::real[], $14::real[], $15::real[], $16::real[], \
            $17, $18, $19, $20, $21, $22, $23, $24, $25::jsonb, $26, $27, $28) \
         ON CONFLICT (persona_key, correlation_id) DO UPDATE SET \
            sent_at = EXCLUDED.sent_at, observed_at = EXCLUDED.observed_at, \
            observed_next = EXCLUDED.observed_next, prediction_error = EXCLUDED.prediction_error, \
            baseline_error = EXCLUDED.baseline_error, surprise = EXCLUDED.surprise, \
            success = EXCLUDED.success, status = EXCLUDED.status, \
            outcome_revision = EXCLUDED.outcome_revision, \
            outcome_fingerprint = EXCLUDED.outcome_fingerprint, \
            lifecycle_revision = EXCLUDED.lifecycle_revision \
         WHERE rgw_world_transitions.lifecycle_revision < EXCLUDED.lifecycle_revision \
            AND rgw_world_transitions.outcome_revision <= EXCLUDED.outcome_revision \
            AND rgw_world_transitions.model_revision = EXCLUDED.model_revision \
            AND rgw_world_transitions.encoder_version = EXCLUDED.encoder_version \
            AND rgw_world_transitions.graph_key = EXCLUDED.graph_key",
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
    .bind(t.lifecycle_revision)
    .bind(&t.graph_key)
    .bind(&t.outcome_fingerprint)
    .execute(pool)
    .await?;
    Ok(written.rows_affected() > 0)
}

/// The predictor's two windows of one namespace, graph and encoder revision,
/// oldest first. Rows of another graph are never returned, even when its
/// encoder happens to be identical (same content, same revision): the latest `limit` executed snapshots (the evidence window, however
/// many unexecuted ones were recorded around them) followed by the latest
/// unexecuted ones (at most `PENDING_CAP`). The order is the ledger's own:
/// decision time, then id.
pub async fn recent_world_transitions(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
    model_revision: i64,
    limit: i64,
) -> Result<Vec<crate::predictor::Transition>, sqlx::Error> {
    let mut out = Vec::new();
    for (executed, window) in [(true, limit), (false, limit.min(crate::predictor::PENDING_CAP as i64))] {
        let rows = sqlx::query(
            "SELECT persona_key, correlation_id::text AS correlation_id, \
                extract(epoch FROM decision_at)::float8 AS decision_at, \
                extract(epoch FROM sent_at)::float8 AS sent_at, \
                extract(epoch FROM observed_at)::float8 AS observed_at, \
                action, domain, model_revision, encoder_version, predictor, state_history, history_len, affect, \
                goal_vector, predicted_next, observed_next, prediction_error, baseline_error, surprise, \
                walk_surprise, walk_control, success, status, outcome_revision, lifecycle_revision, \
                shadow::text AS shadow, graph_key, outcome_fingerprint \
             FROM rgw_world_transitions \
             WHERE persona_key = $1 AND model_revision = $2 AND encoder_version = $3 \
                AND (status IN ('sent', 'observed', 'ready')) = $4 AND graph_key = $6 \
             ORDER BY decision_at DESC, correlation_id DESC LIMIT $5",
        )
        .bind(persona_key)
        .bind(model_revision)
        .bind(crate::predictor::ENCODER_VERSION)
        .bind(executed)
        .bind(window)
        .bind(graph_key)
        .fetch_all(pool)
        .await?;
        decode_world_transitions(&rows, &mut out)?;
        tokio::task::yield_now().await;
    }
    Ok(out)
}

/// Rows arrive newest first; they are appended oldest first.
fn decode_world_transitions(
    rows: &[sqlx::postgres::PgRow],
    out: &mut Vec<crate::predictor::Transition>,
) -> Result<(), sqlx::Error> {
    out.reserve(rows.len());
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
            lifecycle_revision: r.try_get("lifecycle_revision")?,
            shadow: shadow.and_then(|s| serde_json::from_str(&s).ok()),
            graph_key: r.try_get("graph_key")?,
            outcome_fingerprint: r.try_get("outcome_fingerprint")?,
        });
    }
    Ok(())
}

/// Store a fitted projection as the checkpoint of one graph, addressed by
/// `(persona_key, graph_key, revision)`. A row already stored under that
/// address is accepted only if it is the same projection, value for value: a
/// conflict is never taken for success on trust.
///
/// A revision is the encoder's content, so two graphs with the same embedding
/// distribution arrive at the same one. Each of them still stores its own
/// row, and [`load_projection`] hands each graph its own: success here always
/// means that this graph can load this checkpoint after a restart, also once
/// the two graphs have drifted apart.
pub async fn save_projection(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
    p: &crate::predictor::Projection,
) -> Result<(), sqlx::Error> {
    let inserted = sqlx::query(
        "INSERT INTO rgw_world_models (persona_key, revision, encoder_version, embedding_dim, latent_rank, \
            fitted_nodes, mean, basis, graph_key) \
         VALUES ($1, $2, $3, $4, $5, $6, $7::real[], $8::real[], $9) \
         ON CONFLICT (persona_key, graph_key, revision) DO NOTHING",
    )
    .bind(persona_key)
    .bind(p.revision())
    .bind(crate::predictor::ENCODER_VERSION)
    .bind(p.dim() as i32)
    .bind(p.rank() as i32)
    .bind(p.fitted_nodes() as i32)
    .bind(p.mean().to_vec())
    .bind(p.basis().to_vec())
    .bind(graph_key)
    .execute(pool)
    .await?;
    if inserted.rows_affected() > 0 {
        return Ok(());
    }
    let same: Option<bool> = sqlx::query_scalar(
        "SELECT encoder_version = $3 AND mean = $4::real[] AND basis = $5::real[] \
         FROM rgw_world_models WHERE persona_key = $1 AND revision = $2 AND graph_key = $6",
    )
    .bind(persona_key)
    .bind(p.revision())
    .bind(crate::predictor::ENCODER_VERSION)
    .bind(p.mean().to_vec())
    .bind(p.basis().to_vec())
    .bind(graph_key)
    .fetch_optional(pool)
    .await?;
    if same == Some(true) {
        Ok(())
    } else {
        Err(sqlx::Error::Protocol(
            "a different projection is already stored for this graph under this revision".into(),
        ))
    }
}

/// The newest stored projection of this namespace, graph and encoder version.
/// `None` when there is none, or when the stored one is malformed.
pub async fn load_projection(
    pool: &PgPool,
    persona_key: &str,
    graph_key: &str,
) -> Result<Option<crate::predictor::Projection>, sqlx::Error> {
    let row = sqlx::query(
        "SELECT revision, embedding_dim, latent_rank, fitted_nodes, mean, basis FROM rgw_world_models \
         WHERE persona_key = $1 AND encoder_version = $2 AND graph_key = $3 \
         ORDER BY created_at DESC, revision DESC LIMIT 1",
    )
    .bind(persona_key)
    .bind(crate::predictor::ENCODER_VERSION)
    .bind(graph_key)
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

/// Budget of one sidecar write, and how a write that failed is retried.
const TRANSITION_WRITE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(750);
const TRANSITION_QUEUE: usize = 256;
const TRANSITION_RETRIES: u8 = 5;
const TRANSITION_RETRY_EVERY: std::time::Duration = std::time::Duration::from_millis(500);
/// Snapshots that may wait for a retry at once.
const TRANSITION_RETRY_CAP: usize = 4096;

enum WriterJob {
    Save(Box<crate::predictor::Transition>),
    /// Answered `true` once everything accepted before this marker is
    /// written and no snapshot is waiting for a retry any more.
    Flush(tokio::sync::oneshot::Sender<bool>),
}

/// One write of a snapshot: true when the table took it (or already held
/// something newer). The database in production; anything in a test.
type TransitionSink = std::sync::Arc<
    dyn Fn(crate::predictor::Transition) -> std::pin::Pin<Box<dyn std::future::Future<Output = bool> + Send>>
        + Send
        + Sync,
>;

/// Snapshots whose latest state still has to reach the table: the number of
/// attempts already made, and the snapshot as it was when its write failed.
/// The retry does not depend on the ledger still holding it.
type RetrySet =
    std::sync::Arc<std::sync::Mutex<std::collections::HashMap<uuid::Uuid, (u8, Box<crate::predictor::Transition>)>>>;

/// Writes snapshots from one background task, so a caller never waits on the
/// database. Order of arrival does not decide anything: the upsert only moves
/// a row forward (see [`save_world_transition`]).
///
/// A write that fails, times out or finds the queue full is not lost: its
/// snapshot is kept and written again, a bounded number of times, from the
/// engine's current copy, or as it was kept when the ledger has evicted it
/// meanwhile. The task ends when the store is dropped, after writing what was
/// queued; [`crate::predictor::Engine::drain`] waits for it.
pub struct PgTransitionStore {
    tx: tokio::sync::mpsc::Sender<WriterJob>,
    engine: std::sync::Weak<crate::predictor::Engine>,
    retry: RetrySet,
}

/// Keep `t` for another attempt. False when it is given up on instead.
fn note_retry(retry: &RetrySet, t: &crate::predictor::Transition, attempts: u8) -> bool {
    let id = t.correlation_id;
    let mut pending = retry.lock().unwrap_or_else(|e| e.into_inner());
    if attempts > TRANSITION_RETRIES || (pending.len() >= TRANSITION_RETRY_CAP && !pending.contains_key(&id)) {
        pending.remove(&id);
        return false;
    }
    match pending.entry(id) {
        std::collections::hash_map::Entry::Occupied(mut waiting) => {
            let (made, kept) = waiting.get_mut();
            *made = (*made).max(attempts);
            // Never put an older state over a newer one that is waiting.
            if (t.lifecycle_revision, t.outcome_revision) >= (kept.lifecycle_revision, kept.outcome_revision) {
                **kept = t.clone();
            }
        }
        std::collections::hash_map::Entry::Vacant(free) => {
            free.insert((attempts, Box::new(t.clone())));
        }
    }
    true
}

/// One attempt. On failure the snapshot is queued for a retry, or given up.
async fn write_transition(
    sink: &TransitionSink,
    engine: &std::sync::Weak<crate::predictor::Engine>,
    retry: &RetrySet,
    t: &crate::predictor::Transition,
    attempts: u8,
) {
    let saved = tokio::time::timeout(TRANSITION_WRITE_TIMEOUT, sink(t.clone())).await;
    if matches!(saved, Ok(true)) {
        return;
    }
    let engine = engine.upgrade();
    if attempts == 0 {
        tracing::warn!(correlation_id = %t.correlation_id, "[jepa] transition persistence failed; will retry");
        if let Some(e) = &engine {
            e.note_storage_failure();
        }
    }
    if !note_retry(retry, t, attempts + 1) {
        tracing::warn!(correlation_id = %t.correlation_id, "[jepa] transition persistence abandoned");
        if let Some(e) = &engine {
            e.note_storage_abandoned();
        }
    }
}

/// Write every snapshot waiting for a retry: its current state where the
/// ledger still holds it, and otherwise the state that was kept with it. A
/// snapshot evicted from the ledger (or whose engine is gone) is still owed to
/// the table, so it leaves the retry set written or counted as given up on,
/// never silently.
async fn retry_transitions(sink: &TransitionSink, engine: &std::sync::Weak<crate::predictor::Engine>, retry: &RetrySet) {
    let due: Vec<_> = retry.lock().unwrap_or_else(|e| e.into_inner()).drain().collect();
    for (id, (attempts, kept)) in due {
        let current = engine.upgrade().and_then(|live| live.transition(id)).unwrap_or(*kept);
        write_transition(sink, engine, retry, &current, attempts).await;
    }
}

impl PgTransitionStore {
    /// Must be called inside a Tokio runtime: it starts the writer task.
    pub fn new(pool: PgPool, engine: &std::sync::Arc<crate::predictor::Engine>) -> Self {
        let sink: TransitionSink = std::sync::Arc::new(move |t: crate::predictor::Transition| {
            let pool = pool.clone();
            Box::pin(async move { save_world_transition(&pool, &t).await.is_ok() })
        });
        Self::with_sink(sink, engine)
    }

    /// The writer over any sink. Each write is bounded by
    /// `TRANSITION_WRITE_TIMEOUT`, whatever the sink does.
    fn with_sink(sink: TransitionSink, engine: &std::sync::Arc<crate::predictor::Engine>) -> Self {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<WriterJob>(TRANSITION_QUEUE);
        let weak = std::sync::Arc::downgrade(engine);
        let retry: RetrySet = Default::default();
        let (writer_engine, writer_retry) = (weak.clone(), retry.clone());
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(TRANSITION_RETRY_EVERY);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            // Flush markers whose writes are not all down yet.
            let mut flushing: Vec<tokio::sync::oneshot::Sender<bool>> = Vec::new();
            loop {
                tokio::select! {
                    job = rx.recv() => match job {
                        Some(WriterJob::Save(t)) => write_transition(&sink, &writer_engine, &writer_retry, &t, 0).await,
                        Some(WriterJob::Flush(done)) => {
                            retry_transitions(&sink, &writer_engine, &writer_retry).await;
                            flushing.push(done);
                        }
                        // The store was dropped and its queue is empty.
                        None => break,
                    },
                    _ = tick.tick() => retry_transitions(&sink, &writer_engine, &writer_retry).await,
                }
                // A marker is only answered once nothing waits for a retry: a
                // pass that put failed writes back has not written them.
                flushing.retain(|waiting| !waiting.is_closed());
                if !flushing.is_empty() && writer_retry.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                    for done in flushing.drain(..) {
                        let _ = done.send(true);
                    }
                }
            }
        });
        Self { tx, engine: weak, retry }
    }

    /// Snapshots currently waiting for another write attempt.
    pub fn retry_backlog(&self) -> usize {
        self.retry.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl crate::predictor::TransitionStore for PgTransitionStore {
    fn save(&self, transition: &crate::predictor::Transition) {
        if self.tx.try_send(WriterJob::Save(Box::new(transition.clone()))).is_ok() {
            return;
        }
        // Queue full: count it, and keep the snapshot for the writer to pick
        // up again instead of dropping the change.
        let noted = note_retry(&self.retry, transition, 1);
        if let Some(e) = self.engine.upgrade() {
            e.note_storage_failure();
            if !noted {
                e.note_storage_abandoned();
            }
        }
    }

    fn flush(&self) -> crate::predictor::Flush {
        use crate::predictor::Flush;
        use tokio::sync::mpsc::error::TrySendError;
        let (done, wait) = tokio::sync::oneshot::channel();
        // A full queue did not take the marker, and says so: the caller asks
        // again within its budget instead of taking silence for success.
        match self.tx.try_send(WriterJob::Flush(done)) {
            Ok(()) => Flush::Pending(wait),
            Err(TrySendError::Full(_)) => Flush::Busy,
            Err(TrySendError::Closed(_)) => Flush::Closed,
        }
    }
}

/// Bring the sidecar in line with the authoritative outcome record.
///
/// `rgw_episodes` is written first and is the truth. A crash, a full queue or
/// a timed-out write between that commit and the sidecar's own can leave a
/// snapshot `sent` although its outcome is stored, or resolved against an
/// older callback than the one on record. For every executed snapshot in the
/// ledger this looks the outcome up and resolves again where the sidecar is
/// behind: never resolved, or resolved against an outcome whose content
/// (success flag, outcome text, lesson) is not the one on record. Content is
/// compared by fingerprint, stored with the row, so a correction is found
/// whenever it was made and whatever it changed. No clock is consulted.
///
/// This runs while live callbacks arrive. Each snapshot's ticket is taken
/// before the record is read, and a replay is applied only if no callback
/// reached that snapshot since: a live correction is never overwritten by an
/// older read. Returns how many snapshots were resolved.
pub async fn reconcile_predictor(
    pool: &PgPool,
    engine: &std::sync::Arc<crate::predictor::Engine>,
) -> Result<usize, sqlx::Error> {
    // Until this pass is over, a drain does not take the store's word.
    let _at_work = engine.begin_reconciliation();
    let tickets = engine.reconcile_tickets();
    let mut resolved = 0;
    for chunk in tickets.chunks(512) {
        for (ticket, outcome) in predictor_outcomes_behind(pool, chunk).await? {
            if matches!(
                engine.resolve_reconciled(&ticket, outcome).await,
                crate::predictor::Resolution::Resolved { .. }
            ) {
                resolved += 1;
            }
        }
        tokio::task::yield_now().await;
    }
    Ok(resolved)
}

/// The read half of [`reconcile_predictor`]: the authoritative outcome of
/// every ticket whose snapshot does not reflect it. `tickets` must have been
/// taken before this is called.
pub async fn predictor_outcomes_behind(
    pool: &PgPool,
    tickets: &[crate::predictor::ReconcileTicket],
) -> Result<Vec<(crate::predictor::ReconcileTicket, crate::predictor::VerifiedOutcome)>, sqlx::Error> {
    let ids: Vec<String> = tickets.iter().map(|t| motor_outcome_ref(t.correlation_id)).collect();
    let rows = sqlx::query(
        "SELECT source_ref, detail FROM rgw_episodes \
         WHERE source_type = 'motor_outcome' AND detail IS NOT NULL AND source_ref = ANY($1)",
    )
    .bind(&ids)
    .fetch_all(pool)
    .await?;
    let mut authoritative: std::collections::HashMap<String, serde_json::Value> =
        std::collections::HashMap::with_capacity(rows.len());
    for r in &rows {
        let detail: String = r.try_get("detail")?;
        // A row that does not parse is not evidence; skip it.
        if let Ok(record) = serde_json::from_str::<serde_json::Value>(&detail) {
            authoritative.insert(r.try_get("source_ref")?, record);
        }
    }
    let mut behind = Vec::new();
    for ticket in tickets {
        let Some(record) = authoritative.get(&motor_outcome_ref(ticket.correlation_id)) else { continue };
        // Only a matched callback (one with an origin) was ever acknowledged.
        if record.get("origin").is_none_or(|o| o.is_null()) {
            continue;
        }
        let Some(outcome) = record.get("outcome").and_then(|o| o.as_str()) else { continue };
        let outcome = crate::predictor::VerifiedOutcome::new(
            outcome,
            record.get("lesson").and_then(|l| l.as_str()),
            record.get("success").and_then(|s| s.as_bool()),
        );
        if ticket.status == crate::predictor::TransitionStatus::Sent
            || ticket.outcome_fingerprint.as_deref() != Some(outcome.fingerprint.as_str())
        {
            behind.push((ticket.clone(), outcome));
        }
    }
    Ok(behind)
}

/// Fit the predictor and bring it into service, in the background.
///
/// `pool` should be the predictor's own ([`predictor_pool`]): every query here
/// and every later sidecar write goes through it, so none of this competes
/// with the motor gate for a connection. Each step has a time limit.
///
/// Order matters. The sidecar is created, the graph (restricted to `scope`)
/// is loaded and the model is fitted on a blocking thread; then the stored
/// ledger is read and, on a blocking thread again, restored, the store is
/// attached and only then the model is published ([`Engine::boot`]). Until
/// that moment the engine captures nothing, so no decision is recorded
/// without being persisted and no restored row lands behind a newer one.
/// Last, unresolved snapshots are reconciled against `rgw_episodes`.
///
/// Each step degrades on failure (no durable storage, or no model) and none
/// of them can stop the server.
///
/// [`Engine::boot`]: crate::predictor::Engine::boot
pub fn start_predictor(
    pool: PgPool,
    engine: std::sync::Arc<crate::predictor::Engine>,
    scope: crate::predictor::GraphScope,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let durable = bounded(PREDICTOR_STEP_TIMEOUT, ensure_predictor_schema(&pool)).await.is_ok();
        if !durable {
            tracing::warn!("[jepa] sidecar tables unavailable; transitions stay in memory");
        }
        let Ok(graph_key) = bounded(PREDICTOR_STEP_TIMEOUT, predictor_graph_key(&pool, &scope)).await else {
            tracing::warn!("[jepa] graph identity unavailable; predictor stays unfitted");
            return;
        };
        engine.set_graph_key(&graph_key);
        let config = crate::predictor::DynamicsConfig::from_env();
        let loaded = bounded(PREDICTOR_GRAPH_TIMEOUT, async {
            let mut snapshot = predictor_graph_snapshot(&pool).await?;
            let graph = predictor_graph_configured(&mut snapshot, &scope, PREDICTOR_MAX_NODES, PREDICTOR_MAX_EDGES, &config).await;
            let _ = snapshot.rollback().await;
            graph
        }).await;
        let (nodes, edges, excluded) = match loaded {
            Ok(graph) => graph,
            // Our own refusals say why; database errors are not echoed.
            Err(sqlx::Error::Protocol(reason)) => {
                tracing::warn!(reason = %reason, "[jepa] graph refused; predictor stays unfitted");
                return;
            }
            Err(_) => {
                tracing::warn!("[jepa] graph unavailable; predictor stays unfitted");
                return;
            }
        };
        // Reuse this graph's stored projection unless the graph has since doubled.
        let stored = if durable {
            bounded(PREDICTOR_STEP_TIMEOUT, load_projection(&pool, engine.persona_key(), &graph_key)).await.ok().flatten()
        } else {
            None
        };
        let stored = stored.filter(|p| nodes.len() < p.fitted_nodes().max(1) * 2);
        let stored_revision = stored.as_ref().map(|p| p.revision());
        let fitted = tokio::task::spawn_blocking(move || {
            let mut model = crate::predictor::Model::fit_with_config(&nodes, &edges, stored, &config);
            model.add_excluded_edges(excluded);
            model
        }).await;
        let Ok(model) = fitted else {
            tracing::warn!("[jepa] model fitting failed; predictor stays unfitted");
            return;
        };
        // Stored rows are only readable through the encoder they were written
        // with. If its checkpoint cannot be stored, durability is degraded and
        // says so, instead of looking healthy until the next restart.
        if durable
            && let Some(p) = model.projection()
            && stored_revision != Some(p.revision())
        {
            let mut saved = false;
            for attempt in 0..3u64 {
                if bounded(PREDICTOR_STEP_TIMEOUT, save_projection(&pool, engine.persona_key(), &graph_key, p)).await.is_ok() {
                    saved = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(200 * (attempt + 1))).await;
            }
            if !saved {
                engine.mark_degraded();
                tracing::warn!("[jepa] projection checkpoint not saved; durability degraded");
            }
        }
        let skill = model.skill().clone();
        let revision = model.revision();
        let mut rows = Vec::new();
        let mut store: Option<std::sync::Arc<dyn crate::predictor::TransitionStore>> = None;
        if durable {
            let window = crate::predictor::LEDGER_CAP as i64;
            let stored_rows = recent_world_transitions(&pool, engine.persona_key(), &graph_key, revision, window);
            match bounded(PREDICTOR_STEP_TIMEOUT, stored_rows).await {
                Ok(stored_rows) => rows = stored_rows,
                Err(_) => {
                    engine.mark_degraded();
                    tracing::warn!("[jepa] stored transitions unavailable; starting with an empty ledger");
                }
            }
            store = Some(std::sync::Arc::new(PgTransitionStore::new(pool.clone(), &engine)));
        }
        // Reconciliation follows the boot at once. It is announced before the
        // store is attached, so a shutdown that finds the store also finds
        // this pass, and waits for it before it flushes.
        let reconciling = durable.then(|| engine.begin_reconciliation());
        // Restore, attach, publish: in that order, off the reactor.
        let booting = engine.clone();
        let restored = tokio::task::spawn_blocking(move || booting.boot(model, rows, store)).await.unwrap_or(0);
        let reconciled = if durable {
            match bounded(PREDICTOR_GRAPH_TIMEOUT, reconcile_predictor(&pool, &engine)).await {
                Ok(n) => n,
                Err(_) => {
                    tracing::warn!("[jepa] reconciliation against stored outcomes did not complete");
                    0
                }
            }
        } else {
            0
        };
        drop(reconciling);
        tracing::info!(
            nodes = skill.nodes, edges = skill.edges, queries = skill.queries,
            baseline_mrr = skill.baseline_mrr, predictor_mrr = skill.predictor_mrr,
            skilled = skill.skilled, reason = skill.reason, restored, reconciled,
            "[jepa] structural predictor fitted (observe only)"
        );
    })
}

#[cfg(test)]
mod predictor_writer_tests {
    //! The sidecar writer itself (queue, retries, flush markers) over a sink
    //! that stands in for the database. No database needed.

    use super::*;
    use crate::predictor::{Delivery, Engine, Flush, JepaMode, Model, TransitionStore};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn engine() -> Arc<Engine> {
        let (nodes, edges) = crate::predictor::synthetic_graph(7, 20, 64);
        let engine = Arc::new(Engine::new(JepaMode::Observe, "writer"));
        engine.publish(Model::fit(&nodes, &edges, None));
        engine
    }

    /// A delivered decision: one snapshot handed to the store.
    fn decide(engine: &Engine) -> uuid::Uuid {
        let id = uuid::Uuid::new_v4();
        let pending = engine.capture(id, "search", "alpha", &[1], None, None).expect("captured");
        engine.finish(pending, Delivery::Sent);
        id
    }

    #[tokio::test]
    async fn saturated_writer_is_never_reported_as_drained() {
        let engine = engine();
        // A database that accepts a statement and never answers.
        let entered = Arc::new(AtomicUsize::new(0));
        let calls = entered.clone();
        let sink: TransitionSink = Arc::new(move |_t| {
            calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(std::future::pending::<bool>())
        });
        let store = Arc::new(PgTransitionStore::with_sink(sink, &engine));
        engine.attach_store(store.clone());

        // More snapshots than the queue holds, before the writer runs at all.
        const OVERFLOW: usize = 8;
        for _ in 0..TRANSITION_QUEUE + OVERFLOW {
            decide(&engine);
        }
        assert_eq!(store.retry_backlog(), OVERFLOW, "what did not fit waits for a retry");
        assert_eq!(engine.counters().storage_failures, OVERFLOW as u64);
        // The queue has no room for a flush marker, and says so.
        assert!(matches!(store.flush(), Flush::Busy));

        // Shutdown: the writer is stuck in its first write. Whether or not a
        // marker gets in meanwhile, nothing confirms the writes: not drained.
        let started = std::time::Instant::now();
        assert!(!engine.drain(Duration::from_millis(150)).await, "a saturated writer is not drained");
        assert!(started.elapsed() >= Duration::from_millis(100), "the budget was used to wait for capacity");
        assert!(entered.load(Ordering::SeqCst) >= 1, "the writer was running, and stuck");
        assert!(store.retry_backlog() >= OVERFLOW);

        // A writer that is gone cannot drain either.
        let (closed, _) = tokio::sync::mpsc::channel::<WriterJob>(1);
        let gone = PgTransitionStore { tx: closed, engine: Arc::downgrade(&engine), retry: Default::default() };
        assert!(matches!(gone.flush(), Flush::Closed));
    }

    #[tokio::test]
    async fn retry_of_a_snapshot_evicted_from_the_ledger_is_written_and_never_drained_away() {
        let engine = engine();
        // A decision whose write is still owed when the ledger moves on.
        let doomed = decide(&engine);
        let owed = engine.transition(doomed).expect("in the ledger");
        for _ in 0..crate::predictor::LEDGER_CAP {
            decide(&engine);
        }
        assert!(engine.transition(doomed).is_none(), "evicted from the ledger");

        let healthy = Arc::new(AtomicBool::new(false));
        // What reached the table: which snapshot, in which state.
        let written: Arc<Mutex<Vec<(uuid::Uuid, i64)>>> = Default::default();
        let kept = (owed.correlation_id, owed.lifecycle_revision);
        let (up, rows) = (healthy.clone(), written.clone());
        let sink: TransitionSink = Arc::new(move |t| {
            let ok = up.load(Ordering::SeqCst);
            if ok {
                rows.lock().unwrap().push((t.correlation_id, t.lifecycle_revision));
            }
            Box::pin(async move { ok })
        });
        let store = Arc::new(PgTransitionStore::with_sink(sink, &engine));
        engine.attach_store(store.clone());

        // The database is down: the write fails and waits for a retry. The
        // ledger cannot supply the snapshot any more. If the retry pass let it
        // go for that reason, nothing would be waiting and the flush marker
        // would be answered although the row never reached the table.
        store.save(&owed);
        assert!(!engine.drain(Duration::from_millis(200)).await, "an evicted retry is not a written one");
        assert_eq!(store.retry_backlog(), 1, "the snapshot is still owed");
        assert!(written.lock().unwrap().is_empty());
        assert_eq!(engine.counters().storage_abandoned, 0);

        // The database is back: the snapshot is written as it was kept.
        healthy.store(true, Ordering::SeqCst);
        assert!(engine.drain(Duration::from_secs(10)).await, "drained once the kept snapshot was written");
        assert_eq!(store.retry_backlog(), 0);
        assert_eq!(*written.lock().unwrap(), vec![kept]);
        assert_eq!(engine.counters().storage_abandoned, 0);

        // Down for good: the evicted snapshot is given up on after its
        // retries, and that is counted. It never just disappears.
        healthy.store(false, Ordering::SeqCst);
        store.save(&owed);
        assert!(!engine.drain(Duration::from_secs(20)).await, "an abandoned evicted write is not a drained one");
        assert_eq!(engine.counters().storage_abandoned, 1);
        assert_eq!(store.retry_backlog(), 0);
        assert_eq!(written.lock().unwrap().len(), 1);

        // The same holds without an engine: the kept snapshot is all it takes.
        healthy.store(true, Ordering::SeqCst);
        let retry: RetrySet = Default::default();
        assert!(note_retry(&retry, &owed, 1));
        let sink: TransitionSink = {
            let rows = written.clone();
            Arc::new(move |t| {
                rows.lock().unwrap().push((t.correlation_id, t.lifecycle_revision));
                Box::pin(async { true })
            })
        };
        retry_transitions(&sink, &std::sync::Weak::new(), &retry).await;
        assert!(retry.lock().unwrap().is_empty());
        assert_eq!(*written.lock().unwrap(), vec![kept, kept]);
    }

    #[tokio::test]
    async fn flush_is_acknowledged_only_once_requeued_writes_are_written() {
        let engine = engine();
        let healthy = Arc::new(AtomicBool::new(false));
        let written: Arc<Mutex<Vec<uuid::Uuid>>> = Default::default();
        let (up, rows) = (healthy.clone(), written.clone());
        let sink: TransitionSink = Arc::new(move |t| {
            let ok = up.load(Ordering::SeqCst);
            if ok {
                rows.lock().unwrap().push(t.correlation_id);
            }
            Box::pin(async move { ok })
        });
        let store = Arc::new(PgTransitionStore::with_sink(sink, &engine));
        engine.attach_store(store.clone());

        // The database is down: the write fails and is put back for a retry.
        // The flush marker's own retry pass fails too. One pass that requeued
        // its writes has written nothing, so the marker stays unanswered.
        let id = decide(&engine);
        assert!(!engine.drain(Duration::from_millis(200)).await, "requeued writes are not drained writes");
        assert_eq!(store.retry_backlog(), 1);
        assert!(written.lock().unwrap().is_empty());

        // The database is back: the retry succeeds and only then is the
        // marker answered.
        healthy.store(true, Ordering::SeqCst);
        assert!(engine.drain(Duration::from_secs(10)).await, "drained once the retry went through");
        assert_eq!(store.retry_backlog(), 0);
        assert_eq!(*written.lock().unwrap(), vec![id]);
        assert_eq!(engine.counters().storage_abandoned, 0);

        // Down for good: the write is given up on after its retries. Nothing
        // is left to wait for, and still nothing was written: not drained.
        healthy.store(false, Ordering::SeqCst);
        decide(&engine);
        assert!(!engine.drain(Duration::from_secs(20)).await, "an abandoned write is not a drained one");
        assert_eq!(engine.counters().storage_abandoned, 1);
        assert_eq!(store.retry_backlog(), 0);
        assert_eq!(written.lock().unwrap().len(), 1);
    }
}
