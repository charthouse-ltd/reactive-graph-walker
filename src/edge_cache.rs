//! Edge Cache — in-memory hot subgraph for walker performance.
//!
//! Walkers hit RAM instead of PostgreSQL for edge lookups.
//! Edge neighborhoods are preloaded in batches. Write-back
//! batches flush to pgvector periodically.
//!
//! This is the difference between 20 hops/second and 2000+.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use dashmap::DashMap;
use sqlx::PgPool;

use crate::db::MemoryEdge;

/// Thread-safe edge cache using lock-free DashMap.
/// Walkers read without contention. Writes are atomic.
pub struct EdgeCache {
    /// node_id → outgoing/incoming edges
    edges: Arc<DashMap<i32, Vec<MemoryEdge>>>,

    /// Pending edge writes (strengthening, new edges)
    /// Batch-flushed to DB periodically
    pending_write: Arc<DashMap<i32, f32>>, // edge_id → delta

    /// Nodes currently loaded in cache
    loaded_nodes: Arc<DashMap<i32, bool>>,

    /// Node domains cached for scoring (node_id → domain)
    nodes: DashMap<i32, crate::db::GraphNode>,
    scope: crate::db::GraphScope,
    lazy_remaining: tokio::sync::Mutex<usize>,

    pub(crate) inhibition: bool,
    salience: Option<Arc<DashMap<i32, f32>>>,

    /// DB pool for cache misses
    pool: PgPool,

    /// Cache statistics
    pub hits: Arc<std::sync::atomic::AtomicU64>,
    pub misses: Arc<std::sync::atomic::AtomicU64>,
    pub flushes: Arc<std::sync::atomic::AtomicU64>,
}

pub struct CacheStats {
    hits: u64,
    misses: u64,
    flushes: u64,
    loaded_nodes: usize,
    pending_writes: usize,
}

impl EdgeCache {
    pub fn salience(&self, id: i32) -> Option<f32> {
        self.salience.as_ref()?.get(&id).map(|value| *value)
    }

    async fn preload_salience(&self, ids: &[i32]) {
        let Some(cache) = &self.salience else { return };
        let ids: Vec<_> = ids.iter().copied().filter(|id| !cache.contains_key(id)).collect();
        if ids.is_empty() { return; }
        let rows = sqlx::query_as::<_, (i32, f64, i32, f32)>(
            "SELECT id, stored_at::float8, access_count, importance::real FROM memory_vectors WHERE id = ANY($1)"
        ).bind(ids).fetch_all(&self.pool).await;
        if let Ok(rows) = rows {
            let now = crate::core::now();
            for (id, stored, accesses, importance) in rows {
                cache.insert(id, crate::walker::retrieval_multiplier(now - stored, accesses, importance));
            }
        }
    }

    /// Create a new edge cache backed by the given DB pool.
    pub fn new(pool: PgPool) -> Self {
        Self::with_lazy_budget(pool, 0)
    }

    pub(crate) fn with_lazy_budget(pool: PgPool, max_lazy_loads: usize) -> Self {
        Self {
            edges: Arc::new(DashMap::new()),
            pending_write: Arc::new(DashMap::new()),
            loaded_nodes: Arc::new(DashMap::new()),
            nodes: DashMap::new(),
            scope: crate::db::GraphScope::from_env(),
            lazy_remaining: tokio::sync::Mutex::new(max_lazy_loads),
            inhibition: crate::core::opt_in(std::env::var("RGW_LATERAL_INHIBITION_ENABLED").ok().as_deref()),
            salience: crate::core::opt_in(std::env::var("RGW_MEMORY_DECAY_ENABLED").ok().as_deref())
                .then(|| Arc::new(DashMap::new())),
            pool,
            hits: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            misses: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            flushes: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    /// Get edges for a node. Synchronous — lock-free DashMap read.
    /// Returns empty vec on cache miss (caller should preload).
    pub fn try_get(&self, node_id: i32) -> Vec<MemoryEdge> {
        if let Some(edges) = self.edges.get(&node_id) {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return edges.clone();
        }
        self.misses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Vec::new()
    }

    /// Whether this node's edges have been loaded. `try_get` returns an empty list both
    /// for a node with no edges and for a node that was never loaded; this tells them apart.
    pub fn is_loaded(&self, node_id: i32) -> bool {
        self.loaded_nodes.contains_key(&node_id)
    }

    /// Get a node's domain synchronously from cache.
    pub fn get_domain(&self, node_id: i32) -> Option<String> {
        self.nodes.get(&node_id).map(|node| node.domain.clone())
    }

    pub(crate) fn node(&self, id: i32) -> Option<crate::db::GraphNode> {
        self.nodes.get(&id).map(|node| node.clone())
    }

    pub(crate) fn adjacency(&self) -> HashMap<i32, HashSet<i32>> {
        let mut adjacency: HashMap<i32, HashSet<i32>> = HashMap::new();
        for entry in self.edges.iter() {
            for edge in entry.value() {
                adjacency.entry(edge.source_id).or_default().insert(edge.target_id);
                adjacency.entry(edge.target_id).or_default().insert(edge.source_id);
            }
        }
        adjacency
    }

    pub(crate) async fn load_lazy(&self, id: i32) -> Result<bool, sqlx::Error> {
        if self.is_loaded(id) {
            return Ok(true);
        }
        let mut remaining = self.lazy_remaining.lock().await;
        if self.is_loaded(id) {
            return Ok(true);
        }
        if *remaining == 0 {
            return Ok(false);
        }
        *remaining -= 1;
        self.preload_batch(&[id]).await?;
        Ok(true)
    }

    /// Preload edges and endpoint metadata in batches.
    pub async fn preload_batch(&self, node_ids: &[i32]) -> Result<usize, sqlx::Error> {
        let ids: Vec<_> = node_ids.iter().copied().filter(|id| !self.is_loaded(*id))
            .collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        if ids.is_empty() {
            return Ok(0);
        }
        let mut edges = crate::db::edge_neighborhoods(&self.pool, &ids, &self.scope).await?;
        let mut metadata: HashSet<_> = ids.iter().copied().collect();
        metadata.extend(edges.values().flatten().flat_map(|edge| [edge.source_id, edge.target_id]));
        let metadata: Vec<_> = metadata.into_iter().filter(|id| !self.nodes.contains_key(id)).collect();
        if !metadata.is_empty() {
            let nodes = crate::db::graph_nodes(&self.pool, &metadata, &self.scope).await?;
            if self.salience.is_some() {
                let visible: Vec<_> = nodes.iter().map(|node| node.id).collect();
                self.preload_salience(&visible).await;
            }
            for node in nodes {
                self.nodes.insert(node.id, node);
            }
        }
        for &id in &ids {
            self.edges.insert(id, edges.remove(&id).unwrap_or_default());
            self.loaded_nodes.insert(id, true);
        }
        Ok(ids.len())
    }

    /// Preload seed neighborhoods and their immediate neighbors.
    pub async fn preload_radius(&self, seed_ids: &[i32]) -> Result<usize, sqlx::Error> {
        let loaded = self.preload_batch(seed_ids).await?;
        let neighbors: Vec<_> = seed_ids.iter().flat_map(|&seed| {
            self.try_get(seed).into_iter().map(move |edge| {
                if edge.source_id == seed { edge.target_id } else { edge.source_id }
            })
        }).collect();
        Ok(loaded + self.preload_batch(&neighbors).await?)
    }

    /// Queue an edge strengthening for batch flush.
    /// Non-blocking — just adds to the pending map.
    pub fn strengthen_edge(&self, edge_id: i32, delta: f32) {
        self.pending_write
            .entry(edge_id)
            .and_modify(|d| *d += delta)
            .or_insert(delta);
    }

    /// Queue multiple edge strengthenings.
    pub fn strengthen_edges(&self, edge_ids: &[i32], delta: f32) {
        for &eid in edge_ids {
            self.pending_write
                .entry(eid)
                .and_modify(|d| *d += delta)
                .or_insert(delta);
        }
    }

    /// Add a newly created edge to the cache immediately
    /// (so subsequent walks see it).
    pub fn cache_new_edge(&self, edge: &MemoryEdge) {
        for id in [edge.source_id, edge.target_id] {
            if self.is_loaded(id) {
                let mut edges = self.edges.entry(id).or_default();
                if let Some(existing) = edges.iter_mut().find(|existing| existing.id == edge.id) {
                    *existing = edge.clone();
                } else {
                    edges.push(edge.clone());
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn cache_test_node(&self, node: crate::db::GraphNode) {
        self.loaded_nodes.insert(node.id, true);
        self.nodes.insert(node.id, node);
    }

    /// Flush pending edge writes to the database.
    /// Called periodically or at session end.
    ///
    /// Drains each pending entry atomically (`remove`), so deltas queued by
    /// walkers while the flush is in flight are kept for the next flush instead
    /// of being wiped by a blanket `clear()`. Every edge receives its own
    /// accumulated delta. If the write fails, the deltas are re-queued and the
    /// error is returned; callers log it.
    pub async fn flush(&self) -> Result<u64, sqlx::Error> {
        let keys: Vec<i32> = self.pending_write.iter().map(|e| *e.key()).collect();
        if keys.is_empty() {
            return Ok(0);
        }
        let pending: Vec<(i32, f32)> = keys
            .iter()
            .filter_map(|k| self.pending_write.remove(k))
            .collect();
        if pending.is_empty() {
            return Ok(0);
        }
        let count = pending.len() as u64;

        if let Err(e) = crate::db::strengthen_edges_each(&self.pool, &pending).await {
            // Put the deltas back so nothing is lost; the next flush retries.
            for (id, d) in pending {
                self.pending_write.entry(id).and_modify(|x| *x += d).or_insert(d);
            }
            return Err(e);
        }
        self.flushes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tracing::debug!("[cache] Flushed {} edge writes to DB", count);
        Ok(count)
    }

    /// Invalidate a node's cache entry (called when edges change externally).
    pub fn invalidate_node(&self, node_id: i32) {
        if let Some(cache) = &self.salience { cache.remove(&node_id); }
        self.nodes.remove(&node_id);
        self.edges.remove(&node_id);
        self.loaded_nodes.remove(&node_id);
    }

    /// Get cache statistics.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(std::sync::atomic::Ordering::Relaxed),
            misses: self.misses.load(std::sync::atomic::Ordering::Relaxed),
            flushes: self.flushes.load(std::sync::atomic::Ordering::Relaxed),
            loaded_nodes: self.loaded_nodes.len(),
            pending_writes: self.pending_write.len(),
        }
    }

    /// Clear the entire cache.
    pub fn clear(&self) {
        self.nodes.clear();
        if let Some(cache) = &self.salience { cache.clear(); }
        self.edges.clear();
        self.loaded_nodes.clear();
        self.pending_write.clear();
    }
}

impl std::fmt::Display for CacheStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let total = self.hits + self.misses;
        let hit_rate = if total > 0 {
            self.hits as f64 / total as f64 * 100.0
        } else {
            0.0
        };
        write!(
            f,
            "hits={} misses={} hit_rate={:.0}% nodes={} pending_writes={} flushes={}",
            self.hits, self.misses, hit_rate, self.loaded_nodes, self.pending_writes, self.flushes
        )
    }
}
