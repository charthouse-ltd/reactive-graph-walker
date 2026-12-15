//! Rust-native text embeddings via fastembed.
//!
//! RGW can now understand text independently — no Python needed.
//! Embeddings power:
//!   - Seed selection (find nodes closest to input stimulus)
//!   - New node creation (embed web search results before storing)
//!   - Similarity computation (edge weight from embedding distance)
//!   - Dream chimera creation (vector math on embeddings)
//!
//! Model: nomic-ai/nomic-embed-text-v1.5 (768-dim) — matches
//! pgvector embeddings (nomic-embed-text via Ollama).

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use dashmap::DashMap;
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

lazy_static::lazy_static! {
    static ref EMBEDDER: Mutex<Option<TextEmbedding>> = Mutex::new(None);
    /// Cache identical text → embedding so repeated ingest content (RSS
    /// re-polls, retried webhooks) isn't re-embedded. ~3KB per entry; capped.
    static ref EMBED_CACHE: DashMap<u64, Vec<f32>> = DashMap::new();
}

/// Initialize the embedding model (call once on startup)
pub fn init() -> anyhow::Result<()> {
    // Use NomicEmbedTextV15 (768-dim) to match stored pgvector embeddings.
    // Matches the Ollama nomic-embed-text embedding model.
    let model = TextEmbedding::try_new(
        InitOptions::new(EmbeddingModel::NomicEmbedTextV15).with_show_download_progress(true),
    )?;

    // A panic while embedding must not poison the model for every later call.
    *EMBEDDER.lock().unwrap_or_else(|e| e.into_inner()) = Some(model);
    tracing::info!("[embed] Model loaded: nomic-embed-text-v1.5 (768-dim, matches pgvector)");
    Ok(())
}

/// Embed a single text string. Returns a 768-dim vector.
/// Prepends "search_document:" prefix for pgvector compatibility
/// (matches Python-embedded memory_vectors format).
pub fn embed_text(text: &str) -> anyhow::Result<Vec<f32>> {
    embed_text_traced(text, true).map(|(embedding, _)| embedding)
}

/// [`embed_text`], returning also whether the result came from the cache. With
/// `use_cache = false` the cache is not read, so the call pays the real embedding cost;
/// the evaluation harness relies on that to time each arm honestly.
pub fn embed_text_traced(text: &str, use_cache: bool) -> anyhow::Result<(Vec<f32>, bool)> {
    // Reuse a cached embedding for identical text instead of recomputing.
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    let key = hasher.finish();
    if use_cache
        && let Some(cached) = EMBED_CACHE.get(&key)
    {
        return Ok((cached.clone(), true));
    }

    let mut lock = EMBEDDER.lock().unwrap_or_else(|e| e.into_inner());
    let model = lock.as_mut().ok_or_else(|| anyhow::anyhow!("Embedder not initialized"))?;

    // Do NOT prepend a prefix manually: fastembed auto-applies the nomic
    // "search_document:" passage prefix inside `.embed()`, matching the host
    // Python `model.embed()`. Prepending here double-prefixes and collapses
    // cosine similarity against stored vectors → 0 matches.
    let embeddings = model.embed(vec![text], None)?;
    let embedding = embeddings
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No embedding produced"))?;

    if EMBED_CACHE.len() > 1024 {
        EMBED_CACHE.clear(); // simple bounded reset; embeddings are cheap to rebuild
    }
    EMBED_CACHE.insert(key, embedding.clone());
    Ok((embedding, false))
}

/// How often, and how far apart, a background caller looks for an idle model.
const BACKGROUND_ATTEMPTS: usize = 40;
const BACKGROUND_BACKOFF: std::time::Duration = std::time::Duration::from_millis(25);

/// [`embed_text`] for optional background work. It never queues on the model:
/// while a foreground caller holds it, this backs off and looks again, and
/// gives up (`None`) after about a second. So background work adds no waiting
/// line in front of request handlers; the most it can cost one is the single
/// inference it has already started. Blocking: call it from a blocking thread.
pub fn embed_text_background(text: &str) -> Option<Vec<f32>> {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    let key = hasher.finish();
    if let Some(cached) = EMBED_CACHE.get(&key) {
        return Some(cached.clone());
    }
    for _ in 0..BACKGROUND_ATTEMPTS {
        let mut lock = match EMBEDDER.try_lock() {
            Ok(lock) => lock,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(BACKGROUND_BACKOFF);
                continue;
            }
        };
        let model = lock.as_mut()?;
        let embedding = model.embed(vec![text], None).ok()?.into_iter().next()?;
        drop(lock);
        if EMBED_CACHE.len() > 1024 {
            EMBED_CACHE.clear();
        }
        EMBED_CACHE.insert(key, embedding.clone());
        return Some(embedding);
    }
    None
}

/// Embed multiple texts at once (batch processing)
pub fn embed_batch(texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut lock = EMBEDDER.lock().unwrap_or_else(|e| e.into_inner());
    let model = lock.as_mut().ok_or_else(|| anyhow::anyhow!("Embedder not initialized"))?;

    let texts_owned: Vec<String> = texts.iter().map(|t| t.to_string()).collect();
    let embeddings = model.embed(texts_owned, None)?;
    Ok(embeddings)
}

/// Cosine similarity between two vectors
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a < f32::EPSILON || norm_b < f32::EPSILON {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

/// Find the most similar text from a list (returns index + similarity)
pub fn most_similar(query: &str, candidates: &[&str]) -> anyhow::Result<Option<(usize, f32)>> {
    let query_emb = embed_text(query)?;
    let candidate_embs = embed_batch(candidates)?;

    let mut best = None;
    for (i, emb) in candidate_embs.iter().enumerate() {
        let sim = cosine_similarity(&query_emb, emb);
        match best {
            None => best = Some((i, sim)),
            Some((_, best_sim)) if sim > best_sim => best = Some((i, sim)),
            _ => {}
        }
    }

    Ok(best)
}
