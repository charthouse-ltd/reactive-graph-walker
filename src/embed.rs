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
//! the host graph's pgvector embeddings (nomic-embed-text via Ollama).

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
    // Use NomicEmbedTextV15 (768-dim) to match the host graph's pgvector embeddings.
    // This is the same model the host application uses via Ollama (nomic-embed-text).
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
/// (matches the stored memory_vectors format).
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
    // "search_document:" passage prefix inside `.embed()`, like the host application's
    // Python `model.embed()`. Prepending here double-prefixes and collapses
    // cosine similarity against the stored vectors → 0 matches.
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

/// [`embed_text`] for async callers: inference runs on the blocking pool.
///
/// The model sits behind one mutex, and optional background work (the latent
/// predictor) may be inside an inference when a request arrives. A handler
/// that called [`embed_text`] directly would park its Tokio worker on that
/// mutex, and every other task of that worker with it. Here only a blocking
/// thread waits; the worker stays free.
pub async fn embed_text_async(text: &str) -> anyhow::Result<Vec<f32>> {
    let text = text.to_owned();
    tokio::task::spawn_blocking(move || embed_text(&text))
        .await
        .map_err(|e| anyhow::anyhow!("embedding task failed: {e}"))?
}

/// [`embed_text`] for synchronous code that may be running on a Tokio worker
/// (helpers called from handlers with the self-model in hand). On a
/// multi-thread runtime the worker hands its other tasks to another thread
/// for the duration (`block_in_place`); anywhere else this is a plain call.
pub fn embed_text_yielding(text: &str) -> anyhow::Result<Vec<f32>> {
    use tokio::runtime::{Handle, RuntimeFlavor};
    match Handle::try_current() {
        Ok(runtime) if runtime.runtime_flavor() == RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(|| embed_text(text))
        }
        _ => embed_text(text),
    }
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
    let embedding =
        with_idle_model(|model| model.as_mut()?.embed(vec![text], None).ok()?.into_iter().next())?;
    if EMBED_CACHE.len() > 1024 {
        EMBED_CACHE.clear();
    }
    EMBED_CACHE.insert(key, embedding.clone());
    Some(embedding)
}

/// Run `infer` on the shared model if it becomes idle within the background
/// budget, holding the model's mutex for as long as `infer` takes. `None`
/// when the model stayed busy, or when `infer` produced nothing.
fn with_idle_model<T>(infer: impl FnOnce(&mut Option<TextEmbedding>) -> Option<T>) -> Option<T> {
    for _ in 0..BACKGROUND_ATTEMPTS {
        let mut lock = match EMBEDDER.try_lock() {
            Ok(lock) => lock,
            Err(std::sync::TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(BACKGROUND_BACKOFF);
                continue;
            }
        };
        return infer(&mut lock);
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

#[cfg(test)]
mod contention_tests {
    //! The model's mutex is shared by request handlers and by the latent
    //! predictor's background inference. These tests hold the real mutex the
    //! way a slow background inference does, through the real background
    //! path, and watch a Tokio worker while a foreground caller waits for it.
    //! No model is loaded: what is under test is who waits, and where.

    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// How long the background inference keeps the model.
    const HOLD: Duration = Duration::from_millis(600);

    /// The model's mutex is process-wide, so these tests take turns: two
    /// simulated inferences at once would spend each other's background budget.
    static TURN: Mutex<()> = Mutex::new(());

    fn my_turn() -> std::sync::MutexGuard<'static, ()> {
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start a background inference that takes `HOLD`; returns once it has
    /// the model's mutex.
    fn slow_background_inference() -> std::thread::JoinHandle<()> {
        let (started, running) = std::sync::mpsc::channel();
        let inference = std::thread::spawn(move || {
            let held = with_idle_model(|_model| {
                let _ = started.send(());
                std::thread::sleep(HOLD);
                Some(())
            });
            assert!(held.is_some(), "the background path found the model idle");
        });
        running.recv_timeout(Duration::from_secs(30)).expect("the background inference started");
        inference
    }

    /// A task that should run every few milliseconds. Its longest pause, in
    /// milliseconds, is how long its worker was kept from running anything.
    fn heartbeat() -> (Arc<AtomicBool>, Arc<AtomicU64>, tokio::task::JoinHandle<()>) {
        let (stop, longest) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (stopped, pause) = (stop.clone(), longest.clone());
        let beat = tokio::spawn(async move {
            let mut last = Instant::now();
            while !stopped.load(Ordering::SeqCst) {
                tokio::time::sleep(Duration::from_millis(5)).await;
                pause.fetch_max(last.elapsed().as_millis() as u64, Ordering::SeqCst);
                last = Instant::now();
            }
        });
        (stop, longest, beat)
    }

    fn millis(d: Duration) -> u64 {
        d.as_millis() as u64
    }

    #[tokio::test]
    async fn foreground_embedding_waits_for_a_slow_background_inference_off_the_worker() {
        // One worker: whatever blocks it stops the heartbeat.
        let _turn = my_turn();
        let inference = slow_background_inference();
        let (stop, longest, beat) = heartbeat();
        tokio::task::yield_now().await;
        let asked = Instant::now();
        let _ = embed_text_async("a request arriving while the predictor is embedding (async)".into()).await;
        let waited = asked.elapsed();
        stop.store(true, Ordering::SeqCst);
        beat.await.unwrap();
        inference.join().unwrap();
        assert!(waited >= HOLD / 2, "the caller did contend for the model ({waited:?})");
        let pause = longest.load(Ordering::SeqCst);
        assert!(pause < millis(HOLD) / 3, "the worker was held for {pause} ms behind a {HOLD:?} inference");

        // Control: the same call made directly on the worker, as the ingest
        // handler used to make it, holds the worker for the whole inference.
        let inference = slow_background_inference();
        let (stop, longest, beat) = heartbeat();
        tokio::task::yield_now().await;
        let _ = embed_text("a request arriving while the predictor is embedding (direct)");
        tokio::time::sleep(Duration::from_millis(20)).await;
        stop.store(true, Ordering::SeqCst);
        beat.await.unwrap();
        inference.join().unwrap();
        let pause = longest.load(Ordering::SeqCst);
        assert!(pause >= millis(HOLD) / 2, "the control did not reproduce the stall ({pause} ms)");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn synchronous_foreground_embedding_hands_its_worker_over_while_it_waits() {
        // The single worker runs both tasks: the synchronous caller (a helper
        // called from a handler) and the heartbeat.
        let _turn = my_turn();
        let inference = slow_background_inference();
        let (stop, longest, beat) = heartbeat();
        let caller = tokio::spawn(async {
            let asked = Instant::now();
            let _ = embed_text_yielding("a request arriving while the predictor is embedding (sync)");
            asked.elapsed()
        });
        let waited = caller.await.unwrap();
        stop.store(true, Ordering::SeqCst);
        beat.await.unwrap();
        inference.join().unwrap();
        assert!(waited >= HOLD / 2, "the caller did contend for the model ({waited:?})");
        let pause = longest.load(Ordering::SeqCst);
        assert!(pause < millis(HOLD) / 3, "the worker was held for {pause} ms behind a {HOLD:?} inference");
    }

    #[test]
    fn synchronous_embedding_outside_a_multi_thread_runtime_is_a_plain_call() {
        // No runtime, and a current-thread runtime (where `block_in_place`
        // would panic): both simply call through.
        assert!(embed_text_yielding("x").is_err() || EMBEDDER.lock().unwrap_or_else(|e| e.into_inner()).is_some());
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        runtime.block_on(async {
            let _ = embed_text_yielding("no runtime flavour may make this panic");
        });
    }
}
