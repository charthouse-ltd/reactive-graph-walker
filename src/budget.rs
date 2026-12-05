//! Prompt budgeting, dedup, and model routing — the three levers that
//! bound DeepSeek cost without dulling cognition.
//!
//!   * `budget_text`  — cap an enriched prompt to a token budget so graph
//!     context can't grow unbounded into the request body.
//!   * dedup cache    — near-duplicate cognition states hash to the same
//!     prompt; serve the cached completion instead of
//!     paying for an identical call (idempotency).
//!   * `wants_reasoner` — route to the expensive `deepseek-reasoner` only
//!     when difficulty genuinely warrants it.
//!
//! All thresholds are env-overridable so operators can tune without a rebuild.

use std::collections::HashMap;
use std::sync::Mutex;
use sha2::{Digest, Sha256};
use std::time::{SystemTime, UNIX_EPOCH};


/// ~4 chars per token is the standard rough heuristic for English/code.
pub fn approx_tokens(s: &str) -> usize {
    s.chars().count().div_ceil(4)
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f64(key: &str, default: f64) -> f64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Max tokens allowed in an assembled prompt segment (graph context + system).
/// The user's own stimulus is budgeted separately and more generously.
pub fn max_prompt_tokens() -> usize {
    env_usize("DEEPSEEK_MAX_PROMPT_TOKENS", 2000)
}

/// Cap `s` to `max_tokens` worth of characters. Preserves BOTH the head and
/// the tail, because structured prompts often carry their key instruction last
/// (e.g. the critic's "Output ONLY JSON" contract). Head-only truncation would
/// silently drop it. Returns `s` untouched when already within budget.
pub fn budget_text(s: &str, max_tokens: usize) -> String {
    if approx_tokens(s) <= max_tokens {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let max_chars = max_tokens.saturating_mul(4);
    if chars.len() <= max_chars {
        return s.to_string();
    }
    // Keep 70% from the front (context) and 30% from the back (instructions).
    let head_len = max_chars * 7 / 10;
    let tail_len = max_chars - head_len;
    let head: String = chars[..head_len].iter().collect();
    let tail: String = chars[chars.len() - tail_len..].iter().collect();
    format!("{}\n…[context trimmed to fit token budget]…\n{}", head, tail)
}

/// Convenience: budget a prompt segment to the configured ceiling.
pub fn budget_prompt(s: &str) -> String {
    budget_text(s, max_prompt_tokens())
}

// ── Prompt-hash dedup / idempotency ──────────────────────────────

/// Time-to-live for a cached completion, in seconds.
fn dedup_ttl_secs() -> f64 {
    env_f64("RGW_DEDUP_TTL_SECS", 60.0)
}

type DedupCache = HashMap<[u8; 32], (f64, String)>;

lazy_static::lazy_static! {
    /// prompt_hash → (unix_secs_stored, completion_text)
    static ref DEDUP: Mutex<DedupCache> = Mutex::new(HashMap::new());
}

fn now_secs() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Stable hash of everything that makes a completion request distinct.
/// Temperature is included: a high-temperature creative request must NOT be
/// served a cached low-temperature answer (or vice-versa).
pub fn prompt_hash(
    model: &str,
    system: &str,
    user: &str,
    max_tokens: Option<u32>,
    temperature: f32,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    for field in [model, system, user] {
        hash.update(field.len().to_le_bytes());
        hash.update(field.as_bytes());
    }
    hash.update([u8::from(max_tokens.is_some())]);
    hash.update(max_tokens.unwrap_or_default().to_le_bytes());
    hash.update(temperature.to_bits().to_le_bytes());
    hash.finalize().into()
}

/// Return a cached completion for this prompt if one was stored within the TTL.
/// A hit means an identical call can be skipped entirely.
pub fn dedup_lookup(hash: [u8; 32]) -> Option<String> {
    let ttl = dedup_ttl_secs();
    if ttl <= 0.0 {
        return None; // dedup disabled
    }
    let cache = DEDUP.lock().unwrap_or_else(|e| e.into_inner());
    let (stored_at, text) = cache.get(&hash)?;
    (now_secs() - stored_at < ttl).then(|| text.clone())
}

/// Store a completion so identical near-future prompts can reuse it.
pub fn dedup_store(hash: [u8; 32], text: &str) {
    if dedup_ttl_secs() <= 0.0 || text.is_empty() {
        return;
    }
    let mut cache = DEDUP.lock().unwrap_or_else(|e| e.into_inner());
    if cache.len() >= 256 && !cache.contains_key(&hash)
        && let Some(oldest) = cache.iter().min_by(|a, b| a.1.0.total_cmp(&b.1.0)).map(|(key, _)| *key)
    {
        cache.remove(&oldest);
    }
    cache.insert(hash, (now_secs(), text.to_owned()));
}

// ── Model routing: chat vs reasoner ──────────────────────────────

/// Complexity at/above which we escalate to `deepseek-reasoner`.
pub fn reasoner_complexity_threshold() -> f32 {
    env_f32("RGW_REASONER_COMPLEXITY", 0.85)
}

/// Decide whether a task is hard enough to justify the reasoner.
/// `difficult` is a hard signal from metacog (e.g. stuck/break-loop) that
/// forces escalation regardless of the numeric complexity score.
pub fn wants_reasoner(complexity: f32, difficult: bool) -> bool {
    difficult || complexity >= reasoner_complexity_threshold()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_leaves_short_text_untouched() {
        let s = "hello world";
        assert_eq!(budget_text(s, 1000), s);
    }

    #[test]
    fn budget_trims_long_text() {
        let s = "x".repeat(10_000); // ~2500 tokens
        let out = budget_text(&s, 100); // cap ~400 chars
        assert!(out.len() < s.len());
        assert!(out.contains("context trimmed"));
        assert!(approx_tokens(&out) <= 120);
    }

    #[test]
    fn budget_preserves_head_and_tail() {
        // A trailing instruction must survive truncation (head+tail policy).
        let body = "MIDDLE ".repeat(2000); // huge filler
        let s = format!("HEAD_MARKER {body} TAIL_INSTRUCTION");
        let out = budget_text(&s, 50);
        assert!(out.len() < s.len(), "should have truncated");
        assert!(out.contains("HEAD_MARKER"), "head must survive");
        assert!(out.contains("TAIL_INSTRUCTION"), "tail instruction must survive");
    }

    #[test]
    fn identical_prompts_hash_equal() {
        let a = prompt_hash("deepseek-chat", "sys", "user", Some(256), 0.3);
        let b = prompt_hash("deepseek-chat", "sys", "user", Some(256), 0.3);
        let c = prompt_hash("deepseek-chat", "sys", "user2", Some(256), 0.3);
        let d = prompt_hash("deepseek-chat", "sys", "user", Some(256), 1.5); // diff temp
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d, "different temperature must not collide");
    }

    #[test]
    fn dedup_roundtrips_within_ttl() {
        let h = prompt_hash("m", "s", "u-unique-test-key", Some(10), 0.0);
        assert!(dedup_lookup(h).is_none());
        dedup_store(h, "cached answer");
        assert_eq!(dedup_lookup(h).as_deref(), Some("cached answer"));
    }

    #[test]
    fn reasoner_only_when_hard() {
        assert!(!wants_reasoner(0.5, false));
        assert!(wants_reasoner(0.5, true));   // forced by difficulty signal
        assert!(wants_reasoner(0.95, false)); // forced by high complexity
    }
}
