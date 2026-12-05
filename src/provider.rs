//! LLM Provider — unified interface for local + cloud models.
//!
//! Routes between:
//!   - Local: Qwen via embedded llama.cpp (fast, free, in-process)
//!   - Cloud: Gemini 3 Pro via API (powerful, costs money, network hop)
//!
//! The graph walker decides task complexity. Simple expression → local.
//! Complex reasoning, tool use, multimodal → cloud.

use serde::{Deserialize, Serialize};

use crate::llm::LlmEngine;

/// Provider configuration
#[derive(Debug, Clone, Deserialize)]
pub struct ProviderConfig {
    /// Path to local GGUF model
    pub local_model_path: Option<String>,
    /// GPU layers for local model (0 = CPU only)
    pub local_gpu_layers: u32,
    /// Context window for local model
    pub local_ctx_size: u32,

    /// Cloud model configurations (multiple providers)
    pub cloud_models: Vec<CloudModelConfig>,

    /// Routing: complexity threshold (0-1). Above this → cloud.
    pub cloud_threshold: f32,
}

/// Configuration for a cloud LLM provider
#[derive(Debug, Clone, Deserialize)]
pub struct CloudModelConfig {
    /// Provider name: "gemini", "anthropic", "openai", "groq"
    pub provider: String,
    /// Model name (e.g. "gemini-3-pro", "claude-sonnet-4-6", "gpt-4o")
    pub model: String,
    /// API key
    pub api_key: String,
    /// API base URL (provider-specific)
    pub api_url: Option<String>,
    /// What this model is best at: "reasoning", "creative", "fast", "code"
    pub strength: String,
    /// Cost per 1M tokens (for routing decisions)
    pub cost_per_million: f32,
    /// Priority (lower = preferred when strengths match)
    pub priority: u8,
}

impl Default for ProviderConfig {
    fn default() -> Self {
        Self {
            local_model_path: None,
            local_gpu_layers: 99,
            local_ctx_size: 4096,
            cloud_models: Vec::new(),
            cloud_threshold: 0.7,
        }
    }
}

/// Unified LLM provider
pub struct Provider {
    local: Option<LlmEngine>,
    /// DeepSeek engine, wired from DEEPSEEK_API_KEY when present. This is the
    /// primary path: one engine that routes between chat and reasoner tiers.
    deepseek: Option<LlmEngine>,
    ollama: Option<(String, String)>,
    /// Model name for the cheap/fast tier (default "deepseek-chat").
    chat_model: String,
    /// Model name for the expensive reasoning tier (default "deepseek-reasoner").
    reasoner_model: String,
    config: ProviderConfig,
}

/// Which model handled the request
use crate::openai::{Message, messages_with_system, recent_messages};

#[derive(Debug, Serialize)]
pub enum ModelUsed {
    Local(String),
    Cloud(String),
    Fallback,
}

/// Generation result
#[derive(Debug, Serialize)]
pub struct GenerateResult {
    pub text: String,
    pub model_used: ModelUsed,
    pub tokens_generated: u32,
    pub elapsed_ms: f64,
}

/// Shared transport for requests that do not need a per-host DNS pin.
pub(crate) fn http_client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(reqwest::Client::new)
}

pub(crate) async fn read_response_body(mut response: reqwest::Response) -> anyhow::Result<Vec<u8>> {
    const MAX_BYTES: usize = 2 * 1024 * 1024;
    let size = response.content_length().unwrap_or_default();
    anyhow::ensure!(size <= MAX_BYTES as u64, "response body exceeds 2 MiB");
    let mut body = Vec::with_capacity(size as usize);
    while let Some(chunk) = response.chunk().await.map_err(reqwest::Error::without_url)? {
        anyhow::ensure!(chunk.len() <= MAX_BYTES - body.len(), "response body exceeds 2 MiB");
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

async fn cloud_json(response: reqwest::Response) -> Result<serde_json::Value, String> {
    let status = response.status();
    let result = async {
        let body = read_response_body(response).await?;
        anyhow::ensure!(status.is_success(), "provider returned HTTP {status}");
        Ok(serde_json::from_slice(&body)?)
    }.await;
    result.map_err(|error: anyhow::Error| {
        crate::metrics::record_failure();
        error.to_string()
    })
}

impl Provider {
    pub fn from_env() -> Option<Self> {
        let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "llama3.2".into());
        Self::with_ollama(std::env::var("OLLAMA_URL").ok().as_deref().map(|url| (url, model.as_str())))
    }

    pub(crate) fn with_ollama(ollama: Option<(&str, &str)>) -> Option<Self> {
        let mut provider = Self::new(ProviderConfig::default()).ok()?;
        provider.ollama = ollama.filter(|(url, _)| !url.trim().is_empty())
            .map(|(url, model)| (url.to_owned(), model.to_owned()));
        (provider.deepseek.is_some() || !provider.config.cloud_models.is_empty()
            || provider.local.is_some() || provider.ollama.is_some()).then_some(provider)
    }

    /// Initialize the provider — load local model if path given
    pub fn new(config: ProviderConfig) -> anyhow::Result<Self> {
        let local = if let Some(ref path) = config.local_model_path {
            match LlmEngine::load(path, config.local_gpu_layers, config.local_ctx_size) {
                Ok(engine) => {
                    tracing::info!("[provider] Local model loaded: {}", path);
                    Some(engine)
                }
                Err(e) => {
                    tracing::warn!("[provider] Local model failed to load: {}. Cloud-only mode.", e);
                    None
                }
            }
        } else {
            tracing::info!("[provider] No local model configured. Cloud-only mode.");
            None
        };

        // Wire DeepSeek on by default from the environment. This is the
        // primary generation path; chat vs reasoner is chosen per call.
        let chat_model =
            std::env::var("DEEPSEEK_MODEL").unwrap_or_else(|_| "deepseek-chat".into());
        let reasoner_model = std::env::var("DEEPSEEK_REASONER_MODEL")
            .unwrap_or_else(|_| "deepseek-reasoner".into());
        let deepseek = match std::env::var("DEEPSEEK_API_KEY") {
            Ok(key) if !key.is_empty() => match LlmEngine::new(&key, &chat_model) {
                Ok(engine) => {
                    tracing::info!(
                        "[provider] DeepSeek wired: chat={} reasoner={} (routed by difficulty)",
                        chat_model, reasoner_model
                    );
                    Some(engine)
                }
                Err(e) => {
                    tracing::warn!("[provider] DeepSeek init failed: {}. Falling back.", e);
                    None
                }
            },
            _ => {
                tracing::info!("[provider] DEEPSEEK_API_KEY not set — DeepSeek path disabled.");
                None
            }
        };

        Ok(Self { local, deepseek, ollama: None, chat_model, reasoner_model, config })
    }

    /// Generate text — routes between local and cloud based on complexity.
    ///
    /// complexity: 0.0 = trivial (journal entry, short response)
    ///             1.0 = hard (blog post, analysis, multi-step reasoning)
    /// difficult:  hard signal from metacog (stuck / break-loop) that forces
    ///             reasoner escalation regardless of the complexity score.
    pub async fn generate(
        &self,
        system: &str,
        user: &str,
        complexity: f32,
        difficult: bool,
        max_tokens: Option<u32>,
        temperature: f32,
    ) -> GenerateResult {
        let messages = [Message { role: "user".into(), content: user.to_owned() }];
        self.generate_messages(system, &messages, complexity, difficult, max_tokens, temperature).await
    }

    pub async fn generate_messages(
        &self,
        system: &str,
        messages: &[Message],
        complexity: f32,
        difficult: bool,
        max_tokens: Option<u32>,
        temperature: f32,
    ) -> GenerateResult {
        let start = std::time::Instant::now();
        let raw_system = system;
        let raw_history = serde_json::to_string(messages).expect("message strings serialize");
        let system = crate::budget::budget_prompt(raw_system);
        let history = recent_messages(messages);
        let elapsed_ms = || start.elapsed().as_secs_f64() * 1000.0;
        let cloud_allowed = || crate::metrics::spend_allows().map_err(|reason| {
            crate::metrics::record_throttle();
            tracing::warn!(%reason, "Cloud generation throttled");
        }).is_ok();
        let cache_key = |model: &str| {
            crate::budget::prompt_hash(model, raw_system, &raw_history, max_tokens, temperature)
        };
        let cached_result = |hash, model: &str| {
            crate::budget::dedup_lookup(hash).map(|text| {
                crate::metrics::record_dedup_hit();
                GenerateResult {
                    tokens_generated: crate::budget::approx_tokens(&text) as u32,
                    text,
                    model_used: ModelUsed::Cloud(model.to_owned()),
                    elapsed_ms: elapsed_ms(),
                }
            })
        };

        // ── DeepSeek primary path: route, dedup, call, account ──
        if let Some(ref ds) = self.deepseek {
            let model = if crate::budget::wants_reasoner(complexity, difficult) {
                self.reasoner_model.as_str()
            } else {
                self.chat_model.as_str()
            };

            let label = format!("deepseek:{model}");
            let hash = cache_key(&label);
            if let Some(hit) = cached_result(hash, &label) {
                return hit;
            }

            if cloud_allowed() {
                match ds.chat_messages_with_model(model, &system, &history, max_tokens, temperature).await {
                    Ok((text, usage)) => {
                        crate::budget::dedup_store(hash, &text);
                        tracing::info!(
                            "[provider] DeepSeek {} (complexity={:.2} difficult={})",
                            model, complexity, difficult
                        );
                        return GenerateResult {
                            tokens_generated: usage.completion_tokens,
                            text,
                            model_used: ModelUsed::Cloud(format!("deepseek:{}", model)),
                            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        };
                    }
                    Err(e) => {
                        tracing::warn!("[provider] DeepSeek failed: {}. Trying fallbacks.", e);
                    }
                }
            }
        }

        let system = system.as_str();

        // Route: simple → local, complex → cloud
        if complexity < self.config.cloud_threshold {
            // Try local first
            if let Some(ref llm) = self.local {
                match llm.chat_messages_with_model(llm.model_name(), system, &history, max_tokens, temperature).await {
                    Ok((text, _)) => {
                        return GenerateResult {
                            tokens_generated: text.split_whitespace().count() as u32,
                            text,
                            model_used: ModelUsed::Local(llm.model_name().into()),
                            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        };
                    }
                    Err(e) => {
                        tracing::warn!("[provider] Local generation failed: {}. Falling back to cloud.", e);
                    }
                }
            }
        }

        // Cloud: try models in priority order, matching strength to task
        let task_strength = if complexity > 0.9 { "reasoning" }
            else if complexity > 0.7 { "creative" }
            else { "fast" };

        let mut models: Vec<&CloudModelConfig> = self.config.cloud_models.iter().collect();
        // Sort: matching strength first, then by priority, then by cost
        models.sort_by(|a, b| {
            let a_match = (a.strength == task_strength) as u8;
            let b_match = (b.strength == task_strength) as u8;
            b_match.cmp(&a_match)
                .then(a.priority.cmp(&b.priority))
                .then(a.cost_per_million.partial_cmp(&b.cost_per_million).unwrap_or(std::cmp::Ordering::Equal))
        });

        for model_cfg in &models {
            let label = format!("{}:{}", model_cfg.provider, model_cfg.model);
            let hash = cache_key(&label);
            if let Some(hit) = cached_result(hash, &label) {
                return hit;
            }
            if !cloud_allowed() {
                continue;
            }
            let result = match model_cfg.provider.as_str() {
                "gemini" => generate_gemini(&model_cfg.api_key, &model_cfg.model, system, &history, max_tokens, temperature).await,
                "anthropic" => generate_anthropic(&model_cfg.api_key, &model_cfg.model, system, &history, max_tokens, temperature).await,
                "openai" => generate_openai_compat(
                    model_cfg.api_url.as_deref().unwrap_or("https://api.openai.com"),
                    &model_cfg.api_key, &model_cfg.model, system, &history, max_tokens, temperature,
                ).await,
                "groq" => generate_openai_compat(
                    model_cfg.api_url.as_deref().unwrap_or("https://api.groq.com/openai"),
                    &model_cfg.api_key, &model_cfg.model, system, &history, max_tokens, temperature,
                ).await,
                "deepseek" => generate_openai_compat(
                    model_cfg.api_url.as_deref().unwrap_or("https://api.deepseek.com"),
                    &model_cfg.api_key, &model_cfg.model, system, &history, max_tokens, temperature,
                ).await,
                other => {
                    tracing::warn!("[provider] Unknown provider: {}", other);
                    continue;
                }
            };

            match result {
                Ok(text) => {
                    crate::budget::dedup_store(hash, &text);
                    tracing::info!(
                        "[provider] Cloud: {}:{} (strength={}, task={})",
                        model_cfg.provider, model_cfg.model, model_cfg.strength, task_strength
                    );
                    return GenerateResult {
                        tokens_generated: text.split_whitespace().count() as u32,
                        text,
                        model_used: ModelUsed::Cloud(format!("{}:{}", model_cfg.provider, model_cfg.model)),
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                    };
                }
                Err(e) => {
                    tracing::warn!("[provider] {}:{} failed: {}. Trying next.", model_cfg.provider, model_cfg.model, e);
                    continue;
                }
            }
        }

        // Fallback: local even if complex (better than nothing)
        if complexity >= self.config.cloud_threshold
            && let Some(ref llm) = self.local
            && let Ok((text, _)) = llm.chat_messages_with_model(llm.model_name(), system, &history, max_tokens, temperature).await {
                return GenerateResult {
                    tokens_generated: text.split_whitespace().count() as u32,
                    text,
                    model_used: ModelUsed::Fallback,
                    elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                };
            }

        if let Some((url, model)) = &self.ollama
            && let Ok(text) = crate::openai::forward_to_ollama(
                url, model, &history, system, temperature, max_tokens,
            ).await
        {
            return GenerateResult {
                tokens_generated: crate::budget::approx_tokens(&text) as u32,
                text,
                model_used: ModelUsed::Local(model.clone()),
                elapsed_ms: elapsed_ms(),
            };
        }

        GenerateResult {
            text: String::new(),
            model_used: ModelUsed::Fallback,
            tokens_generated: 0,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        }
    }

    pub(crate) fn has_ollama(&self) -> bool {
        self.ollama.is_some()
    }
}

/// Simple per-provider rate limiter
struct RateLimiter {
    calls: std::sync::Mutex<Vec<f64>>,  // timestamps of recent calls
    max_per_minute: u32,
}

impl RateLimiter {
    fn new(max_per_minute: u32) -> Self {
        Self {
            calls: std::sync::Mutex::new(Vec::new()),
            max_per_minute,
        }
    }

    fn try_acquire(&self) -> bool {
        let mut calls = self.calls.lock().unwrap();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();

        // Remove calls older than 60s
        calls.retain(|&t| now - t < 60.0);

        if calls.len() < self.max_per_minute as usize {
            calls.push(now);
            true
        } else {
            false  // Rate limited
        }
    }
}

// Global rate limiters per provider
lazy_static::lazy_static! {
    static ref RATE_LIMITERS: std::sync::Mutex<std::collections::HashMap<String, RateLimiter>> =
        std::sync::Mutex::new(std::collections::HashMap::new());
}

fn check_rate_limit(provider: &str, model: &str, rpm: u32) -> bool {
    let key = format!("{}:{}", provider, model);
    let mut limiters = RATE_LIMITERS.lock().unwrap();
    let limiter = limiters.entry(key).or_insert_with(|| RateLimiter::new(rpm));
    limiter.try_acquire()
}

/// Call Anthropic Claude API
fn estimated_prompt_tokens(system: &str, history: &[Message]) -> u64 {
    (crate::budget::approx_tokens(system) + history.iter()
        .map(|message| crate::budget::approx_tokens(&message.content))
        .sum::<usize>()) as u64
}

async fn generate_anthropic(
    api_key: &str,
    model: &str,
    system: &str,
    history: &[Message],
    max_tokens: Option<u32>,
    temperature: f32,
) -> Result<String, String> {
    if !check_rate_limit("anthropic", model, 50) {
        return Err("Rate limited".into());
    }

    let body = serde_json::json!({
        "model": model,
        "max_tokens": max_tokens.unwrap_or(1024),
        "system": system,
        "messages": history,
        "temperature": temperature,
    });

    let client = http_client();
    let resp = client
        .post("https://api.anthropic.com/v1/messages")
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .json(&body)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Anthropic request failed: {}", e.without_url()))?;

    let data = cloud_json(resp).await?;
    let text = data["content"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| {
            crate::metrics::record_failure();
            "No text in Anthropic response".to_string()
        })?;
    let pt = data["usage"]["input_tokens"].as_u64()
        .unwrap_or_else(|| estimated_prompt_tokens(system, history));
    let ct = data["usage"]["output_tokens"].as_u64()
        .unwrap_or_else(|| crate::budget::approx_tokens(&text) as u64);
    crate::metrics::record_call(model, pt, ct);
    Ok(text)
}

/// Call any OpenAI-compatible API (OpenAI, Groq, Together, etc.)
async fn generate_openai_compat(
    base_url: &str,
    api_key: &str,
    model: &str,
    system: &str,
    history: &[Message],
    max_tokens: Option<u32>,
    temperature: f32,
) -> Result<String, String> {
    if !check_rate_limit("openai-compat", model, 50) {
        return Err("Rate limited".into());
    }

    let body = serde_json::json!({
        "model": model,
        "messages": messages_with_system(system, history),
        "max_tokens": max_tokens.unwrap_or(1024),
        "temperature": temperature,
    });

    let client = http_client();
    let resp = client
        .post(format!("{}/v1/chat/completions", base_url))
        .header("Authorization", format!("Bearer {}", api_key))
        .json(&body)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("OpenAI-compat request failed: {}", e.without_url()))?;

    let data = cloud_json(resp).await?;
    let text = data["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| {
            crate::metrics::record_failure();
            "No content in response".to_string()
        })?;
    let pt = data["usage"]["prompt_tokens"].as_u64()
        .unwrap_or_else(|| estimated_prompt_tokens(system, history));
    let ct = data["usage"]["completion_tokens"].as_u64()
        .unwrap_or_else(|| crate::budget::approx_tokens(&text) as u64);
    crate::metrics::record_call(model, pt, ct);
    Ok(text)
}

/// Call Gemini API directly
async fn generate_gemini(
    api_key: &str,
    model: &str,
    system: &str,
    history: &[Message],
    max_tokens: Option<u32>,
    temperature: f32,
) -> Result<String, String> {
    if !check_rate_limit("gemini", model, 60) {
        return Err("Rate limited".into());
    }

    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
        model
    );

    let body = serde_json::json!({
        "system_instruction": {
            "parts": [{"text": system}]
        },
        "contents": history.iter().map(|message| serde_json::json!({
            "role": if message.role == "assistant" { "model" } else { "user" },
            "parts": [{"text": message.content}],
        })).collect::<Vec<_>>(),
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens.unwrap_or(1024),
        }
    });

    let client = http_client();
    let resp = client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Gemini request failed: {}", e.without_url()))?;

    let data = cloud_json(resp).await?;

    let text = data["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| {
            crate::metrics::record_failure();
            "No text in Gemini response".to_string()
        })?;
    let pt = data["usageMetadata"]["promptTokenCount"].as_u64()
        .unwrap_or_else(|| estimated_prompt_tokens(system, history));
    let ct = data["usageMetadata"]["candidatesTokenCount"].as_u64()
        .unwrap_or_else(|| crate::budget::approx_tokens(&text) as u64);
    crate::metrics::record_call(model, pt, ct);
    Ok(text)
}
