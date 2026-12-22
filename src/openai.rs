//! OpenAI-compatible API layer.
//!
//! Makes RGW a drop-in replacement for Ollama/OpenAI. Host clients
//! calls POST /v1/chat/completions and gets a response. Internally:
//! 1. Parse the prompt → extract stimulus
//! 2. Graph walk (parallel, emotionally biased)
//! 3. Forward to Qwen via Ollama for text expression
//! 4. Return in OpenAI format (503 when no model produced text)
//!
//! From outside: looks like any LLM.
//! Inside: graph traversal + LLM expression.

use std::sync::Arc;
use std::time::Instant;

use axum::{extract::State, http::StatusCode, Json};
use serde::{Deserialize, Serialize};

use crate::api::{AppState, ModeError, request_self_model};
use crate::graph::EmotionalState;
use crate::walker;

// ── OpenAI-compatible request/response types ────────────────────

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    pub model: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub tools: Vec<serde_json::Value>,
    // RGW extensions
    #[serde(default, alias = "emotional_state")]
    pub rgw_emotion: Option<EmotionalState>,
    #[serde(default = "default_walkers")]
    pub rgw_walkers: usize,
    #[serde(default = "default_steps")]
    pub rgw_steps: usize,
    /// Per-request cognitive mode override ("autonomous" or "compliant")
    #[serde(default)]
    pub rgw_mode: Option<String>,
    /// Audience identifier for Theory of Mind (e.g. "user:alice", "twitter:bob").
    /// When set, RGW conditions expression on its model of this audience
    /// and updates that model from the exchange.
    #[serde(default)]
    pub rgw_audience: Option<String>,
    /// A/B control arm. When true, bypass the RGW substrate entirely (no walk,
    /// no self-model, no ToM, no drift) and answer via plain top-k memory
    /// retrieval + the LLM. This is the baseline the full substrate must beat.
    #[serde(default)]
    pub rgw_bypass: bool,
}

fn default_temp() -> f32 { 0.7 }
fn default_walkers() -> usize { 4 }
fn default_steps() -> usize { 5 }

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    // RGW metadata (non-standard but useful)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rgw_metadata: Option<RgwMetadata>,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize)]
pub struct RgwMetadata {
    pub walker_action: String,
    pub walker_domain: String,
    pub walker_agreement: f32,
    pub walker_novelty: f32,
    pub walk_ms: f64,
    pub expression_ms: f64,
    pub total_ms: f64,
}

// ── Models list (Ollama compatibility) ──────────────────────────

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

/// GET /v1/models — list available models (Ollama compat)
pub async fn list_models() -> Json<ModelList> {
    Json(ModelList {
        object: "list".into(),
        data: vec![ModelInfo {
            id: "rgw".into(),
            object: "model".into(),
            created: 0,
            owned_by: "diverger".into(),
        }],
    })
}

// ── Main chat completions endpoint ──────────────────────────────

/// POST /v1/chat/completions — the main endpoint.
/// RGW thinks via graph walk, then forwards to Qwen for expression.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<ChatRequest>,
) -> Result<Json<ChatResponse>, ModeError> {
    crate::api::validate_emotion(req.rgw_emotion.as_ref())?;
    if req.rgw_audience.as_deref().is_some_and(|id| id.trim().is_empty() || !crate::core::valid_label(id)) {
        return Err((StatusCode::BAD_REQUEST, "invalid audience identifier"));
    }
    (req.rgw_walkers, req.rgw_steps) = state.admission.limits.walk(req.rgw_walkers, req.rgw_steps);
    req.max_tokens = Some(req.max_tokens.unwrap_or(1024).clamp(1, state.admission.limits.completion_tokens as u32));
    let (self_model, autonomous) = chat_self_model(&state.self_model, req.rgw_mode.as_deref()).await?;
    let start = Instant::now();

    // 1. Extract stimulus from the last user message
    let stimulus = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.clone())
        .unwrap_or_default();

    // Extract system prompt (forwarded to Qwen)
    let system_prompt = req
        .messages
        .iter()
        .filter(|m| m.role == "system")
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");

    // ── A/B control arm ──
    // `rgw_bypass: true` answers WITHOUT the substrate (no walk, self-model,
    // ToM, or drift) — just top-k memory retrieval + the LLM. Same model, same
    // memory store; the honest baseline the full path must beat on identical
    // inputs. Lets a harness flip arms per request.
    if req.rgw_bypass {
        return bypass_completion(&state, &req, &stimulus, &system_prompt, start).await;
    }

    // 2. Graph walk — RGW thinks
    let walk_start = Instant::now();

    if autonomous && let Some(ref aid) = req.rgw_audience {
        let mut sm = state.self_model.lock().await;
        if sm.mode == crate::core::CognitiveMode::Autonomous {
            sm.active_audience_id = Some(aid.clone());
        }
    }

    // The last user message is the cue: under RGW_SEED_MODE=query the walk starts from it.
    // The rollback mode does not embed.
    let cue_embedding = if walker::cue_needed(crate::seeding::seed_mode(), None) {
        crate::seeding::embed_cue(&stimulus, false).await
    } else {
        None
    };
    let walk_opts = walker::WalkOptions { cue_embedding, ..Default::default() };
    let (walk_output, _, session) = walker::try_walk_with_session(
        &state.pool,
        req.rgw_walkers,
        req.rgw_steps,
        &self_model,
        walk_opts,
        false,
    )
    .await.map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "walk failed"))?;

    if autonomous && let Some(session) = &session
        && self_model.lock().await.mode == crate::core::CognitiveMode::Autonomous {
        state.diverger.suppress_walk_seeds(session);
    }

    let walk_ms = walk_start.elapsed().as_secs_f64() * 1000.0;

    let mut walker_context = walker::format_walk_narrative(&walk_output, &state.pool).await;
    let residues = crate::api::visible_dream_residues(&state.pool, &self_model, session.as_ref()).await;
    walker::append_dream_residues(&mut walker_context, &residues);

    // Theory of Mind: condition expression on what we know about this audience.
    let audience_context = if autonomous && let Some(ref aid) = req.rgw_audience {
        let sm = self_model.lock().await;
        crate::metacog::format_audience_context(&sm, aid)
    } else {
        String::new()
    };

    // 4. Generate text — route through provider or fall back to Ollama
    //
    // Complexity is derived from walker output:
    //   - High novelty + low agreement = complex (needs strong model)
    //   - Low novelty + high agreement = simple (cheap/local model)
    let complexity = (walk_output.novelty_score * 0.6 + (1.0 - walk_output.agreement_score) * 0.4)
        .clamp(0.0, 1.0);

    let expr_start = Instant::now();
    // Provider system context = caller's system prompt + audience model (ToM) + walk.
    // There is no external difficulty signal here; the complexity score (derived
    // from walker novelty/disagreement) decides chat vs reasoner via its threshold.
    let mut system_with_context = String::new();
    if !system_prompt.is_empty() {
        system_with_context.push_str(&system_prompt);
        system_with_context.push_str("\n\n");
    }
    if !audience_context.is_empty() {
        system_with_context.push_str(&audience_context);
        system_with_context.push_str("\n\n");
    }
    system_with_context.push_str(&walker_context);
    // No text means no answer: fail before anything is recorded as said to the audience.
    let text = express(&state, &req, &system_with_context, complexity)
        .await
        .ok_or(NO_MODEL)?;
    let expr_ms = expr_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;

    // Notify diverger about the walk (edges were changed)
    // The walk itself already strengthened edges — diverger will cascade

    tracing::info!(
        "[rgw] Chat: walk={:.0}ms expr={:.0}ms total={:.0}ms domain={} action={}",
        walk_ms, expr_ms, total_ms,
        walk_output.primary_domain,
        walk_output.recommended_action,
    );

    // Update audience beliefs only for an autonomous exchange.
    if autonomous && let Some(ref aid) = req.rgw_audience {
        let response = (!stimulus.is_empty()).then_some(stimulus.as_str());
        let (response_embedding, message_embedding) = audience_embeddings(response, &text).await;
        let mut sm = state.self_model.lock().await;
        if sm.mode == crate::core::CognitiveMode::Autonomous {
            if let Some(response) = response
                && let Some(noticing) = crate::metacog::record_audience_response_with_embedding(
                    &mut sm, aid, response, response_embedding.as_deref())
            {
                sm.noticings.push(noticing);
                sm.cap_noticings();
            }
            crate::metacog::record_audience_output_with_embedding(
                &mut sm, aid, &text, &walk_output.primary_domain, message_embedding);
        }
    }

    // 5. Return OpenAI-formatted response
    let response = ChatResponse {
        id: format!("rgw-{}", uuid_simple()),
        object: "chat.completion".into(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        model: "rgw".into(),
        choices: vec![Choice {
            index: 0,
            message: Message {
                role: "assistant".into(),
                content: text,
            },
            finish_reason: "stop".into(),
        }],
        usage: Usage {
            prompt_tokens: stimulus.len() as u32 / 4,  // Rough estimate
            completion_tokens: 0,  // Filled by Qwen
            total_tokens: 0,
        },
        rgw_metadata: Some(RgwMetadata {
            walker_action: walk_output.recommended_action.clone(),
            walker_domain: walk_output.primary_domain.clone(),
            walker_agreement: walk_output.agreement_score,
            walker_novelty: walk_output.novelty_score,
            walk_ms,
            expression_ms: expr_ms,
            total_ms,
        }),
    };

    Ok(Json(response))
}

async fn chat_self_model(
    shared: &Arc<tokio::sync::Mutex<crate::core::SelfModel>>, requested: Option<&str>,
) -> Result<(Arc<tokio::sync::Mutex<crate::core::SelfModel>>, bool), ModeError> {
    let model = request_self_model(shared, requested, false).await?;
    let autonomous = Arc::ptr_eq(&model, shared);
    Ok((model, autonomous))
}

pub(crate) async fn audience_embeddings(
    response: Option<&str>, message: &str,
) -> (Option<Vec<f32>>, Option<Vec<f32>>) {
    let response_embedding = match response {
        Some(text) => crate::embed::embed_text_async(text).await.ok(),
        None => None,
    };
    let message_embedding = if message.len() > 10 {
        crate::embed::embed_text_async(message).await.ok()
    } else {
        None
    };
    (response_embedding, message_embedding)
}

/// Baseline for comparisons with the full graph walk. It uses the same model
/// and memory store through top-k vector retrieval.
async fn bypass_completion(
    state: &Arc<AppState>,
    req: &ChatRequest,
    stimulus: &str,
    system_prompt: &str,
    start: Instant,
) -> Result<Json<ChatResponse>, ModeError> {
    // Top-k memory retrieval — the "vector store + LLM" baseline. The excerpts go
    // into a prompt, so they pass the same source-type privacy filter as the narrative.
    let retr_start = Instant::now();
    let excluded = walker::narrative_excluded_source_types();
    let memory_context = match crate::embed::embed_text_async(stimulus).await {
        Ok(emb) => match crate::db::find_similar_documents(&state.pool, &emb, 5, 0.8, &excluded).await {
            Ok(nodes) if !nodes.is_empty() => {
                let lines: Vec<String> = nodes
                    .iter()
                    .map(|(_, sim, content)| {
                        format!("- ({:.2}) {}", sim, crate::core::safe_truncate(content, 200))
                    })
                    .collect();
                format!("Relevant memory:\n{}", lines.join("\n"))
            }
            _ => String::new(),
        },
        Err(_) => String::new(),
    };
    let retr_ms = retr_start.elapsed().as_secs_f64() * 1000.0;

    let expr_start = Instant::now();
    let mut system = String::new();
    if !system_prompt.is_empty() {
        system.push_str(system_prompt);
        system.push_str("\n\n");
    }
    system.push_str(&memory_context);
    let text = express(state, req, &system, 0.5)
        .await
        .ok_or(NO_MODEL)?;
    let expr_ms = expr_start.elapsed().as_secs_f64() * 1000.0;
    let total_ms = start.elapsed().as_secs_f64() * 1000.0;

    tracing::info!(
        "[rgw] Chat (BYPASS arm): retr={:.0}ms expr={:.0}ms total={:.0}ms",
        retr_ms, expr_ms, total_ms
    );

    Ok(Json(ChatResponse {
        id: format!("rgw-{}", uuid_simple()),
        object: "chat.completion".into(),
        created: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        model: "rgw".into(),
        choices: vec![Choice {
            index: 0,
            message: Message { role: "assistant".into(), content: text },
            finish_reason: "stop".into(),
        }],
        usage: Usage {
            prompt_tokens: stimulus.len() as u32 / 4,
            completion_tokens: 0,
            total_tokens: 0,
        },
        rgw_metadata: Some(RgwMetadata {
            walker_action: "bypass".into(),
            walker_domain: String::new(),
            walker_agreement: 0.0,
            walker_novelty: 0.0,
            walk_ms: 0.0,
            expression_ms: expr_ms,
            total_ms,
        }),
    }))
}

// ── Expression ──────────────────────────────────────────────────

/// Fixed reply when no model produced text. Walk context and retrieved memory
/// are prompt material; they are never returned in place of an answer.
const NO_MODEL: ModeError = (StatusCode::SERVICE_UNAVAILABLE, "no language model produced a response");

/// Keep the newest turns in order within the history budget.
pub(crate) fn recent_messages(messages: &[Message]) -> Vec<Message> {
    let mut remaining = crate::budget::max_prompt_tokens();
    let mut history = Vec::new();
    for message in messages.iter().rev().filter(|message| message.role != "system").take(20) {
        if remaining <= 1 {
            break;
        }
        let cost = crate::budget::approx_tokens(&message.content) + 1;
        if cost > remaining {
            if history.is_empty() {
                history.push(Message {
                    role: message.role.clone(),
                    content: crate::budget::budget_text(&message.content, remaining - 1),
                });
            }
            break;
        }
        history.push(message.clone());
        remaining -= cost;
    }
    history.reverse();
    history
}

pub(crate) fn messages_with_system(system: &str, history: &[Message]) -> Vec<Message> {
    let mut messages = Vec::with_capacity(history.len() + 1);
    messages.push(Message { role: "system".into(), content: system.to_owned() });
    messages.extend_from_slice(history);
    messages
}

/// Text from the provider router, else from Ollama. `None` when neither produced
/// any (unreachable, error status, spend ceiling, empty or whitespace-only text).
async fn express(
    state: &AppState,
    req: &ChatRequest,
    system_with_context: &str,
    complexity: f32,
) -> Option<String> {
    if let Some(ref provider) = state.provider {
        let result = provider
            .generate_messages(system_with_context, &req.messages, complexity, false, req.max_tokens, req.temperature)
            .await;
        if !result.text.trim().is_empty() {
            tracing::info!(
                "[rgw] Provider routed: {:?} (complexity={:.2})",
                result.model_used, complexity
            );
            return Some(result.text);
        }
        if provider.has_ollama() {
            return None;
        }
        tracing::warn!("[rgw] Provider returned empty, falling back to Ollama");
    }
    match forward_to_ollama(
        &state.ollama_url, &state.expression_model,
        &recent_messages(&req.messages), system_with_context, req.temperature, req.max_tokens,
    ).await {
        Ok(text) if !text.trim().is_empty() => Some(text),
        Ok(_) => {
            tracing::warn!("[rgw] Ollama returned empty text; no completion");
            None
        }
        Err(e) => {
            tracing::warn!("[rgw] Ollama forward failed: {}; no completion", e);
            None
        }
    }
}

// ── Ollama forwarding ───────────────────────────────────────────

/// Forward the enriched prompt to Ollama (Qwen) for text generation.
/// RGW did the thinking. Qwen does the writing.
pub(crate) async fn forward_to_ollama(
    ollama_url: &str,
    model: &str,
    history: &[Message],
    system_with_context: &str,
    temperature: f32,
    max_tokens: Option<u32>,
) -> Result<String, String> {
    let messages = messages_with_system(system_with_context, history);

    let body = serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens.unwrap_or(1024),
        "stream": false,
    });

    let client = crate::provider::http_client();
    let resp = client
        .post(format!("{}/v1/chat/completions", ollama_url))
        .json(&body)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| format!("Ollama request failed: {}", e.without_url()))?;

    let status = resp.status();
    let body = crate::provider::read_response_body(resp).await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("Ollama returned {status}"));
    }

    let data: serde_json::Value = serde_json::from_slice(&body)
        .map_err(|e| format!("Ollama response parse failed: {e}"))?;

    data["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.to_string())
        .ok_or_else(|| "No content in Ollama response".into())
}

// ── Helpers ─────────────────────────────────────────────────────

fn uuid_simple() -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    format!("{:016x}", rng.random::<u64>())
}
