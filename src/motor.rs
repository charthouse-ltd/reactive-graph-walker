//! Motor Cortex — RGW commands the execution backend to act.
//!
//! When the Diverger fires a walk and the result says "express" or
//! "explore" or "search", the motor cortex translates that into an
//! HTTP command to the Python backend API.
//!
//! Rust brain → Python body. The brain decides, the body executes.
//!
//! The `params` field carries action-specific payloads, enabling
//! multimodal commands (image prompts, social targets, blog metadata)
//! without changing the MotorCommand struct for each new capability.
//!
//! Every outbound action goes through [`MotorGate`] (RGW_MOTOR_MODE:
//! off | shadow | propose | live, default shadow). Only the gate sends.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// Command that RGW sends to the execution backend.
///
/// Actions: "tweet", "blog", "journal", "search", "explore",
///          "image_generate", "post_social", "email", "nothing"
///
/// The `params` field carries action-specific structured data:
///   - image_generate: {"prompt": "...", "style": "...", "size": "1024x1024", "provider": "comfyui"}
///   - post_social:    {"platform": "twitter", "text": "...", "image_url": "...", "schedule_at": "..."}
///   - blog:           {"title": "...", "body_md": "...", "tags": [...], "publish": true}
///   - tweet:          {"text": "...", "reply_to": "...", "media_ids": [...]}
///   - email:          {"to": "...", "subject": "...", "body": "..."}
///
/// The `audience_id` field enables theory of mind: the cognitive engine records
/// what was said and to whom, building an audience model over time.
#[derive(Debug, Clone, Serialize)]
pub struct MotorCommand {
    pub correlation_id: uuid::Uuid,
    /// What to do
    pub action: String,
    /// Which domain this relates to
    pub domain: String,
    /// Walker context (enriched prompt for the LLM)
    pub walker_context: String,
    /// Expression seeds (memory fragments to express)
    pub expression_seeds: Vec<serde_json::Value>,
    /// Confidence (0-1)
    pub confidence: f32,
    /// Novelty (0-1)
    pub novelty: f32,
    /// Search query (if action = "search")
    pub search_query: Option<String>,
    /// Action-specific parameters (flexible JSON payload for multimodal commands)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<serde_json::Value>,
    /// Who is the audience for this output? (Theory of Mind)
    /// e.g. "twitter:followers", "user:alice", "dm:bob"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audience_id: Option<String>,
}

// ── Motor gate ──────────────────────────────────────────────────────
//
// Every outbound motor action goes through one gate. The mode is fixed at
// startup from RGW_MOTOR_MODE and defaults to Shadow: nothing leaves the
// process until a human says so.

/// Max proposals held in the queue (pending + decided).
pub const PROPOSAL_CAP: usize = 100;
/// Max recent shadow records kept for inspection.
pub const SHADOW_RING_CAP: usize = 50;
/// Pending proposals older than this become expired.
pub const PROPOSAL_TTL_SECS: u64 = 86_400;
/// Timeout for diverger-originated sends (unchanged from the old execute()).
pub const DEFAULT_SEND_TIMEOUT: Duration = Duration::from_secs(5);

/// How outbound motor actions are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MotorMode {
    /// Drop the action (debug log, counted).
    Off,
    /// Don't send; log at INFO and keep in the shadow ring. Default.
    Shadow,
    /// Don't send; queue for a human to approve or reject.
    Propose,
    /// Send immediately.
    Live,
}

impl MotorMode {
    /// Parse RGW_MOTOR_MODE. Unset, empty or unrecognised → Shadow (never Live by accident).
    pub fn from_env_value(v: Option<&str>) -> MotorMode {
        let raw = v.unwrap_or("");
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => MotorMode::Off,
            "shadow" | "" => MotorMode::Shadow,
            "propose" => MotorMode::Propose,
            "live" => MotorMode::Live,
            other => {
                tracing::warn!(
                    "[motor] Unrecognised RGW_MOTOR_MODE {:?}; using shadow (valid: off|shadow|propose|live)",
                    other
                );
                MotorMode::Shadow
            }
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            MotorMode::Off => "off",
            MotorMode::Shadow => "shadow",
            MotorMode::Propose => "propose",
            MotorMode::Live => "live",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposalStatus {
    Pending,
    Sending,
    ApprovedSent,
    ApprovedSendFailed,
    Rejected,
    Expired,
}

/// A motor action waiting for (or past) a human decision.
#[derive(Debug, Clone, Serialize)]
pub struct Proposal {
    pub correlation_id: uuid::Uuid,
    pub id: u64,
    pub created_at: u64,
    /// "diverger" | "tool:<name>"
    pub source: String,
    /// Server-side target base URL (RGW_MOTOR_URL), never request input.
    pub target: String,
    pub command: MotorCommand,
    pub status: ProposalStatus,
    pub decided_at: Option<u64>,
    pub note: Option<String>,
    /// Outcome of the send on approve (e.g. "HTTP 200" or an error).
    pub send_result: Option<String>,
    #[serde(skip)]
    timeout: Duration,
}

/// What the gate would have sent while in shadow mode.
#[derive(Debug, Clone, Serialize)]
pub struct ShadowRecord {
    pub at: u64,
    pub source: String,
    pub target: String,
    pub command: MotorCommand,
}

/// Result of dispatching a command through the gate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchOutcome {
    Dropped,
    Shadowed,
    Queued(u64),
    /// HTTP status and response body (2xx).
    Sent(u16, String),
    SendFailed(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateError {
    NotFound,
    AlreadyDecided,
    Expired,
}

#[derive(Debug, Default)]
struct Counters {
    off_dropped: AtomicU64,
    shadowed: AtomicU64,
    proposed: AtomicU64,
    sent: AtomicU64,
    send_failed: AtomicU64,
    approved: AtomicU64,
    rejected: AtomicU64,
    expired: AtomicU64,
}

impl Counters {
    fn snapshot(&self) -> serde_json::Value {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        serde_json::json!({
            "off_dropped": g(&self.off_dropped),
            "shadowed": g(&self.shadowed),
            "proposed": g(&self.proposed),
            "sent": g(&self.sent),
            "send_failed": g(&self.send_failed),
            "approved": g(&self.approved),
            "rejected": g(&self.rejected),
            "expired": g(&self.expired),
        })
    }
}

/// The single gate for outbound motor actions.
#[derive(Debug)]
pub struct MotorGate {
    mode: MotorMode,
    proposals: Mutex<VecDeque<Proposal>>,
    shadow: Mutex<VecDeque<ShadowRecord>>,
    next_id: AtomicU64,
    counters: Counters,
    outcomes: Mutex<VecDeque<OutcomeRecord>>,
    episodic: Mutex<crate::episodic::EpisodicMemory>,
    origins: Mutex<VecDeque<(uuid::Uuid, MotorOrigin)>>,
    // Serialize callback read/update/learning, without holding a std mutex across I/O.
    outcome_writer: tokio::sync::Mutex<()>,
    walk_outcome_writer: Arc<tokio::sync::Mutex<()>>,
    pub(crate) eligibility: Mutex<crate::consolidation::TraceRing>,
    pub(crate) sleep_cycle: tokio::sync::Mutex<()>,
}

struct ApprovalInFlight<'a> {
    gate: &'a MotorGate,
    id: u64,
}

impl Drop for ApprovalInFlight<'_> {
    fn drop(&mut self) {
        let mut proposals = self.gate.proposals.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(proposal) = proposals.iter_mut().find(|proposal| proposal.id == self.id)
            && proposal.status == ProposalStatus::Sending
        {
            proposal.status = ProposalStatus::ApprovedSendFailed;
            proposal.send_result = Some("delivery interrupted".into());
            self.gate.counters.send_failed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl MotorGate {
    pub fn new(mode: MotorMode) -> Self {
        Self {
            mode,
            proposals: Mutex::new(VecDeque::new()),
            shadow: Mutex::new(VecDeque::new()),
            next_id: AtomicU64::new(1),
            counters: Counters::default(),
            outcomes: Mutex::new(VecDeque::new()),
            episodic: Mutex::new(crate::episodic::EpisodicMemory::new()),
            origins: Mutex::new(VecDeque::new()),
            outcome_writer: tokio::sync::Mutex::new(()),
            walk_outcome_writer: Arc::default(),
            eligibility: Mutex::default(),
            sleep_cycle: tokio::sync::Mutex::new(()),
        }
    }

    pub fn mode(&self) -> MotorMode {
        self.mode
    }

    /// Dispatch with the default (diverger) send timeout.
    pub async fn dispatch(&self, source: &str, base_url: &str, cmd: MotorCommand) -> DispatchOutcome {
        self.dispatch_with_timeout(source, base_url, cmd, DEFAULT_SEND_TIMEOUT).await
    }

    /// Dispatch a command. Only the Live branch sends.
    pub async fn dispatch_with_timeout(
        &self,
        source: &str,
        base_url: &str,
        cmd: MotorCommand,
        timeout: Duration,
    ) -> DispatchOutcome {
        match self.mode {
            MotorMode::Off => {
                self.counters.off_dropped.fetch_add(1, Ordering::Relaxed);
                tracing::debug!("[motor] OFF: dropped {} from {} (domain={})", cmd.action, source, cmd.domain);
                DispatchOutcome::Dropped
            }
            MotorMode::Shadow => {
                self.counters.shadowed.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    "[motor] SHADOW: would send {} from {} (domain={}, confidence={:.0}%)",
                    cmd.action, source, cmd.domain, cmd.confidence * 100.0
                );
                let mut ring = self.shadow.lock().unwrap_or_else(|e| e.into_inner());
                if ring.len() >= SHADOW_RING_CAP {
                    ring.pop_front();
                }
                ring.push_back(ShadowRecord {
                    at: now_secs(),
                    source: source.to_string(),
                    target: base_url.to_string(),
                    command: cmd,
                });
                DispatchOutcome::Shadowed
            }
            MotorMode::Propose => {
                let id = self.next_id.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    "[motor] PROPOSE: queued #{} {} from {} (domain={})",
                    id, cmd.action, source, cmd.domain
                );
                let mut q = self.proposals.lock().unwrap_or_else(|e| e.into_inner());
                if q.len() >= PROPOSAL_CAP {
                    // Prefer evicting a decided entry; otherwise drop the oldest pending.
                    let idx = q
                        .iter()
                        .position(|p| !matches!(p.status, ProposalStatus::Pending | ProposalStatus::Sending))
                        .or_else(|| q.iter().position(|p| p.status == ProposalStatus::Pending));
                    let Some(idx) = idx else {
                        return DispatchOutcome::Dropped;
                    };
                    if let Some(old) = q.remove(idx)
                        && old.status == ProposalStatus::Pending
                    {
                        tracing::warn!(
                            "[motor] Proposal queue full ({}); dropped oldest pending #{} ({})",
                            PROPOSAL_CAP, old.id, old.command.action
                        );
                    }
                }
                q.push_back(Proposal {
                    correlation_id: cmd.correlation_id,
                    id,
                    created_at: now_secs(),
                    source: source.to_string(),
                    target: base_url.to_string(),
                    command: cmd,
                    status: ProposalStatus::Pending,
                    decided_at: None,
                    note: None,
                    send_result: None,
                    timeout,
                });
                self.counters.proposed.fetch_add(1, Ordering::Relaxed);
                DispatchOutcome::Queued(id)
            }
            MotorMode::Live => match send(base_url, &cmd, timeout).await {
                Ok((status, body)) => match delivery(status, &body) {
                    Ok(()) => {
                        self.remember_sent(&cmd, base_url);
                        self.counters.sent.fetch_add(1, Ordering::Relaxed);
                        tracing::info!(
                            "[motor] Sent: {} from {} (domain={}, confidence={:.0}%)",
                            cmd.action, source, cmd.domain, cmd.confidence * 100.0
                        );
                        DispatchOutcome::Sent(status, body)
                    }
                    Err(reason) => {
                        self.counters.send_failed.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!("[motor] Backend did not execute {} from {}: {}", cmd.action, source, reason);
                        DispatchOutcome::SendFailed(reason)
                    }
                },
                Err(e) => {
                    self.counters.send_failed.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!("[motor] Failed to reach backend for {}: {}", cmd.action, e);
                    DispatchOutcome::SendFailed(e)
                }
            },
        }
    }

    /// Mark pending proposals past their TTL as expired.
    fn expire_locked(&self, q: &mut VecDeque<Proposal>, now: u64) {
        for p in q.iter_mut() {
            if p.status == ProposalStatus::Pending && now.saturating_sub(p.created_at) >= PROPOSAL_TTL_SECS {
                p.status = ProposalStatus::Expired;
                p.decided_at = Some(now);
                self.counters.expired.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Approve a pending proposal: sends it exactly once and records the result.
    pub async fn approve(&self, id: u64) -> Result<Proposal, GateError> {
        // Claim the proposal under the lock (status flips away from Pending so a
        // concurrent approve sees AlreadyDecided), then send without holding it.
        let (target, cmd, timeout) = {
            let mut q = self.proposals.lock().unwrap_or_else(|e| e.into_inner());
            let now = now_secs();
            self.expire_locked(&mut q, now);
            let p = q.iter_mut().find(|p| p.id == id).ok_or(GateError::NotFound)?;
            match p.status {
                ProposalStatus::Pending => {}
                ProposalStatus::Expired => return Err(GateError::Expired),
                _ => return Err(GateError::AlreadyDecided),
            }
            p.status = ProposalStatus::Sending;
            p.decided_at = Some(now);
            p.send_result = Some("sending".into());
            (p.target.clone(), p.command.clone(), p.timeout)
        };
        let _in_flight = ApprovalInFlight { gate: self, id };
        self.counters.approved.fetch_add(1, Ordering::Relaxed);

        let (status, result) = match send(&target, &cmd, timeout).await {
            Ok((code, body)) => match delivery(code, &body) {
                Ok(()) => {
                    self.counters.sent.fetch_add(1, Ordering::Relaxed);
                    (ProposalStatus::ApprovedSent, format!("HTTP {}", code))
                }
                Err(reason) => {
                    self.counters.send_failed.fetch_add(1, Ordering::Relaxed);
                    (ProposalStatus::ApprovedSendFailed, reason)
                }
            },
            Err(e) => {
                self.counters.send_failed.fetch_add(1, Ordering::Relaxed);
                (ProposalStatus::ApprovedSendFailed, e)
            }
        };

        if status == ProposalStatus::ApprovedSent {
            self.remember_sent(&cmd, &target);
        }

        let mut q = self.proposals.lock().unwrap_or_else(|e| e.into_inner());
        match q.iter_mut().find(|p| p.id == id) {
            Some(p) => {
                p.status = status;
                p.send_result = Some(result);
                Ok(p.clone())
            }
            None => Err(GateError::NotFound),
        }
    }

    /// Reject a pending proposal. Nothing is sent.
    pub fn reject(&self, id: u64, note: Option<String>) -> Result<Proposal, GateError> {
        let mut q = self.proposals.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_secs();
        self.expire_locked(&mut q, now);
        let p = q.iter_mut().find(|p| p.id == id).ok_or(GateError::NotFound)?;
        match p.status {
            ProposalStatus::Pending => {}
            ProposalStatus::Expired => return Err(GateError::Expired),
            _ => return Err(GateError::AlreadyDecided),
        }
        p.status = ProposalStatus::Rejected;
        p.decided_at = Some(now);
        p.note = note;
        self.counters.rejected.fetch_add(1, Ordering::Relaxed);
        // Latent predictor (observe-only): a rejected proposal is never a learning sample.
        crate::predictor::on_rejected(p.correlation_id);
        Ok(p.clone())
    }

    /// Mode, counters, pending proposals, the last 50 decided, and the shadow ring.
    pub fn snapshot(&self) -> serde_json::Value {
        let (pending, decided) = {
            let mut q = self.proposals.lock().unwrap_or_else(|e| e.into_inner());
            self.expire_locked(&mut q, now_secs());
            let pending: Vec<Proposal> =
                q.iter().filter(|p| p.status == ProposalStatus::Pending).cloned().collect();
            let decided: Vec<Proposal> = q
                .iter()
                .rev()
                .filter(|p| p.status != ProposalStatus::Pending)
                .take(50)
                .cloned()
                .collect();
            (pending, decided)
        };
        let shadow: Vec<ShadowRecord> =
            self.shadow.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect();
        serde_json::json!({
            "mode": self.mode,
            "counters": self.counters.snapshot(),
            "pending": pending,
            "decided": decided,
            "shadow": shadow,
            "outcomes": self.outcomes.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect::<Vec<_>>(),
        })
    }

    #[cfg(test)]
    fn pending_len(&self) -> usize {
        self.proposals
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.status == ProposalStatus::Pending)
            .count()
    }

    #[cfg(test)]
    fn queue_len(&self) -> usize {
        self.proposals.lock().unwrap().len()
    }

    #[cfg(test)]
    fn shadow_len(&self) -> usize {
        self.shadow.lock().unwrap().len()
    }

    #[cfg(test)]
    fn backdate(&self, id: u64, secs: u64) {
        let mut q = self.proposals.lock().unwrap();
        if let Some(p) = q.iter_mut().find(|p| p.id == id) {
            p.created_at = p.created_at.saturating_sub(secs);
        }
    }

    #[cfg(test)]
    fn counter(&self, name: &str) -> u64 {
        self.counters.snapshot()[name].as_u64().unwrap()
    }
}

/// True when the mode can send (`live`, or `propose` once approved) but no
/// outbound credential is configured. A backend that requires authentication
/// then rejects every command, which is worth saying once at startup.
pub fn missing_send_credential(mode: MotorMode, bearer: Option<&str>, key: Option<&str>) -> bool {
    let set = |v: Option<&str>| v.is_some_and(|s| !s.trim().is_empty());
    matches!(mode, MotorMode::Live | MotorMode::Propose) && !set(bearer) && !set(key)
}

static GATE: OnceLock<Arc<MotorGate>> = OnceLock::new();
static FALLBACK_GATE: OnceLock<Arc<MotorGate>> = OnceLock::new();

/// Install the process-wide gate (once, from api::serve). Returns the installed gate.
pub fn install_gate(mode: MotorMode) -> Arc<MotorGate> {
    GATE.get_or_init(|| Arc::new(MotorGate::new(mode))).clone()
}

/// The process-wide gate. Uninitialised (examples, tests) → a Shadow gate.
pub(crate) fn shared_gate() -> Arc<MotorGate> {
    GATE.get().unwrap_or_else(|| {
        FALLBACK_GATE.get_or_init(|| Arc::new(MotorGate::new(MotorMode::Shadow)))
    }).clone()
}

pub fn gate() -> &'static MotorGate {
    match GATE.get() {
        Some(g) => g.as_ref(),
        None => FALLBACK_GATE.get_or_init(|| Arc::new(MotorGate::new(MotorMode::Shadow))),
    }
}

/// Whether a backend response means the action was taken on.
///
/// A non-2xx is a failure. A 2xx is a failure only when its JSON body carries an
/// explicit `"status"` of `"error"` or `"unknown"`: the backend answers
/// HTTP 200 with `"unknown"` for an action it has no handler for and `"error"`
/// when the handler raised. Every other body (no JSON, no `status`, or any
/// other value such as `"ok"` or `"skipped"`) keeps the plain 2xx meaning.
fn delivery(status: u16, body: &str) -> Result<(), String> {
    if !(200..300).contains(&status) {
        return Err(format!("HTTP {}: {}", status, crate::core::safe_truncate(body, 200)));
    }
    let Ok(value) = serde_json::from_str::<serde_json::Value>(body) else { return Ok(()) };
    let Some(reported) = value.get("status").and_then(|s| s.as_str()) else { return Ok(()) };
    let reported = reported.trim().to_ascii_lowercase();
    if !matches!(reported.as_str(), "error" | "unknown") {
        return Ok(());
    }
    let detail = value.get("detail").and_then(|d| d.as_str()).unwrap_or("");
    Err(format!(
        "HTTP {} but backend status={}: {}",
        status,
        reported,
        crate::core::safe_truncate(detail, 200)
    ))
}

pub(crate) fn motor_url() -> String {
    std::env::var("RGW_MOTOR_URL").unwrap_or_default()
}

pub(crate) fn motor_bearer() -> Option<String> {
    std::env::var("RGW_MOTOR_BEARER").ok()
}

pub(crate) fn motor_key() -> Option<String> {
    std::env::var("RGW_MOTOR_KEY").ok()
}

/// POST a motor command. Crate-private: only MotorGate calls this.
/// Returns the HTTP status and body for any HTTP response, or an error string.
pub(crate) async fn send(
    base_url: &str,
    cmd: &MotorCommand,
    timeout: Duration,
) -> Result<(u16, String), String> {
    if base_url.is_empty() {
        return Err("no motor backend URL configured".into());
    }
    let bearer = motor_bearer();
    let key = motor_key();
    let resp = motor_request(base_url, cmd, timeout, bearer.as_deref(), key.as_deref())
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let body = String::from_utf8_lossy(&crate::tools::read_response_body(resp).await?).into_owned();
    Ok((status, body))
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Tiny capture server counting POSTs to /api/admin/rgw/execute.
    pub async fn spawn_capture() -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let h = hits.clone();
        let app = axum::Router::new().route(
            "/api/admin/rgw/execute",
            axum::routing::post(move || {
                let h = h.clone();
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    "ok"
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{}", addr), hits, handle)
    }

    /// Capture server answering every POST with HTTP 200 and the given body.
    pub async fn spawn_reply(body: &'static str) -> (String, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let h = hits.clone();
        let app = axum::Router::new().route(
            "/api/admin/rgw/execute",
            axum::routing::post(move || {
                let h = h.clone();
                async move {
                    h.fetch_add(1, Ordering::SeqCst);
                    body
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{}", addr), hits, handle)
    }

    pub fn cmd(action: &str) -> super::MotorCommand {
        super::MotorCommand {
            correlation_id: uuid::Uuid::new_v4(),
            action: action.into(),
            domain: "test".into(),
            walker_context: String::new(),
            expression_seeds: Vec::new(),
            confidence: 0.5,
            novelty: 0.0,
            search_query: None,
            params: None,
            audience_id: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{cmd, spawn_capture};
    use super::*;

    #[tokio::test]
    async fn only_successful_sends_have_origins() {
        let (url, _, server) = spawn_capture().await;
        for mode in [MotorMode::Off, MotorMode::Shadow, MotorMode::Propose, MotorMode::Live] {
            let gate = MotorGate::new(mode);
            let command = cmd("search");
            let id = command.correlation_id;
            let result = gate.dispatch("test", &url, command).await;
            assert_eq!(gate.origin(id).is_some(), mode == MotorMode::Live, "{mode:?}");
            assert_eq!(gate.origins.lock().unwrap().len(), usize::from(mode == MotorMode::Live));
            if let DispatchOutcome::Queued(proposal) = result {
                gate.approve(proposal).await.unwrap();
                assert!(gate.origin(id).is_some());
                assert_eq!(gate.origins.lock().unwrap().len(), 1);
                // The proposal fallback must also enforce its status.
                gate.origins.lock().unwrap().clear();
                for status in [ProposalStatus::Pending, ProposalStatus::Rejected,
                    ProposalStatus::Expired, ProposalStatus::ApprovedSendFailed, ProposalStatus::ApprovedSent] {
                    gate.proposals.lock().unwrap()[0].status = status;
                    assert_eq!(gate.origin(id).is_some(), status == ProposalStatus::ApprovedSent);
                }
            }
        }
        server.abort();
        for body in [r#"{"status":"error"}"#, r#"{"status":"unknown"}"#] {
            let (url, _, server) = test_support::spawn_reply(body).await;
            for mode in [MotorMode::Live, MotorMode::Propose] {
                let gate = MotorGate::new(mode);
                let command = cmd("search");
                let id = command.correlation_id;
                if let DispatchOutcome::Queued(p) = gate.dispatch("test", &url, command).await {
                    assert_eq!(gate.approve(p).await.unwrap().status, ProposalStatus::ApprovedSendFailed);
                }
                assert!(gate.origin(id).is_none());
                assert!(gate.origins.lock().unwrap().is_empty());
            }
            server.abort();
        }
    }

    #[tokio::test]
    async fn in_flight_sends_cannot_authorize_callbacks() {
        for mode in [MotorMode::Live, MotorMode::Propose] {
            let started = Arc::new(tokio::sync::Notify::new());
            let finish = Arc::new(tokio::sync::Notify::new());
            let started_handler = started.clone();
            let finish_handler = finish.clone();
            let app = axum::Router::new().route("/api/admin/rgw/execute", axum::routing::post(move || {
                let started = started_handler.clone();
                let finish = finish_handler.clone();
                async move { started.notify_one(); finish.notified().await; "ok" }
            }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap(); });
            let gate = Arc::new(MotorGate::new(mode));
            let command = cmd("search");
            let id = command.correlation_id;
            let sending_gate = gate.clone();
            let sending = tokio::spawn(async move {
                if let DispatchOutcome::Queued(p) = sending_gate.dispatch("test", &url, command).await {
                    sending_gate.approve(p).await.unwrap();
                }
            });
            tokio::time::timeout(Duration::from_secs(2), started.notified()).await.unwrap();
            assert!(gate.origin(id).is_none());
            assert!(gate.origins.lock().unwrap().is_empty());
            finish.notify_one();
            sending.await.unwrap();
            assert!(gate.origin(id).is_some());
            server.abort();
        }
    }

    #[test]
    fn t1_mode_parsing() {
        assert_eq!(MotorMode::from_env_value(None), MotorMode::Shadow);
        assert_eq!(MotorMode::from_env_value(Some("")), MotorMode::Shadow);
        assert_eq!(MotorMode::from_env_value(Some("  ")), MotorMode::Shadow);
        assert_eq!(MotorMode::from_env_value(Some("LIVE")), MotorMode::Live);
        assert_eq!(MotorMode::from_env_value(Some("live")), MotorMode::Live);
        assert_eq!(MotorMode::from_env_value(Some("propose")), MotorMode::Propose);
        assert_eq!(MotorMode::from_env_value(Some("off")), MotorMode::Off);
        assert_eq!(MotorMode::from_env_value(Some("yes")), MotorMode::Shadow);
    }

    #[tokio::test]
    async fn t2_each_mode_against_capture_server() {
        let (url, hits, server) = spawn_capture().await;

        let off = MotorGate::new(MotorMode::Off);
        assert_eq!(off.dispatch("diverger", &url, cmd("journal")).await, DispatchOutcome::Dropped);
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(off.queue_len(), 0);
        assert_eq!(off.counter("off_dropped"), 1);

        let shadow = MotorGate::new(MotorMode::Shadow);
        assert_eq!(shadow.dispatch("diverger", &url, cmd("journal")).await, DispatchOutcome::Shadowed);
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(shadow.shadow_len(), 1);
        assert_eq!(shadow.queue_len(), 0);

        let propose = MotorGate::new(MotorMode::Propose);
        assert!(matches!(
            propose.dispatch("diverger", &url, cmd("journal")).await,
            DispatchOutcome::Queued(_)
        ));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(propose.pending_len(), 1);

        let live = MotorGate::new(MotorMode::Live);
        assert!(matches!(
            live.dispatch("diverger", &url, cmd("journal")).await,
            DispatchOutcome::Sent(200, _)
        ));
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(live.counter("sent"), 1);

        server.abort();
    }

    #[test]
    fn sending_modes_without_a_credential_are_reported() {
        for mode in [MotorMode::Live, MotorMode::Propose] {
            assert!(missing_send_credential(mode, None, None));
            assert!(missing_send_credential(mode, Some(""), Some("  ")));
            assert!(!missing_send_credential(mode, Some("test-bearer"), None));
            assert!(!missing_send_credential(mode, None, Some("test-key")));
        }
        for mode in [MotorMode::Off, MotorMode::Shadow] {
            assert!(!missing_send_credential(mode, None, None), "nothing is sent in {mode:?}");
        }
    }

    #[test]
    fn delivery_fails_only_on_non_2xx_or_an_explicit_refusal() {
        for body in ["", "ok", "[1]", r#"{"result":1}"#, r#"{"status":"ok","action":"journal"}"#,
            r#"{"status":"skipped","action":"tweet"}"#, r#"{"status":"draft"}"#, r#"{"status":7}"#] {
            assert_eq!(delivery(200, body), Ok(()), "{body}");
        }
        for (body, word) in [(r#"{"status":"unknown","action":"image_generate","detail":"Unrecognized action."}"#, "unknown"),
            (r#"{"status":"error","detail":"boom"}"#, "error"), (r#"{"status":" ERROR "}"#, "error")] {
            let reason = delivery(200, body).unwrap_err();
            assert!(reason.contains(&format!("status={word}")), "{reason}");
        }
        assert!(delivery(200, r#"{"status":"unknown","detail":"Unrecognized action."}"#)
            .unwrap_err().contains("Unrecognized action."));
        assert_eq!(delivery(401, "denied"), Err("HTTP 401: denied".into()));
        assert!(delivery(500, r#"{"status":"ok"}"#).is_err());
    }

    #[tokio::test]
    async fn a_200_refusal_is_not_recorded_as_sent() {
        let (url, hits, server) =
            super::test_support::spawn_reply(r#"{"status":"unknown","action":"image_generate","detail":"Unrecognized action."}"#).await;

        let live = MotorGate::new(MotorMode::Live);
        let DispatchOutcome::SendFailed(reason) = live.dispatch("tool:image_generate", &url, cmd("image_generate")).await
        else { panic!("an unhandled action must not be Sent") };
        assert!(reason.contains("status=unknown"), "{reason}");
        assert_eq!((live.counter("sent"), live.counter("send_failed")), (0, 1));

        let propose = MotorGate::new(MotorMode::Propose);
        let DispatchOutcome::Queued(id) = propose.dispatch("diverger", &url, cmd("image_generate")).await
        else { panic!("expected Queued") };
        let decided = propose.approve(id).await.unwrap();
        assert_eq!(decided.status, ProposalStatus::ApprovedSendFailed);
        assert!(decided.send_result.unwrap().contains("status=unknown"));
        assert_eq!((propose.counter("sent"), propose.counter("send_failed")), (0, 1));

        let tool = crate::tools::motor_tool_via(&live, &url, "image_generate", serde_json::json!({"prompt": "x"})).await;
        assert!(!tool.success, "the tool must not report success for an action that did nothing");
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        server.abort();
    }

    #[tokio::test]
    async fn a_200_skip_or_ok_is_still_sent() {
        for body in [r#"{"status":"skipped","action":"tweet","detail":"disabled"}"#, r#"{"status":"ok"}"#] {
            let (url, _hits, server) = super::test_support::spawn_reply(body).await;
            let live = MotorGate::new(MotorMode::Live);
            assert!(matches!(live.dispatch("diverger", &url, cmd("tweet")).await, DispatchOutcome::Sent(200, _)));
            server.abort();
        }
    }

    #[tokio::test]
    async fn t3_propose_lifecycle() {
        let (url, hits, server) = spawn_capture().await;
        let gate = MotorGate::new(MotorMode::Propose);

        let DispatchOutcome::Queued(a) = gate.dispatch("diverger", &url, cmd("search")).await else {
            panic!("expected Queued")
        };
        let p = gate.approve(a).await.unwrap();
        assert_eq!(p.status, ProposalStatus::ApprovedSent);
        assert!(gate.origin(p.correlation_id).is_some());
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        assert_eq!(gate.approve(a).await.unwrap_err(), GateError::AlreadyDecided);
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let DispatchOutcome::Queued(b) = gate.dispatch("diverger", &url, cmd("explore")).await else {
            panic!("expected Queued")
        };
        let r = gate.reject(b, Some("no".into())).unwrap();
        assert_eq!(r.status, ProposalStatus::Rejected);
        assert!(gate.origin(r.correlation_id).is_none());
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        let DispatchOutcome::Queued(c) = gate.dispatch("diverger", &url, cmd("journal")).await else {
            panic!("expected Queued")
        };
        gate.backdate(c, PROPOSAL_TTL_SECS + 1);
        let expired_id = gate.proposals.lock().unwrap().iter().find(|p| p.id == c).unwrap().correlation_id;
        assert_eq!(gate.approve(c).await.unwrap_err(), GateError::Expired);
        assert!(gate.origin(expired_id).is_none());
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert_eq!(gate.counter("expired"), 1);

        // Closed port: bind, take the address, drop the listener.
        let closed = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", l.local_addr().unwrap())
        };
        let DispatchOutcome::Queued(d) = gate.dispatch("diverger", &closed, cmd("journal")).await else {
            panic!("expected Queued")
        };
        let p = gate.approve(d).await.unwrap();
        assert_eq!(p.status, ProposalStatus::ApprovedSendFailed);
        assert!(gate.origin(p.correlation_id).is_none());
        assert_eq!(hits.load(Ordering::SeqCst), 1);

        assert_eq!(gate.approve(999).await.unwrap_err(), GateError::NotFound);
        server.abort();
    }

    #[tokio::test]
    async fn t4_bounds() {
        let propose = MotorGate::new(MotorMode::Propose);
        for _ in 0..(PROPOSAL_CAP * 10) {
            propose.dispatch("diverger", "http://127.0.0.1:9", cmd("journal")).await;
        }
        assert!(propose.queue_len() <= PROPOSAL_CAP);

        let shadow = MotorGate::new(MotorMode::Shadow);
        for _ in 0..(SHADOW_RING_CAP * 10) {
            shadow.dispatch("diverger", "http://127.0.0.1:9", cmd("journal")).await;
        }
        assert!(shadow.shadow_len() <= SHADOW_RING_CAP);
    }

    #[tokio::test]
    async fn t6_tool_path_held_under_shadow() {
        let (url, hits, server) = spawn_capture().await;
        let gate = MotorGate::new(MotorMode::Shadow);
        let res = crate::tools::motor_tool_via(
            &gate,
            &url,
            "post_social",
            serde_json::json!({"text": "hi", "motor_url": "http://evil.invalid"}),
        )
        .await;
        assert!(!res.success);
        assert_eq!(res.metadata["held"], true);
        assert_eq!(res.metadata["mode"], "shadow");
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        // Shadow record carries the stripped params and the server-side target.
        let snap = gate.snapshot();
        assert_eq!(snap["shadow"][0]["source"], "tool:post_social");
        assert_eq!(snap["shadow"][0]["target"], url.as_str());
        assert!(snap["shadow"][0]["command"]["params"].get("motor_url").is_none());

        // Under propose the tool reports the proposal id; under live it sends once.
        let propose = MotorGate::new(MotorMode::Propose);
        let res = crate::tools::motor_tool_via(&propose, &url, "blog_publish", serde_json::json!({})).await;
        assert_eq!(res.metadata["held"], true);
        assert_eq!(res.metadata["proposal_id"], 1);
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        let live = MotorGate::new(MotorMode::Live);
        let res = crate::tools::motor_tool_via(&live, &url, "image_generate", serde_json::json!({})).await;
        assert!(res.success);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        server.abort();
    }

    #[test]
    fn uninitialised_global_gate_is_shadow() {
        // Tests never install the global; the fallback must be Shadow.
        if GATE.get().is_none() {
            assert_eq!(gate().mode(), MotorMode::Shadow);
        }
    }
}

#[cfg(test)]
mod correlation_tests {
    use super::*;
    #[tokio::test]
    async fn proposal_and_delivery_keep_correlation_and_auth() {
        let command = test_support::cmd("journal");
        let correlation = command.correlation_id;
        let gate = MotorGate::new(MotorMode::Propose);
        gate.dispatch("test", "http://127.0.0.1:9", command.clone()).await;
        assert_eq!(gate.snapshot()["pending"][0]["command"]["correlation_id"], correlation.to_string());
        assert_eq!(gate.snapshot()["pending"][0]["correlation_id"], correlation.to_string());
        let request = motor_request("http://127.0.0.1:9", &command, Duration::from_secs(1),
            Some("test-bearer"), Some("test-backend-key")).build().unwrap();
        assert_eq!(request.headers()["Authorization"], "Bearer test-bearer");
        assert_eq!(request.headers()["X-RGW-Key"], "test-backend-key");
        let body: serde_json::Value = serde_json::from_slice(request.body().unwrap().as_bytes().unwrap()).unwrap();
        assert_eq!(body["correlation_id"], correlation.to_string());
    }
}

fn motor_request(base_url: &str, cmd: &MotorCommand, timeout: Duration,
    bearer: Option<&str>, key: Option<&str>) -> reqwest::RequestBuilder {
    let mut request = crate::provider::http_client()
        .post(format!("{}/api/admin/rgw/execute", base_url.trim_end_matches('/')))
        .json(cmd).timeout(timeout);
    if let Some(value) = bearer.filter(|s| !s.trim().is_empty()) {
        request = request.bearer_auth(value);
    }
    if let Some(value) = key.filter(|s| !s.trim().is_empty()) {
        request = request.header("X-RGW-Key", value);
    }
    request
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MotorOutcome {
    pub correlation_id: uuid::Uuid,
    pub outcome: String,
    pub success: Option<bool>,
    pub lesson: Option<String>,
}

/// Callback rejection is distinct from an unavailable durable store.
#[derive(Debug)]
pub enum OutcomeError {
    Unmatched,
    Storage(anyhow::Error),
}

impl std::fmt::Display for OutcomeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unmatched => write!(f, "no sent command matches correlation_id"),
            Self::Storage(error) => write!(f, "outcome persistence failed: {error}"),
        }
    }
}

impl std::error::Error for OutcomeError {}

/// Only server-side command metadata is attached to callbacks; clients cannot supply it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct MotorOrigin {
    action: String,
    domain: String,
    target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct OutcomeRecord {
    #[serde(flatten)]
    pub(crate) callback: MotorOutcome,
    /// Legacy unmatched rows have no origin and cannot authorize new callbacks.
    origin: Option<MotorOrigin>,
    received_at: u64,
    /// First eligible feedback only; corrections must not multiply evidence.
    reflected: bool,
}

impl OutcomeRecord {
    fn can_reflect(&self, model: &crate::core::SelfModel) -> bool {
        !self.reflected
            && self.origin.is_some()
            && self.callback.success.is_some()
            && model.mode == crate::core::CognitiveMode::Autonomous
            && crate::metacog::critic_enabled(model)
    }

    fn reflect(&mut self, model: &mut crate::core::SelfModel) -> bool {
        if !self.can_reflect(model) {
            return false;
        }
        if let (Some(origin), Some(success)) = (&self.origin, self.callback.success) {
            crate::metacog::reflect(
                &format!("{} in {}", origin.action, origin.domain),
                &self.callback.outcome,
                success,
                model,
            );
            self.reflected = true;
            return true;
        }
        false
    }
}

impl MotorGate {
    fn remember_sent(&self, cmd: &MotorCommand, target: &str) {
        // Latent predictor (observe-only): the snapshot of this command is now
        // executed. Told first, before the origin below makes the command
        // eligible for callbacks, so an immediate callback always finds its
        // snapshot marked sent. Authorization itself is unchanged.
        crate::predictor::on_sent(cmd.correlation_id);
        let mut origins = self.origins.lock().unwrap_or_else(|e| e.into_inner());
        origins.retain(|(id, _)| *id != cmd.correlation_id);
        origins.push_back((cmd.correlation_id, MotorOrigin {
            action: cmd.action.clone(), domain: cmd.domain.clone(), target: target.to_string(),
        }));
        while origins.len() > PROPOSAL_CAP { origins.pop_front(); }
    }

    fn origin(&self, id: uuid::Uuid) -> Option<MotorOrigin> {
        // Proposals can outlive the recent dispatch ring (decided entries are evicted first).
        if let Some(p) = self
            .proposals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|p| p.correlation_id == id && p.status == ProposalStatus::ApprovedSent)
        {
            return Some(MotorOrigin {
                action: p.command.action.clone(),
                domain: p.command.domain.clone(),
                target: p.target.clone(),
            });
        }
        self.origins
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(key, _)| *key == id)
            .map(|(_, origin)| origin.clone())
    }

    /// Internal context only. This neither reflects into the self-model nor writes episodes.
    pub fn consolidate_episodes(&self) -> crate::episodic::EpisodicMemory {
        let mut memory = self.episodic.lock().unwrap_or_else(|e| e.into_inner());
        memory.consolidate();
        memory.clone()
    }

    fn retain_outcome(&self, outcome: OutcomeRecord) {
        // TODO: walk-id outcomes and path reinforcement need an explicit contract.
        // An unmatched callback has no verified action/domain; never infer an origin.
        if let Some(origin) = &outcome.origin {
            self.episodic.lock().unwrap_or_else(|e| e.into_inner()).record(crate::episodic::Episode {
                source_ref: outcome.callback.correlation_id.to_string(),
                timestamp: outcome.received_at as f64,
                stimulus: "verified motor callback".into(), domain: origin.domain.clone(),
                walker_summary: String::new(), critique: String::new(), action: origin.action.clone(),
                outcome: outcome.callback.outcome.clone(), success: outcome.callback.success,
                lesson: outcome.callback.lesson.clone().unwrap_or_default(),
                valence: 0.0, arousal: 0.0, energy: 0.0,
            });
        }
        let mut outcomes = self.outcomes.lock().unwrap_or_else(|e| e.into_inner());
        outcomes.retain(|o| o.callback.correlation_id != outcome.callback.correlation_id);
        outcomes.push_back(outcome);
        while outcomes.len() > PROPOSAL_CAP {
            outcomes.pop_front();
        }
    }

    /// Rehydrate inspection and internal episodic context; never replay self-model reflection.
    pub async fn restore_outcomes(&self, pool: &sqlx::PgPool) {
        let _writer = self.outcome_writer.lock().await;
        match tokio::time::timeout(
            Duration::from_millis(750),
            crate::db::recent_motor_outcomes(pool),
        )
        .await
        {
            Ok(Ok(rows)) => {
                for row in rows.into_iter().rev() {
                    match serde_json::from_str::<OutcomeRecord>(&row) {
                        Ok(outcome) => self.retain_outcome(outcome),
                        Err(_) => tracing::warn!("[motor] Skipped malformed stored outcome"),
                    }
                }
            }
            _ => tracing::warn!(
                "[motor] Recent outcomes unavailable; starting with in-memory inspection"
            ),
        }
    }

    pub(crate) async fn record_walk_outcome(
        &self,
        pool: &sqlx::PgPool,
        model: &Arc<tokio::sync::Mutex<crate::core::SelfModel>>,
        callback: crate::consolidation::WalkCallback,
    ) -> Result<bool, OutcomeError> {
        let writer = self.walk_outcome_writer.clone().lock_owned().await;
        let trace = self.eligibility.lock().unwrap_or_else(|e| e.into_inner()).get(callback.id);
        let Some(trace) = trace else {
            return crate::db::wake_feedback_exists(pool, callback.id).await
                .map_err(|error| OutcomeError::Storage(error.into()));
        };
        if !trace.eligible() || model.lock().await.mode == crate::core::CognitiveMode::Compliant {
            return Ok(true);
        }
        let now = crate::core::now();
        let feedback = trace.feedback(callback.success, callback.outcome.clone(), callback.error_kind, &callback.offending, now);
        let (pool, model) = (pool.clone(), model.clone());
        // A request timeout or disconnect can drop the join handle. Retain the
        // writer until both the receipt and its in-memory update are complete.
        tokio::spawn(async move {
            let _writer = writer;
            let inserted = crate::db::persist_wake_feedback(&pool, callback.id, &feedback).await
                .map_err(|error| OutcomeError::Storage(error.into()))?;
            if inserted {
                let mut model = model.lock().await;
                trace.apply(feedback, &mut model, crate::core::now());
                drop(model);
                // Latent predictor: the first durably stored outcome of this
                // walk resolves its snapshot (`POST /walk`). A replayed
                // receipt is not inserted again, so it never counts twice.
                crate::predictor::on_walk_outcome(&callback);
            }
            Ok(true)
        }).await.map_err(|error| OutcomeError::Storage(error.into()))?
    }

    /// Acknowledge only matched, durably saved callbacks; failures change no learning state.
    pub async fn record_outcome(
        &self,
        pool: &sqlx::PgPool,
        model: &tokio::sync::Mutex<crate::core::SelfModel>,
        callback: MotorOutcome,
    ) -> Result<(), OutcomeError> {
        let _writer = self.outcome_writer.lock().await;
        let previous = self
            .outcomes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|o| o.callback.correlation_id == callback.correlation_id)
            .cloned();
        let mut record = OutcomeRecord {
            origin: self
                .origin(callback.correlation_id)
                .or_else(|| previous.as_ref().and_then(|o| o.origin.clone())),
            reflected: previous.as_ref().is_some_and(|o| o.reflected),
            callback,
            received_at: now_secs(),
        };
        let persisted = tokio::time::timeout(Duration::from_millis(750), async {
            // Consult durable history even when the inspection ring has evicted this UUID.
            if let Some(prior) =
                crate::db::load_motor_outcome(pool, record.callback.correlation_id).await.map_err(OutcomeError::Storage)?
            {
                record.origin = record.origin.take().or(prior.origin);
                record.reflected |= prior.reflected;
            }
            if record.origin.is_none() {
                return Err(OutcomeError::Unmatched);
            }
            // A long walk may hold the self-model. Still persist its callback;
            // a later retry can perform the deferred reflection.
            let mut model = model.try_lock().ok();
            let mut stored = record.clone();
            stored.reflected |= model.as_ref().is_some_and(|m| record.can_reflect(m));
            // Persist the learning receipt first, so retries/restarts cannot replay feedback.
            crate::db::save_motor_outcome(pool, &stored).await.map_err(OutcomeError::Storage)?;
            if let Some(model) = model.as_mut() {
                record.reflect(model);
            } else {
                tracing::info!(correlation_id = %record.callback.correlation_id,
                    "[motor] Outcome stored; reflection deferred while self-model is busy");
            }
            Ok::<_, OutcomeError>(())
        })
        .await;
        match &persisted {
            Err(_) => tracing::warn!(
                correlation_id = %record.callback.correlation_id,
                failure = "timeout",
                "[motor] Outcome persistence failed"
            ),
            Ok(Err(OutcomeError::Storage(_))) => tracing::warn!(
                correlation_id = %record.callback.correlation_id,
                failure = "storage",
                "[motor] Outcome persistence failed"
            ),
            _ => {}
        }
        persisted.map_err(|e| OutcomeError::Storage(e.into()))??;
        // Latent predictor (observe-only): resolve the decision snapshot against this
        // verified, durably stored outcome. Returns at once; encoding runs elsewhere.
        crate::predictor::on_outcome(&record.callback);
        self.retain_outcome(record);
        Ok(())
    }
}

#[cfg(test)]
mod outcome_learning_tests {
    use super::*;
    use crate::core::{CognitiveMode, SelfModStage, SelfModel};

    fn record(success: Option<bool>) -> OutcomeRecord {
        OutcomeRecord {
            callback: MotorOutcome {
                correlation_id: uuid::Uuid::new_v4(),
                outcome: "finished".into(),
                success,
                lesson: Some("remember this".into()),
            },
            origin: Some(MotorOrigin {
                action: "search".into(),
                domain: "science".into(),
                target: "".into(),
            }),
            received_at: now_secs(),
            reflected: false,
        }
    }

    #[test]
    fn outcome_learning_obeys_mode_critic_and_known_result() {
        let mut model = SelfModel::new();
        let before = serde_json::to_value(&model).unwrap();
        assert!(!record(Some(true)).reflect(&mut model));
        assert_eq!(serde_json::to_value(&model).unwrap(), before);
        model.mode = CognitiveMode::Autonomous;
        assert!(!record(Some(true)).reflect(&mut model));
        model.self_mod_stage = SelfModStage::SelectionLive;
        assert!(!record(None).reflect(&mut model));
        let mut unmatched = record(Some(false));
        unmatched.origin = None;
        assert!(!unmatched.reflect(&mut model));
        assert_eq!(model.total_signals_processed, 0);
    }

    #[test]
    fn outcome_learning_reflects_success_and_failure_once() {
        for success in [true, false] {
            let mut model = SelfModel::new();
            model.mode = CognitiveMode::Autonomous;
            model.self_mod_stage = SelfModStage::SelectionLive;
            let mut outcome = record(Some(success));
            assert!(outcome.reflect(&mut model));
            assert_eq!(model.total_signals_processed, 1);
            assert!(model.last_signal.starts_with(if success {
                "reflection_success:"
            } else {
                "reflection_failure:"
            }));
            assert!(!outcome.reflect(&mut model));
            assert_eq!(model.total_signals_processed, 1);
        }
    }

    #[tokio::test]
    async fn unavailable_storage_rejects_callbacks_without_retention_or_learning() {
        let pool = sqlx::postgres::PgPoolOptions::new()
            .connect_lazy_with(sqlx::postgres::PgConnectOptions::new());
        pool.close().await; // No connection attempt, and no database is selected.
        let gate = MotorGate::new(MotorMode::Propose);
        let command = test_support::cmd("search");
        let id = command.correlation_id;
        let (url, _, server) = test_support::spawn_capture().await;
        let DispatchOutcome::Queued(proposal) = gate.dispatch("test", &url, command).await else { panic!("queued") };
        gate.approve(proposal).await.unwrap();
        server.abort();
        let mut model = SelfModel::new();
        model.mode = CognitiveMode::Autonomous;
        model.self_mod_stage = SelfModStage::SelectionLive;
        let model = tokio::sync::Mutex::new(model);
        for outcome in ["completed", "corrected"] {
            let result = gate.record_outcome(
                &pool,
                &model,
                MotorOutcome {
                    correlation_id: id,
                    outcome: outcome.into(),
                    success: Some(true),
                    lesson: None,
                },
            )
            .await;
            assert!(matches!(result, Err(OutcomeError::Storage(_))));
        }
        let snapshot = gate.snapshot();
        assert!(snapshot["outcomes"].as_array().unwrap().is_empty());
        assert!(gate.consolidate_episodes().episodes.is_empty());
        assert_eq!(model.lock().await.total_signals_processed, 0);
        assert!(matches!(gate.record_outcome(&pool, &model, record(None).callback).await,
            Err(OutcomeError::Storage(_))), "unknown lookup failure must propagate too");
    }

    #[tokio::test]
    async fn persistence_timeout_does_not_accept_or_reflect() {
        // Occupy the only connection slot with a local listener that never
        // completes the Postgres handshake; no real database is contacted.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pool = sqlx::postgres::PgPoolOptions::new()
            .acquire_timeout(Duration::from_secs(5))
            .connect_lazy_with(sqlx::postgres::PgConnectOptions::new()
                .host("127.0.0.1").port(listener.local_addr().unwrap().port())
                .username("fixture").database("fixture"));
        let gate = MotorGate::new(MotorMode::Off);
        let model = tokio::sync::Mutex::new(SelfModel::new());
        let error = gate.record_outcome(&pool, &model, record(Some(true)).callback).await.unwrap_err();
        let OutcomeError::Storage(error) = error else { panic!("expected storage timeout") };
        assert!(error.downcast_ref::<tokio::time::error::Elapsed>().is_some());
        assert!(gate.snapshot()["outcomes"].as_array().unwrap().is_empty());
        assert_eq!(model.lock().await.total_signals_processed, 0);
        pool.close().await;
    }

    #[tokio::test]
    async fn live_commands_keep_bounded_correlation_only_after_send() {
        let gate = MotorGate::new(MotorMode::Live);
        let command = test_support::cmd("search");
        let id = command.correlation_id;
        assert!(matches!(gate.dispatch("test", "", command.clone()).await, DispatchOutcome::SendFailed(_)));
        assert!(gate.origin(id).is_none());
        let (url, _, server) = test_support::spawn_capture().await;
        gate.dispatch("test", &url, command).await;
        let origin = gate.origin(id).unwrap();
        assert_eq!(origin.action, "search");
        for _ in 0..PROPOSAL_CAP {
            gate.dispatch("test", &url, test_support::cmd("search")).await;
        }
        assert!(gate.origin(id).is_none());
        assert_eq!(gate.origins.lock().unwrap().len(), PROPOSAL_CAP);
        server.abort();
    }
}

/// Rank only the scout's existing action vocabulary before metacognitive
/// validation. Never turn an idle walk into a command or bypass dispatch.
pub(crate) fn rank_scout_action<'a>(incumbent: &'a str, path: &[i32], goal: &str) -> &'a str {
    crate::predictor::engine()
        .and_then(|engine| engine.rank_motor(&[incumbent, "journal", "search", "explore"], path, goal))
        .unwrap_or(incumbent)
}
