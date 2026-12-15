//! The predictor's call sites around the motor gate. No database needed.
//!
//! One test owns the process-wide engine. It runs every gate mode with nothing
//! installed (`RGW_JEPA_MODE=off`), installs `observe`, repeats the same steps
//! and requires the gate to have behaved identically.

use rgw::motor::{DispatchOutcome, MotorCommand, MotorGate, MotorMode, MotorOutcome, ProposalStatus};
use rgw::predictor::{self, JepaMode, Model, TransitionStatus};
use std::sync::Arc;
use uuid::Uuid;

const DIM: usize = 64;
/// A walk over the first chain of the synthetic graph.
const PATH: [i32; 3] = [1, 2, 3];

// An isolated fake execution backend; never contact a running service.
async fn backend() -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new().route("/api/admin/rgw/execute", axum::routing::post(|| async { "ok" }));
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (url, task)
}

fn command(action: &str) -> MotorCommand {
    MotorCommand {
        correlation_id: Uuid::new_v4(),
        action: action.into(),
        domain: "alpha".into(),
        walker_context: "wiring test".into(),
        expression_seeds: vec![],
        confidence: 0.6,
        novelty: 0.2,
        search_query: None,
        params: None,
        audience_id: None,
    }
}

/// Exactly what the diverger does around a motor decision.
async fn decide(gate: &MotorGate, url: &str, action: &str) -> (Uuid, DispatchOutcome) {
    predictor::on_walk(&PATH);
    let cmd = command(action);
    let id = cmd.correlation_id;
    let pending = predictor::capture(&cmd, &PATH, [0.1, 0.5, 0.9], Some("gamma"));
    let outcome = gate.dispatch("diverger", url, cmd).await;
    predictor::on_dispatch(pending, &outcome);
    (id, outcome)
}

fn kind(outcome: &DispatchOutcome) -> &'static str {
    match outcome {
        DispatchOutcome::Dropped => "dropped",
        DispatchOutcome::Shadowed => "shadowed",
        DispatchOutcome::Queued(_) => "queued",
        DispatchOutcome::Sent(..) => "sent",
        DispatchOutcome::SendFailed(_) => "send_failed",
    }
}

/// Everything observable about the gate after one pass over all its modes.
#[derive(Debug, PartialEq)]
struct Behaviour {
    outcomes: Vec<&'static str>,
    counters: Vec<serde_json::Value>,
    decisions: (ProposalStatus, ProposalStatus),
}

struct Ids {
    dropped: Uuid,
    shadowed: Uuid,
    approved: Uuid,
    rejected: Uuid,
    sent: Uuid,
    failed: Uuid,
}

async fn scenario(url: &str) -> (Behaviour, Ids) {
    let off = MotorGate::new(MotorMode::Off);
    let (dropped, o_dropped) = decide(&off, url, "search").await;

    let shadow = MotorGate::new(MotorMode::Shadow);
    let (shadowed, o_shadowed) = decide(&shadow, url, "search").await;

    let propose = MotorGate::new(MotorMode::Propose);
    let (approved, o_approved) = decide(&propose, url, "journal").await;
    let (rejected, o_rejected) = decide(&propose, url, "explore").await;
    let (DispatchOutcome::Queued(first), DispatchOutcome::Queued(second)) = (&o_approved, &o_rejected) else {
        panic!("propose mode queues");
    };
    let approval = propose.approve(*first).await.expect("approve");
    let rejection = propose.reject(*second, Some("not now".into())).expect("reject");

    let live = MotorGate::new(MotorMode::Live);
    let (sent, o_sent) = decide(&live, url, "search").await;
    // Nothing listens on port 1: the send fails.
    let (failed, o_failed) = decide(&live, "http://127.0.0.1:1", "search").await;

    let behaviour = Behaviour {
        outcomes: [&o_dropped, &o_shadowed, &o_approved, &o_rejected, &o_sent, &o_failed].into_iter().map(kind).collect(),
        counters: [&off, &shadow, &propose, &live].into_iter().map(|g| g.snapshot()["counters"].clone()).collect(),
        decisions: (approval.status, rejection.status),
    };
    (behaviour, Ids { dropped, shadowed, approved, rejected, sent, failed })
}

async fn until(mut done: impl FnMut() -> bool) {
    for _ in 0..400 {
        if done() {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    panic!("condition not reached in time");
}

#[tokio::test]
async fn observe_mode_records_decisions_without_changing_the_gate() {
    let (url, server) = backend().await;

    // ── Off (nothing installed): the hooks are inert ──
    assert!(predictor::engine().is_none());
    assert_eq!(predictor::diagnostics(), serde_json::json!({ "mode": "off" }));
    let (before, before_ids) = scenario(&url).await;
    assert_eq!(
        before.outcomes,
        ["dropped", "shadowed", "queued", "queued", "sent", "send_failed"]
    );
    assert_eq!(before.decisions, (ProposalStatus::ApprovedSent, ProposalStatus::Rejected));
    assert!(predictor::engine().is_none(), "off never creates an engine");

    // ── Observe: install the process-wide engine, as `api::serve` does ──
    let engine = predictor::install(JepaMode::Observe, "wiring").expect("first install").expect("observe installs an engine");
    assert!(Arc::ptr_eq(&engine, &predictor::engine().unwrap()));
    // The process-wide engine is bound to one mode and one namespace: asking
    // again for the same is harmless, asking for another is refused instead
    // of silently handing back the first.
    let again = predictor::install(JepaMode::Observe, "wiring").expect("same request").expect("same engine");
    assert!(Arc::ptr_eq(&engine, &again));
    let Err(other) = predictor::install(JepaMode::Observe, "someone-else") else {
        panic!("another namespace must be refused");
    };
    assert_eq!(other.installed_persona_key.as_deref(), Some("wiring"));
    assert_eq!(other.installed_mode, JepaMode::Observe);
    assert!(predictor::install(JepaMode::Off, "wiring").is_err(), "the installed engine cannot be switched off");
    assert_eq!(predictor::engine().unwrap().persona_key(), "wiring");
    let (nodes, edges) = predictor::synthetic_graph(7, 20, DIM);
    let model = Model::fit(&nodes, &edges, None);
    assert!(model.skill().skilled, "{:?}", model.skill());
    engine.publish(model);
    let observation = nodes[1].embedding.clone();
    engine.set_embedder(Arc::new(move |_text: &str| -> Option<Vec<f32>> { Some(observation.clone()) }));

    // The same steps again, now observed through the real hooks.
    let (after, ids) = scenario(&url).await;
    assert_eq!(after, before, "observe must not change what the gate does");

    // Every decision was captured, and only executed ones can be learned from.
    let status = |id: Uuid| engine.transition(id).map(|t| t.status);
    assert_eq!(status(ids.dropped), Some(TransitionStatus::Excluded));
    assert_eq!(status(ids.shadowed), Some(TransitionStatus::Excluded));
    assert_eq!(status(ids.approved), Some(TransitionStatus::Sent));
    assert_eq!(status(ids.rejected), Some(TransitionStatus::Excluded));
    assert_eq!(status(ids.sent), Some(TransitionStatus::Sent));
    assert_eq!(status(ids.failed), Some(TransitionStatus::Excluded));
    assert_eq!(status(before_ids.sent), None, "decisions made while off were never recorded");
    assert_eq!(status(before_ids.approved), None);

    let snapshot = engine.transition(ids.sent).unwrap();
    assert!(snapshot.well_formed());
    assert_eq!(snapshot.action, "search");
    assert_eq!(snapshot.domain, "alpha");
    assert_eq!(snapshot.affect, Some(vec![0.1, 0.5, 0.9]));
    assert!(snapshot.shadow.is_some(), "an active model records a shadow rollout");

    // A verified outcome resolves the snapshot; a duplicate does not add evidence.
    let outcome = MotorOutcome {
        correlation_id: ids.sent,
        outcome: "found three sources".into(),
        success: Some(true),
        lesson: Some("prefer primary ones".into()),
    };
    predictor::on_outcome(&outcome);
    until(|| status(ids.sent) == Some(TransitionStatus::Ready)).await;
    predictor::on_outcome(&outcome);
    until(|| engine.transition(ids.sent).unwrap().outcome_revision == 2).await;
    // Outcomes for commands that never ran, or that have no snapshot, resolve nothing.
    predictor::on_outcome(&MotorOutcome { correlation_id: ids.shadowed, ..outcome.clone() });
    predictor::on_outcome(&MotorOutcome { correlation_id: Uuid::new_v4(), ..outcome.clone() });

    let diagnostics = predictor::diagnostics();
    assert_eq!(diagnostics["mode"], "observe");
    assert_eq!(diagnostics["persona_key"], "wiring");
    assert_eq!(diagnostics["model"]["active"], true);
    // Structural skill and motor instrumentation are reported apart, and no
    // action-conditioned ridge skill is claimed.
    assert_eq!(diagnostics["scope"]["action_conditioned_ridge"], false);
    assert_eq!(diagnostics["model"]["scope"], "graph_structure");
    assert_eq!(diagnostics["structural"]["skill"]["skilled"], true);
    assert!(diagnostics["structural"]["skill"]["baseline_mrr_latent_l2"].is_number());
    assert_eq!(diagnostics["motor"]["residuals"]["n"], 1);
    assert_eq!(diagnostics["motor"]["evidence_window"]["executed"], 2);
    assert_eq!(diagnostics["durability"], "memory");
    assert!(diagnostics["model"]["skill"]["baseline_mrr"].is_number());
    assert!(
        diagnostics["model"]["skill"]["predictor_mrr"].as_f64().unwrap()
            > diagnostics["model"]["skill"]["baseline_mrr"].as_f64().unwrap()
    );
    assert_eq!(diagnostics["walks"]["observed"], 6);
    assert!(diagnostics["walks"]["mean_predicted_surprise"].is_number());
    assert_eq!(diagnostics["residuals"]["n"], 1);
    assert!(diagnostics["residuals"]["mean_prediction_error"].is_number());
    assert_eq!(diagnostics["transitions"]["counters"]["outcomes_resolved"], 1);
    assert_eq!(diagnostics["transitions"]["counters"]["outcomes_repeated"], 1);
    assert_eq!(diagnostics["transitions"]["counters"]["outcomes_not_sent"], 1);
    assert_eq!(diagnostics["transitions"]["counters"]["outcomes_unmatched"], 1);

    // A callback that races dispatch. The snapshot is registered at capture,
    // and the gate marks it sent on delivery, before the command becomes
    // eligible for callbacks. So when `dispatch` has returned and the diverger
    // has not yet recorded it, a callback already finds its snapshot.
    let live = MotorGate::new(MotorMode::Live);
    let cmd = command("search");
    let racing = cmd.correlation_id;
    let pending = predictor::capture(&cmd, &PATH, [0.1, 0.5, 0.9], Some("gamma"));
    assert_eq!(status(racing), Some(TransitionStatus::Decided), "registered before dispatch");
    let dispatched = live.dispatch("diverger", &url, cmd).await;
    assert_eq!(kind(&dispatched), "sent");
    assert_eq!(status(racing), Some(TransitionStatus::Sent), "marked sent by the gate itself");
    predictor::on_outcome(&MotorOutcome { correlation_id: racing, ..outcome.clone() });
    until(|| status(racing) == Some(TransitionStatus::Ready)).await;
    // Dispatch is recorded last, and must not put `sent` over the outcome.
    predictor::on_dispatch(pending, &dispatched);
    let resolved = engine.transition(racing).unwrap();
    assert_eq!(resolved.status, TransitionStatus::Ready);
    assert_eq!((resolved.success, resolved.outcome_revision), (Some(true), 1));
    assert!(resolved.outcome_fingerprint.is_some());
    let counters = &predictor::diagnostics()["transitions"]["counters"];
    assert_eq!(counters["outcomes_unmatched"], 1, "the racing callback was not lost");
    assert_eq!(counters["outcomes_not_sent"], 1);
    assert_eq!(counters["outcomes_resolved"], 2);

    server.abort();
}

#[test]
fn pr8_plan_status_keeps_structural_and_motor_skill_separate() {
    let engine = predictor::Engine::new(JepaMode::Plan, "test");
    assert_eq!(engine.diagnostics()["effective_mode"], "observe");
    let (nodes, edges) = predictor::synthetic_graph(7, 20, DIM);
    engine.publish(Model::fit(&nodes, &edges, None));
    let status = engine.diagnostics();
    assert_eq!(status["mode"], "plan");
    assert_eq!(status["effective_mode"], "plan");
    assert_eq!(status["model"]["skill"]["skilled"], true);
    assert!(status["model"]["skill"].get("mlp_z_vs_raw").is_some());
    assert_eq!(status["structural"]["skill"], status["model"]["skill"]);
    assert_eq!(status["motor"]["action_mlp"]["skilled"], false);
    assert_eq!(status["motor"]["effective_mode"], "observe");
    assert_eq!(engine.rank_motor(&["journal", "search"], &PATH, "gamma"), None);
    assert_eq!(engine.diagnostics(), status);
}
