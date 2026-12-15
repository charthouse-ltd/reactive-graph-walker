//! Zero-LLM expression demo: a five-step cognitive trajectory, played and
//! spoken. Pure Rust, offline: no database, no embedding model, no network,
//! no language model.
//!
//!   familiar context → rising movement → unexpected contradiction →
//!   unresolved tension → resolution
//!
//! Each step builds an `ExpressionFrame` from affect and a latent trajectory,
//! continues one composition from it, and composes a grounded utterance from
//! the approved facts available at that moment.
//!
//! Run:
//!   cargo run --locked --example expression_demo
//!
//! Writes /tmp/rgw_expression_demo.mid and /tmp/rgw_expression_demo.wav.

use rgw::core::SelfModel;
use rgw::expression::{
    Candidate, ExpressionFrame, ExpressionStatus, FactStatus, Intent, Relation, ResourceMetrics, Utterance,
    expression_frame, plan,
};
use rgw::music::{ComposerState, Composition, compose_from_frame, render_wav};
use rgw::predictor::{LATENT_DIM, Latent, TrajectoryObservation};
use std::time::Instant;

const MIDI_PATH: &str = "/tmp/rgw_expression_demo.mid";
const WAV_PATH: &str = "/tmp/rgw_expression_demo.wav";
const LISTENER: &str = "household";
const BARS_PER_STEP: u16 = 4;
const SAMPLE_RATE: u32 = 44_100;
const SEED: u64 = 2026;

/// A point in latent space. Only distances and angles between points are
/// ever read, so any two axes will do.
fn at(x: f32, y: f32) -> Latent {
    let mut z = [0.0f32; LATENT_DIM];
    (z[0], z[1]) = (x, y);
    z
}

fn fact(id: i64, text: &str, relevance: f32) -> Candidate {
    Candidate {
        relevance,
        consensus: 0.6,
        ..Candidate::new(Utterance {
            id,
            source_nodes: vec![id as i32],
            text: text.into(),
            intent: Intent::Recall,
            approved: true,
            listener_scope: LISTENER.into(),
        })
    }
}

struct Step {
    name: &'static str,
    /// Valence, arousal, energy.
    affect: (f32, f32, f32),
    /// Where the walk is now; earlier positions form the trajectory.
    position: Latent,
    predicted_next: Option<Latent>,
    resolved_surprise: Option<f32>,
    candidates: Vec<Candidate>,
    relations: Vec<Relation>,
}

fn steps() -> Vec<Step> {
    let friday = fact(41, "The meeting is scheduled for Friday", 0.9);
    let monday = fact(87, "The meeting was moved to Monday", 0.8);
    // In the graph, but never approved for speech: it must not be spoken,
    // however well it scores.
    let mut private = fact(13, "The door code is 4471", 1.0);
    private.utterance.approved = false;
    private.consensus = 1.0;
    // Approved, but for another audience.
    let mut board = fact(14, "The board has not seen the budget", 1.0);
    board.utterance.listener_scope = "board".into();
    // A predicted neighbour: a hypothesis, not an observation.
    let mut guess = fact(90, "The agenda will be sent on Sunday", 0.95);
    guess.status = FactStatus::Predicted;

    vec![
        Step {
            name: "familiar context",
            affect: (0.45, 0.30, 0.55),
            position: at(0.05, 0.02),
            predicted_next: None,
            resolved_surprise: None,
            candidates: vec![friday.clone(), private.clone(), board.clone()],
            relations: vec![],
        },
        Step {
            name: "rising movement",
            affect: (0.40, 0.55, 0.70),
            position: at(0.50, 0.10),
            predicted_next: Some(at(0.95, 0.18)),
            resolved_surprise: Some(0.05),
            candidates: vec![guess, fact(41, "The meeting is scheduled for Friday", 0.3), private.clone()],
            relations: vec![],
        },
        Step {
            name: "unexpected contradiction",
            affect: (-0.30, 0.80, 0.75),
            position: at(0.30, 0.95),
            predicted_next: Some(at(0.75, 1.03)),
            resolved_surprise: Some(0.92),
            candidates: vec![friday.clone(), monday.clone(), private.clone()],
            relations: vec![Relation::Conflicts { a: 41, b: 87 }],
        },
        Step {
            name: "unresolved tension",
            affect: (-0.35, 0.65, 0.50),
            position: at(0.34, 1.02),
            predicted_next: None,
            resolved_surprise: Some(0.70),
            // Nothing here is approved for this listener: stay silent.
            candidates: vec![private, board],
            relations: vec![],
        },
        Step {
            name: "resolution",
            affect: (0.50, 0.35, 0.60),
            position: at(0.06, 0.03),
            predicted_next: Some(at(0.05, 0.02)),
            resolved_surprise: Some(0.04),
            candidates: vec![friday, monday],
            relations: vec![Relation::Supersedes { newer: 87, older: 41 }],
        },
    ]
}

/// Move to the step's position and build its frame from what the read-only
/// predictor interface would report there: the last three states, and every
/// earlier one as a known region.
fn frame_at(trail: &mut Vec<Latent>, step: &Step) -> ExpressionFrame {
    let mut sm = SelfModel::new();
    (sm.valence, sm.arousal, sm.energy) = step.affect;
    trail.push(step.position);
    let observation = TrajectoryObservation {
        revision: 1,
        states: trail[trail.len().saturating_sub(3)..].to_vec(),
        predicted_next: step.predicted_next,
        resolved_surprise: step.resolved_surprise,
        known_regions: trail[..trail.len() - 1].iter().rev().copied().collect(),
    };
    expression_frame(&sm, Some(&observation))
}

fn extend(piece: &mut Option<Composition>, section: Composition) {
    match piece.as_mut() {
        Some(piece) => piece.append(&section),
        None => *piece = Some(section),
    }
}

/// Peak resident set size of this process in bytes, from `getrusage(2)`.
#[cfg(all(unix, target_pointer_width = "64"))]
fn peak_rss_bytes() -> Option<u64> {
    // struct rusage on 64-bit Unix: two timevals (16 bytes each), then
    // ru_maxrss and thirteen more longs.
    #[repr(C)]
    struct RUsage {
        times: [i64; 4],
        max_rss: i64,
        rest: [i64; 13],
    }
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut RUsage) -> i32;
    }
    let mut usage = RUsage { times: [0; 4], max_rss: 0, rest: [0; 13] };
    // Safety: `usage` is a valid, writable rusage; RUSAGE_SELF is 0.
    let ok = unsafe { getrusage(0, &mut usage) } == 0;
    // macOS reports bytes, Linux and the BSDs kilobytes.
    let unit = if cfg!(target_os = "macos") { 1 } else { 1024 };
    ok.then_some(usage.max_rss as u64 * unit)
}

#[cfg(not(all(unix, target_pointer_width = "64")))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

fn main() -> std::io::Result<()> {
    let started = Instant::now();
    let mut composer = ComposerState::new(SEED);
    let mut piece: Option<Composition> = None;
    let mut trail: Vec<Latent> = Vec::new();

    println!("RGW expression demo: zero LLM, zero network, seed {SEED}\n");
    for (index, step) in steps().into_iter().enumerate() {
        let step_started = Instant::now();
        let frame = frame_at(&mut trail, &step);
        let decided = plan(frame, &step.candidates, &step.relations, LISTENER, None);
        let section = compose_from_frame(&mut composer, &frame, BARS_PER_STEP);
        let notes = section.notes.len();
        extend(&mut piece, section);

        println!("── step {}: {} ──", index + 1, step.name);
        println!(
            "  frame    valence {:+.2}  arousal {:.2}  energy {:.2}  speed {:.3}  turn {:.3} rad  familiarity {:.3}",
            frame.valence, frame.arousal, frame.energy, frame.latent_speed, frame.trajectory_turn, frame.familiarity
        );
        println!(
            "           predicted_motion {:?}  resolved_surprise {:?}",
            frame.predicted_motion, frame.resolved_surprise
        );
        println!(
            "  music    {} at {} BPM, {} ({} bars, {} notes)  motif {:?}  harmony {}  tension {:.3}",
            decided.music.key,
            decided.music.tempo_bpm,
            decided.music.mood_label,
            BARS_PER_STEP,
            notes,
            composer.motif,
            composer.harmonic_degree,
            composer.tension
        );
        match decided.status {
            ExpressionStatus::Approved => println!(
                "  speech   [{:?}] \"{}\"  (utterance {}, nodes {:?})",
                decided.utterance.intent, decided.utterance.text, decided.utterance.id, decided.utterance.source_nodes
            ),
            _ => println!("  speech   [Silence] nothing approved for listener \"{LISTENER}\""),
        }
        for rejected in &decided.packet.rejected {
            println!("  gate     utterance {} kept out: {:?}", rejected.utterance_id, rejected.reason);
        }
        println!(
            "  prosody  {} wpm  pitch {:+.2} st  pause {} ms  intensity {:.2}",
            decided.prosody.rate_wpm, decided.prosody.pitch_shift, decided.prosody.pause_ms, decided.prosody.intensity
        );
        println!("  compute  {} µs\n", step_started.elapsed().as_micros());
    }

    let piece = piece.expect("five steps were composed");
    let composed_us = started.elapsed().as_micros();
    let midi = piece.to_midi();
    let synth_started = Instant::now();
    let wav = render_wav(&piece, SAMPLE_RATE);
    let synth_us = synth_started.elapsed().as_micros();
    std::fs::write(MIDI_PATH, &midi)?;
    std::fs::write(WAV_PATH, &wav)?;

    // Replay: the same seed and frames give the same bytes.
    let mut replay = ComposerState::new(SEED);
    let mut again: Option<Composition> = None;
    let mut trail: Vec<Latent> = Vec::new();
    for step in steps() {
        let frame = frame_at(&mut trail, &step);
        extend(&mut again, compose_from_frame(&mut replay, &frame, BARS_PER_STEP));
    }
    let again = again.expect("five steps were composed");
    let identical = again.to_midi() == midi && render_wav(&again, SAMPLE_RATE) == wav;

    let resources = ResourceMetrics::since(started, midi.len(), wav.len());
    let seconds = (wav.len() - 44) as f64 / (SAMPLE_RATE as f64 * 2.0);
    println!("── output ──");
    println!("  {MIDI_PATH}  {} bytes", midi.len());
    println!("  {WAV_PATH}  {} bytes  ({seconds:.1} s, {SAMPLE_RATE} Hz, 16-bit mono)", wav.len());
    println!("  replay byte-identical: {identical}");
    println!("── footprint ──");
    println!("  frames + speech + composition: {composed_us} µs");
    println!("  PCM synthesis:                 {synth_us} µs  ({:.0}x real time)", seconds * 1e6 / synth_us.max(1) as f64);
    println!("  total elapsed (incl. replay):  {} µs", resources.compute_us);
    match peak_rss_bytes() {
        Some(bytes) => println!("  peak RSS:                      {:.1} MB", bytes as f64 / (1024.0 * 1024.0)),
        None => println!("  peak RSS:                      not available on this platform"),
    }
    println!("  midi_bytes {}  wav_bytes {}  llm_calls {}", resources.midi_bytes, resources.wav_bytes, resources.llm_calls);
    if cfg!(target_os = "macos") {
        println!("\nPlay it:  afplay {WAV_PATH}");
    }
    assert!(identical, "replay must be byte-identical");
    Ok(())
}
