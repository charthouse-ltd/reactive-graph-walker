//! Music — compose from emotional state and latent trajectory.
//!
//! Maps the self-model's emotional vector to musical parameters:
//!   valence  → key (major/minor), harmony
//!   arousal  → tempo, rhythm density
//!   energy   → volume, note density
//!
//! and, through an [`ExpressionFrame`], the latent trajectory to musical
//! development: a motif that persists, moves with the harmony, inverts when
//! the trajectory turns and tightens when a prediction was wrong.
//!
//! Outputs MIDI bytes, or PCM rendered by a small oscillator synthesizer.
//! No AI model needed — just math from feelings to notes.

use serde::{Deserialize, Serialize};

use crate::core::SelfModel;
use crate::expression::ExpressionFrame;

/// Generate a text prompt describing the mood as a music production brief.
pub fn emotion_to_prompt(sm: &SelfModel) -> String {
    let params = emotion_to_music(sm);

    let tempo_desc = if params.tempo_bpm < 80 { "slow" }
        else if params.tempo_bpm < 120 { "moderate" }
        else { "fast" };

    let key_mood = if params.key.contains("major") { "bright" } else { "dark" };

    let density_desc = if params.note_density < 0.3 { "sparse, minimal" }
        else if params.note_density < 0.6 { "balanced" }
        else { "dense, layered" };

    // Build a rich prompt from emotional state + focus
    let mut parts = Vec::new();
    parts.push(format!("{} {} instrumental", params.mood_label, key_mood));
    parts.push(format!("{} tempo around {} BPM", tempo_desc, params.tempo_bpm));
    parts.push(format!("{} in {}", density_desc, params.key));

    // Add context from what the agent is thinking about
    if !sm.current_focus.is_empty() {
        parts.push(format!("inspired by themes of {}", sm.current_focus));
    }

    // Emotional texture
    if sm.valence > 0.5 {
        parts.push("hopeful, uplifting undertone".into());
    } else if sm.valence < -0.5 {
        parts.push("heavy, introspective weight".into());
    }

    if sm.arousal > 0.7 {
        parts.push("building energy, tension".into());
    } else if sm.arousal < 0.3 {
        parts.push("calm, breathing space".into());
    }

    // Style hints
    // Musical texture from self-model depth
    if let Some(ref insight) = sm.latest_insight {
        parts.push(format!("unexpected twist — {}", crate::core::safe_truncate(insight, 50)));
    }

    // Tensions create dissonance
    if !sm.wounds.is_empty() {
        let worst_wound = sm.wounds.iter()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((domain, &severity)) = worst_wound
            && severity > 0.3 {
                parts.push(format!("unresolved tension around {}, dissonant undertones", domain));
            }
    }

    // Open questions create space/silence
    if !sm.open_questions.is_empty() {
        parts.push("moments of silence and searching".into());
    }

    // Beliefs create recurring themes
    if !sm.beliefs.is_empty() {
        parts.push("strong recurring motif representing conviction".into());
    }

    // Genre specificity based on domain
    match sm.current_focus.as_str() {
        "markets" => parts.push("electronic, synthetic textures, clock-like percussion".into()),
        "philosophy" => parts.push("neo-classical piano with ambient drone".into()),
        "travel" => parts.push("world music influences, organic instruments".into()),
        "nature" => parts.push("field recordings, generative ambient, Brian Eno influence".into()),
        "inner_life" => parts.push("intimate piano, Nils Frahm style, close-mic'd".into()),
        "body" => parts.push("rhythmic, physical, tribal percussion elements".into()),
        "technology" => parts.push("glitch, modular synthesis, Autechre influence".into()),
        _ => parts.push("cinematic orchestral".into()),
    }

    parts.push("no vocals, high production quality".into());

    parts.join(", ")
}

/// Why [`generate_musicgen`] refuses.
pub const MUSICGEN_REMOVED: &str = "MusicGen is not available in this build: its pretrained weights are \
    licensed CC-BY-NC-4.0 and are neither downloaded nor loaded. Use POST /music/render (local MIDI and \
    PCM synthesis, MIT) instead.";

/// Formerly ran a Python subprocess that fetched MusicGen's pretrained
/// weights. Those weights are non-commercial, so this fails closed: it starts
/// no process, touches no network and loads no model.
pub async fn generate_musicgen(_prompt: &str, _duration_secs: u32) -> Result<String, String> {
    Err(MUSICGEN_REMOVED.into())
}

/// Musical parameters derived from emotional state
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MusicParams {
    pub tempo_bpm: u16,
    pub key: String,           // "C major", "A minor", etc.
    pub scale: Vec<u8>,        // MIDI note numbers in the scale
    pub note_density: f32,     // 0-1: how many notes per beat
    pub velocity: u8,          // MIDI velocity (volume)
    pub mood_label: String,    // "serene", "tense", "driving", etc.
    pub duration_bars: u16,
}

/// Generate music parameters from the agent's emotional state
pub fn emotion_to_music(sm: &SelfModel) -> MusicParams {
    affect_to_music(sm.valence, sm.arousal, sm.energy)
}

/// Music parameters from valence (-1..1), arousal (0..1) and energy (0..1).
pub fn affect_to_music(v: f32, a: f32, e: f32) -> MusicParams {
    // Tempo: arousal maps to BPM (60-160)
    let tempo = 60_u16.saturating_add((a * 100.0) as u16);

    // Key: valence determines major (positive) vs minor (negative)
    let (key, root) = if v > 0.2 {
        if v > 0.6 { ("G major", 67) }     // Bright, joyful
        else { ("C major", 60) }            // Neutral positive
    } else if v < -0.2 {
        if v < -0.6 { ("D minor", 62) }    // Dark, melancholic
        else { ("A minor", 57) }            // Sad, reflective
    } else {
        ("E minor", 64)                      // Ambiguous, contemplative
    };

    // Scale degrees (MIDI notes relative to root)
    let scale = if key.contains("major") {
        // Major scale: W-W-H-W-W-W-H
        vec![root, root+2, root+4, root+5, root+7, root+9, root+11, root+12]
    } else {
        // Natural minor: W-H-W-W-H-W-W
        vec![root, root+2, root+3, root+5, root+7, root+8, root+10, root+12]
    };

    // Note density: energy determines how busy the composition is
    let note_density = 0.2 + e * 0.6; // 0.2 to 0.8

    // Velocity: energy + arousal combined
    let velocity = ((60.0 + (e + a) * 35.0) as u8).clamp(1, 127);

    // Mood label
    let mood = if v > 0.3 && a < 0.4 { "serene" }
        else if v > 0.3 && a > 0.6 { "euphoric" }
        else if v < -0.3 && a > 0.6 { "tense" }
        else if v < -0.3 && a < 0.4 { "melancholic" }
        else if e > 0.7 { "driving" }
        else if e < 0.3 { "fading" }
        else { "contemplative" };

    MusicParams {
        tempo_bpm: tempo,
        key: key.to_string(),
        scale,
        note_density,
        velocity,
        mood_label: mood.to_string(),
        duration_bars: 8,
    }
}

const TICKS_PER_BEAT: u32 = 480;
const BEATS_PER_BAR: u32 = 4;
const BAR_TICKS: u32 = TICKS_PER_BEAT * BEATS_PER_BAR;

/// Generate a MIDI file from music parameters, with fresh randomness.
/// Returns raw MIDI bytes.
pub fn generate_midi(params: &MusicParams) -> Vec<u8> {
    generate_midi_seeded(params, rand::random())
}

/// The same generator, replayable: one seed, one file.
pub fn generate_midi_seeded(params: &MusicParams, seed: u64) -> Vec<u8> {
    let mut midi = MidiWriter::new(params.tempo_bpm.max(1));
    let mut rng = SplitMix64(seed);

    let total_beats = params.duration_bars as u32 * BEATS_PER_BAR;
    let top = params.scale.len() as i32 - 1;
    if top < 0 {
        return midi.finish();
    }

    let mut current_tick = 0u32;
    let mut prev_note_idx = top.min(3); // Start in middle of scale

    for _beat in 0..total_beats {
        // Decide how many notes this beat based on density
        let notes_this_beat = if rng.unit() < params.note_density {
            if params.note_density > 0.6 { 2 } else { 1 }
        } else {
            0 // Rest
        };

        for sub in 0..notes_this_beat {
            // Melodic motion — prefer steps, not jumps
            let step = if rng.unit() < 0.7 {
                if rng.below(2) == 0 { 1 } else { -1 }
            } else {
                rng.below(7) as i32 - 3
            };
            prev_note_idx = (prev_note_idx + step).clamp(0, top);

            let note = params.scale[prev_note_idx as usize];
            let note_ticks = TICKS_PER_BEAT / notes_this_beat;
            let velocity = (params.velocity as i32 + rng.below(21) as i32 - 10).clamp(30, 127) as u8;

            midi.note_on(current_tick + sub * note_ticks, note, velocity);
            midi.note_off(current_tick + sub * note_ticks + note_ticks - 10, note);
        }

        current_tick += TICKS_PER_BEAT;
    }

    midi.finish()
}

// ── Stateful composer ──────────────────────────────────────────────────────

/// A phrase closes (and its tension resolves) every this many bars.
const PHRASE_BARS: u16 = 4;
/// Bars composed per call, at most.
pub const MAX_BARS: u16 = 64;
const MOTIF_NOTES: usize = 4;
const MAX_MOTIF_NOTES: usize = 8;
/// Tension above which a bar is suspended and syncopated.
const TENSE: f32 = 0.3;
/// Familiarity below which the motif drifts, and above which it recurs unaltered.
const UNFAMILIAR: f32 = 0.3;
const FAMILIAR: f32 = 0.6;

/// Deterministic generator: the composer's only source of variation.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Uniform in 0..n.
    fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * n as u64) >> 32) as u32
    }
}

/// What the composer remembers between calls. Small and serialisable, so a
/// caller can hold it and replay any step exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComposerState {
    /// The recurring motif, as scale degrees (0..=7). Empty until first use.
    #[serde(default)]
    pub motif: Vec<u8>,
    /// Current harmony as a scale degree (0 = tonic).
    #[serde(default)]
    pub harmonic_degree: u8,
    /// Smoothed 0..1 tension. Rises with resolved surprise, with diminishing
    /// effect, and is released at every phrase boundary.
    #[serde(default)]
    pub tension: f32,
    /// Bars composed so far (wrapping); its remainder is the place in the phrase.
    #[serde(default)]
    pub phrase_position: u16,
    #[serde(default)]
    pub seed: u64,
}

impl ComposerState {
    pub fn new(seed: u64) -> ComposerState {
        ComposerState { motif: Vec::new(), harmonic_degree: 0, tension: 0.0, phrase_position: 0, seed }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Note {
    pub start_tick: u32,
    pub duration_ticks: u32,
    pub pitch: u8,
    pub velocity: u8,
}

/// A score: notes on a 480-ticks-per-beat grid, and the tempo that applies
/// from each tick on. Rendered to MIDI or to PCM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Composition {
    /// `(from tick, beats per minute)`, ascending.
    pub tempos: Vec<(u32, u16)>,
    pub notes: Vec<Note>,
    pub total_ticks: u32,
}

impl Composition {
    pub fn new(tempo_bpm: u16) -> Composition {
        Composition { tempos: vec![(0, tempo_bpm)], notes: Vec::new(), total_ticks: 0 }
    }

    /// Continue with `next`, at its own tempo.
    pub fn append(&mut self, next: &Composition) {
        let offset = self.total_ticks;
        self.tempos.extend(next.tempos.iter().map(|&(tick, bpm)| (tick.saturating_add(offset), bpm)));
        self.notes.extend(next.notes.iter().map(|n| Note { start_tick: n.start_tick.saturating_add(offset), ..*n }));
        self.total_ticks = offset.saturating_add(next.total_ticks);
    }

    /// Seconds from the start to `tick`, through every tempo change.
    pub fn seconds_at(&self, tick: u32) -> f64 {
        let per_tick = |bpm: u16| 60.0 / (bpm.max(1) as f64 * TICKS_PER_BEAT as f64);
        let (mut seconds, mut from, mut bpm) = (0.0f64, 0u32, 120u16);
        for &(at, next) in &self.tempos {
            let at = at.max(from);
            if at >= tick {
                break;
            }
            seconds += (at - from) as f64 * per_tick(bpm);
            (from, bpm) = (at, next);
        }
        seconds + tick.saturating_sub(from) as f64 * per_tick(bpm)
    }

    pub fn to_midi(&self) -> Vec<u8> {
        let mut midi = MidiWriter::new(self.tempos.first().map_or(120, |t| t.1));
        for &(tick, bpm) in self.tempos.iter().skip(1) {
            midi.tempo(tick, bpm);
        }
        for note in &self.notes {
            midi.note_on(note.start_tick, note.pitch.min(127), note.velocity.clamp(1, 127));
            midi.note_off(note.start_tick.saturating_add(note.duration_ticks), note.pitch.min(127));
        }
        midi.finish()
    }
}

/// MIDI pitch of a scale degree; degrees outside 0..7 continue in the
/// neighbouring octaves.
fn degree_pitch(scale: &[u8], degree: i32) -> u8 {
    let pitch = scale[degree.rem_euclid(7) as usize] as i32 + 12 * degree.div_euclid(7);
    pitch.clamp(36, 96) as u8
}

/// Where the harmony may go next from each degree: a bounded walk, never a jump.
fn harmonic_options(degree: u8) -> &'static [u8] {
    match degree {
        0 => &[3, 4, 5, 1],
        1 => &[4],
        2 => &[5, 3],
        3 => &[4, 0, 1],
        4 => &[0, 5],
        5 => &[3, 1],
        _ => &[0],
    }
}

/// Compose `bars` bars from the frame, continuing where `state` left off.
///
/// Deterministic: the same state and frame give the same notes and the same
/// next state. Musical time is the bar clock here, not the walker's speed.
///
///   * the motif persists across calls; unfamiliar ground lets one note drift
///   * harmony transposes it, a reversal of latent direction inverts it
///     (except on the way back to familiar ground), latent speed sets its
///     rhythm, energy its density
///   * predicted motion makes the harmony more willing to move
///   * resolved surprise raises tension (suspended fourth, syncopation,
///     accent); each phrase still ends on the tonic and releases it
pub fn compose_from_frame(state: &mut ComposerState, frame: &ExpressionFrame, bars: u16) -> Composition {
    let frame = frame.sanitized();
    let params = affect_to_music(frame.valence, frame.arousal, frame.energy);
    let mut rng = SplitMix64(state.seed);

    state.motif.truncate(MAX_MOTIF_NOTES);
    state.motif.iter_mut().for_each(|d| *d = (*d).min(7));
    state.harmonic_degree %= 7;
    state.tension = if state.tension.is_finite() { state.tension.clamp(0.0, 1.0) } else { 0.0 };
    if state.motif.is_empty() {
        let mut degree = rng.below(5) as i32;
        for _ in 0..MOTIF_NOTES {
            state.motif.push(degree as u8);
            degree = (degree + [-1, 1, 1, 2][rng.below(4) as usize]).clamp(0, 7);
        }
    }
    if frame.familiarity < UNFAMILIAR {
        let i = rng.below(state.motif.len() as u32) as usize;
        let step = if rng.below(2) == 0 { 1 } else { -1 };
        state.motif[i] = (state.motif[i] as i32 + step).clamp(0, 7) as u8;
    }

    let surprise = frame.resolved_surprise.unwrap_or(0.0);
    // A reversal inverts the contour, unless it leads back to familiar
    // ground: there the motif returns as it was.
    let inverted = frame.trajectory_turn > std::f32::consts::FRAC_PI_2 && frame.familiarity <= FAMILIAR;
    let stay = 0.5 - 0.4 * frame.predicted_motion.map_or(0.0, |m| m.min(1.0));
    let rhythm: &[u32] = match frame.latent_speed {
        s if s < 0.34 => &[480, 480, 480, 480],
        s if s < 0.67 => &[480, 240, 240, 480, 480],
        _ => &[240; 8],
    };
    let pad_velocity = params.velocity.saturating_sub(25).max(20);

    let bars = bars.clamp(1, MAX_BARS);
    let mut composition = Composition::new(params.tempo_bpm);
    for bar in 0..bars as u32 {
        let base = bar * BAR_TICKS;
        let slot = state.phrase_position % PHRASE_BARS;
        let cadence = slot == PHRASE_BARS - 1;

        state.harmonic_degree = if cadence {
            0
        } else if slot == PHRASE_BARS - 2 {
            4
        } else if rng.unit() >= stay {
            let options = harmonic_options(state.harmonic_degree);
            options[rng.below(options.len() as u32) as usize]
        } else {
            state.harmonic_degree
        };
        let harmony = state.harmonic_degree as i32;
        // The fuller the tension, the less another surprise adds.
        state.tension = (0.6 * state.tension + 0.5 * surprise * (1.0 - state.tension)).clamp(0.0, 1.0);
        let tense = !cadence && state.tension > TENSE;

        let mut push = |start: u32, duration: u32, pitch: u8, velocity: u8| {
            composition.notes.push(Note { start_tick: base + start, duration_ticks: duration - 20, pitch, velocity });
        };
        // Harmony voice, an octave under the melody: root and third, the
        // third held back by a suspended fourth while tense.
        push(0, BAR_TICKS, degree_pitch(&params.scale, harmony - 7), pad_velocity);
        if tense {
            push(0, BAR_TICKS / 2, degree_pitch(&params.scale, harmony - 4), pad_velocity);
            push(BAR_TICKS / 2, BAR_TICKS / 2, degree_pitch(&params.scale, harmony - 5), pad_velocity);
        } else {
            push(0, BAR_TICKS, degree_pitch(&params.scale, harmony - 5), pad_velocity);
        }

        // Melody: the motif, transposed onto the harmony (folded to stay near).
        let transpose = if harmony > 3 { harmony - 7 } else { harmony };
        let first = state.motif[0] as i32;
        let voice = |k: usize| {
            let degree = state.motif[k % state.motif.len()] as i32;
            let degree = if inverted { 2 * first - degree } else { degree };
            degree + transpose + (k / state.motif.len()) as i32
        };
        if cadence {
            for k in 0..2 {
                let velocity = (params.velocity as i32 + rng.below(13) as i32 - 6).clamp(30, 127) as u8;
                push(k as u32 * TICKS_PER_BEAT, TICKS_PER_BEAT, degree_pitch(&params.scale, voice(k)), velocity);
            }
            push(BAR_TICKS / 2, BAR_TICKS / 2, degree_pitch(&params.scale, 0), params.velocity.clamp(30, 127));
        } else {
            let mut start = 0u32;
            for (k, &duration) in rhythm.iter().enumerate() {
                let at = start;
                start += duration;
                let jitter = rng.below(13) as i32 - 6;
                if k > 0 && rng.unit() > params.note_density + 0.35 {
                    continue; // rest
                }
                // Beats two and four arrive late, and louder, while tense.
                let late = tense && (at == TICKS_PER_BEAT || at == 3 * TICKS_PER_BEAT);
                let (at, duration) = if late && duration > 240 { (at + 240, duration - 240) } else { (at, duration) };
                let velocity = (params.velocity as i32 + jitter + if late { 18 } else { 0 }).clamp(30, 127) as u8;
                push(at, duration, degree_pitch(&params.scale, voice(k)), velocity);
            }
        }

        if cadence {
            state.tension *= 0.25;
        }
        state.phrase_position = state.phrase_position.wrapping_add(1);
    }
    composition.total_ticks = bars as u32 * BAR_TICKS;
    state.seed = rng.next_u64();
    composition
}

// ── PCM synthesis ──────────────────────────────────────────────────────────

/// Longest rendering, whatever the score asks for.
pub const MAX_WAV_SECONDS: u32 = 60;
pub const MIN_SAMPLE_RATE: u32 = 8_000;
pub const MAX_SAMPLE_RATE: u32 = 48_000;
pub const WAV_HEADER_BYTES: usize = 44;
const ATTACK_SECONDS: f64 = 0.012;
const DECAY_SECONDS: f64 = 0.12;
const SUSTAIN: f64 = 0.6;
const RELEASE_SECONDS: f64 = 0.09;
/// Fundamental and three overtones, each half as loud as the one below.
const PARTIALS: [f64; 4] = [1.0, 0.5, 0.25, 0.125];

/// Whole bars at `tempo_bpm` whose rendering, release tail included, fits in
/// `max_seconds`. 0 when not even one bar does; at most [`MAX_BARS`].
pub fn bars_within(tempo_bpm: u16, max_seconds: f64) -> u16 {
    let bar_seconds = BEATS_PER_BAR as f64 * 60.0 / tempo_bpm.max(1) as f64;
    let bars = ((max_seconds - RELEASE_SECONDS) / bar_seconds).floor();
    if bars.is_finite() && bars >= 1.0 { bars.min(MAX_BARS as f64) as u16 } else { 0 }
}

/// Render a score to a mono 16-bit PCM WAV file with additive oscillators.
/// No model, no samples, no dependency. The sample rate is clamped to
/// 8..48 kHz and the length to [`MAX_WAV_SECONDS`], so the result is at most
/// `44 + 2 × 48 000 × 60` bytes.
pub fn render_wav(composition: &Composition, sample_rate: u32) -> Vec<u8> {
    render_wav_within(composition, sample_rate, MAX_WAV_SECONDS as f64)
}

/// [`render_wav`] with a ceiling on the rendered length: the PCM data is
/// never longer than `max_seconds` (itself at most [`MAX_WAV_SECONDS`]),
/// release tail included. A score that runs longer is cut off there; callers
/// that want whole bars size the score with [`bars_within`] first.
pub fn render_wav_within(composition: &Composition, sample_rate: u32, max_seconds: f64) -> Vec<u8> {
    let rate = sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
    let last_tick = composition
        .notes
        .iter()
        .map(|n| n.start_tick.saturating_add(n.duration_ticks))
        .fold(composition.total_ticks, u32::max);
    let ceiling = if max_seconds.is_finite() { max_seconds.clamp(0.0, MAX_WAV_SECONDS as f64) } else { 0.0 };
    let seconds = (composition.seconds_at(last_tick) + RELEASE_SECONDS).min(ceiling);
    let samples = ((seconds * rate as f64) as usize).min((ceiling * rate as f64) as usize);
    let release = (RELEASE_SECONDS * rate as f64) as usize;

    let mut mix = vec![0.0f32; samples];
    for note in &composition.notes {
        let begin = composition.seconds_at(note.start_tick);
        let start = (begin * rate as f64) as usize;
        if start >= samples {
            continue;
        }
        let end = composition.seconds_at(note.start_tick.saturating_add(note.duration_ticks));
        let held = ((end - begin) * rate as f64) as usize;
        let frequency = 440.0 * 2f64.powf((note.pitch.min(127) as f64 - 69.0) / 12.0);
        let amplitude = note.velocity.min(127) as f64 / 127.0 * 0.22;
        let envelope = |t: f64| (t / ATTACK_SECONDS).min(1.0) * (SUSTAIN + (1.0 - SUSTAIN) * (-t / DECAY_SECONDS).exp());
        let released_from = envelope(held as f64 / rate as f64);
        for i in 0..(held + release).min(samples - start) {
            let t = i as f64 / rate as f64;
            let level = if i < held { envelope(t) } else { released_from * (1.0 - (i - held) as f64 / release as f64) };
            let phase = std::f64::consts::TAU * frequency * t;
            let mut wave = 0.0;
            for (n, gain) in PARTIALS.iter().enumerate() {
                let harmonic = (n + 1) as f64;
                if frequency * harmonic < rate as f64 / 2.0 {
                    wave += gain * (phase * harmonic).sin();
                }
            }
            mix[start + i] += (amplitude * level * wave) as f32;
        }
    }

    let data_bytes = (samples * 2) as u32;
    let mut wav = Vec::with_capacity(WAV_HEADER_BYTES + samples * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in mix {
        // Soft clip: loud passages saturate instead of wrapping.
        wav.extend_from_slice(&((sample.tanh() * 32_767.0) as i16).to_le_bytes());
    }
    wav
}

/// Minimal MIDI file writer (no dependencies)
struct MidiWriter {
    track: Vec<MidiEvent>,
    tempo_bpm: u16,
}

struct MidiEvent {
    tick: u32,
    data: Vec<u8>,
}

fn tempo_meta(bpm: u16) -> [u8; 6] {
    let us_per_beat = 60_000_000u32 / bpm.max(1) as u32;
    [0xFF, 0x51, 0x03, (us_per_beat >> 16) as u8, (us_per_beat >> 8) as u8, us_per_beat as u8]
}

impl MidiWriter {
    fn new(tempo_bpm: u16) -> Self {
        Self {
            track: Vec::new(),
            tempo_bpm,
        }
    }

    /// A tempo change after the start.
    fn tempo(&mut self, tick: u32, bpm: u16) {
        self.track.push(MidiEvent { tick, data: tempo_meta(bpm).to_vec() });
    }

    fn note_on(&mut self, tick: u32, note: u8, velocity: u8) {
        self.track.push(MidiEvent {
            tick,
            data: vec![0x90, note, velocity],
        });
    }

    fn note_off(&mut self, tick: u32, note: u8) {
        self.track.push(MidiEvent {
            tick,
            data: vec![0x80, note, 0],
        });
    }

    fn finish(mut self) -> Vec<u8> {
        // Sort events by tick
        self.track.sort_by_key(|e| e.tick);

        // Build track data with delta times
        let mut track_data: Vec<u8> = Vec::new();

        // Tempo meta event
        track_data.push(0x00);
        track_data.extend_from_slice(&tempo_meta(self.tempo_bpm));

        let mut prev_tick = 0u32;
        for event in &self.track {
            let delta = event.tick - prev_tick;
            prev_tick = event.tick;

            // Write variable-length delta time
            write_vlq(&mut track_data, delta);
            track_data.extend_from_slice(&event.data);
        }

        // End of track
        track_data.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

        // Build complete MIDI file
        let mut midi: Vec<u8> = Vec::new();

        // Header: MThd
        midi.extend_from_slice(b"MThd");
        midi.extend_from_slice(&[0, 0, 0, 6]);  // Header length
        midi.extend_from_slice(&[0, 0]);          // Format 0
        midi.extend_from_slice(&[0, 1]);          // 1 track
        midi.extend_from_slice(&[0x01, 0xE0]);    // 480 ticks per beat

        // Track: MTrk
        midi.extend_from_slice(b"MTrk");
        let len = track_data.len() as u32;
        midi.push((len >> 24) as u8);
        midi.push((len >> 16) as u8);
        midi.push((len >> 8) as u8);
        midi.push(len as u8);
        midi.extend_from_slice(&track_data);

        midi
    }
}

fn write_vlq(buf: &mut Vec<u8>, mut value: u32) {
    if value == 0 {
        buf.push(0);
        return;
    }

    let mut bytes = Vec::new();
    while value > 0 {
        bytes.push((value & 0x7F) as u8);
        value >>= 7;
    }
    bytes.reverse();

    for (i, b) in bytes.iter().enumerate() {
        if i < bytes.len() - 1 {
            buf.push(b | 0x80);
        } else {
            buf.push(*b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> ExpressionFrame {
        ExpressionFrame {
            latent_speed: 0.5,
            trajectory_turn: 0.4,
            predicted_motion: Some(0.3),
            resolved_surprise: Some(0.2),
            familiarity: 0.7,
            ..ExpressionFrame::from_affect(0.4, 0.5, 0.6)
        }
    }

    /// Pitches sounding at the last half of bar `bar`.
    fn closing_pitches(c: &Composition, bar: u32) -> Vec<u8> {
        let from = bar * BAR_TICKS + BAR_TICKS / 2;
        c.notes.iter().filter(|n| n.start_tick >= from && n.start_tick < (bar + 1) * BAR_TICKS).map(|n| n.pitch).collect()
    }

    fn pcm(wav: &[u8]) -> Vec<i16> {
        wav[WAV_HEADER_BYTES..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect()
    }

    #[test]
    fn same_state_and_frame_replay_byte_identical_midi_and_wav() {
        let run = |seed: u64, frame: &ExpressionFrame| {
            let mut state = ComposerState::new(seed);
            let composition = compose_from_frame(&mut state, frame, 8);
            (composition.to_midi(), render_wav(&composition, 22_050), state)
        };
        let (midi, wav, state) = run(42, &frame());
        assert_eq!((midi.clone(), wav.clone(), state.clone()), run(42, &frame()));
        assert_ne!(midi, run(43, &frame()).0, "another seed is another piece");
        let other = ExpressionFrame { latent_speed: 0.9, ..frame() };
        assert_ne!(midi, run(42, &other).0, "the trajectory is audible");

        // A state carried over the wire replays the next step exactly.
        let restored: ComposerState = serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
        let (mut a, mut b) = (state, restored);
        let (first, second) = (compose_from_frame(&mut a, &frame(), 4), compose_from_frame(&mut b, &frame(), 4));
        assert_eq!((first.to_midi(), a), (second.to_midi(), b));

        let params = emotion_to_music(&SelfModel::new());
        assert_eq!(generate_midi_seeded(&params, 7), generate_midi_seeded(&params, 7));
        assert_ne!(generate_midi_seeded(&params, 7), generate_midi_seeded(&params, 8));
        assert!(generate_midi(&params).starts_with(b"MThd"));
    }

    #[test]
    fn motif_persists_and_follows_the_trajectory() {
        let familiar = frame();
        let mut state = ComposerState::new(5);
        compose_from_frame(&mut state, &familiar, 4);
        let motif = state.motif.clone();
        assert_eq!(motif.len(), MOTIF_NOTES);
        assert!(motif.iter().all(|d| *d <= 7));
        for _ in 0..10 {
            compose_from_frame(&mut state, &familiar, 4);
        }
        assert_eq!(state.motif, motif, "familiar ground keeps the motif");
        assert_eq!(state.phrase_position, 44);

        // Unfamiliar ground moves one note by one step per call.
        let mut wandering = state.clone();
        compose_from_frame(&mut wandering, &ExpressionFrame { familiarity: 0.1, ..familiar }, 4);
        let moved: i32 = wandering.motif.iter().zip(&motif).map(|(a, b)| (*a as i32 - *b as i32).abs()).sum();
        assert!(moved <= 1);

        // A reversal inverts the contour, speed changes the rhythm; the motif itself is untouched.
        let melody = |frame: &ExpressionFrame| {
            let mut state = ComposerState { motif: vec![0, 2, 3, 1], ..ComposerState::new(9) };
            let c = compose_from_frame(&mut state, frame, 1);
            assert_eq!(state.motif, [0, 2, 3, 1]);
            // The first three notes of a bar are the harmony voice.
            c.notes[2..].to_vec()
        };
        let dense = ExpressionFrame { energy: 1.0, familiarity: 0.5, ..familiar };
        let (slow, fast) = (ExpressionFrame { latent_speed: 0.1, ..dense }, ExpressionFrame { latent_speed: 1.5, ..dense });
        assert!(melody(&slow).len() < melody(&fast).len());
        let reversal = ExpressionFrame { trajectory_turn: 3.0, ..slow };
        let (turned, straight) = (melody(&reversal), melody(&slow));
        assert_eq!(turned[0].pitch, straight[0].pitch, "inversion pivots on the first note");
        assert!(straight[1].pitch > straight[0].pitch && turned[1].pitch < turned[0].pitch);
        // Turning back to familiar ground brings the motif back as it was.
        assert_eq!(melody(&ExpressionFrame { familiarity: 0.9, ..reversal }), melody(&ExpressionFrame { familiarity: 0.9, ..slow }));
    }

    /// Walk a format-0 file event by event; returns (note-ons, note-offs, tempo changes).
    fn midi_events(midi: &[u8]) -> (usize, usize, usize) {
        assert_eq!(&midi[..14], &[b'M', b'T', b'h', b'd', 0, 0, 0, 6, 0, 0, 0, 1, 0x01, 0xE0]);
        assert_eq!(&midi[14..18], b"MTrk");
        let track = &midi[22..];
        assert_eq!(u32::from_be_bytes(midi[18..22].try_into().unwrap()) as usize, track.len());
        let (mut i, mut on, mut off, mut tempo) = (0, 0, 0, 0);
        loop {
            while track[i] & 0x80 != 0 {
                i += 1; // delta time continues
            }
            i += 1;
            match track[i] {
                0x90 => { assert!(track[i + 1] < 128 && (1..128).contains(&track[i + 2])); on += 1; i += 3; }
                0x80 => { assert!(track[i + 1] < 128); off += 1; i += 3; }
                0xFF if track[i + 1] == 0x51 => { assert_eq!(track[i + 2], 3); tempo += 1; i += 6; }
                0xFF => { assert_eq!((&track[i + 1..i + 3], i + 3), (&[0x2F, 0x00][..], track.len())); return (on, off, tempo); }
                other => panic!("unexpected status byte {other:#x} at {i}"),
            }
        }
    }

    #[test]
    fn midi_is_well_formed_event_by_event() {
        let mut state = ComposerState::new(8);
        let mut piece = compose_from_frame(&mut state, &ExpressionFrame { resolved_surprise: Some(0.9), ..frame() }, 6);
        piece.append(&compose_from_frame(&mut state, &ExpressionFrame::from_affect(-0.7, 0.9, 1.0), 6));
        assert_eq!(midi_events(&piece.to_midi()), (piece.notes.len(), piece.notes.len(), 2));
        let (on, off, tempo) = midi_events(&generate_midi_seeded(&affect_to_music(0.5, 0.5, 0.9), 3));
        assert!(on > 0 && on == off && tempo == 1);
    }

    #[test]
    fn surprise_raises_tension_but_every_phrase_still_resolves() {
        let startled = ExpressionFrame { resolved_surprise: Some(1.0), ..frame() };
        let mut state = ComposerState::new(3);
        let mut peak = 0.0f32;
        for _ in 0..50 {
            // One phrase at a time, under permanent maximal surprise.
            let phrase = compose_from_frame(&mut state, &startled, PHRASE_BARS);
            peak = peak.max(state.tension);
            assert!(state.tension < TENSE, "released at the phrase boundary, got {}", state.tension);
            assert_eq!(state.harmonic_degree, 0);
            let tonic = affect_to_music(startled.valence, startled.arousal, startled.energy).scale[0];
            assert!(closing_pitches(&phrase, PHRASE_BARS as u32 - 1).contains(&tonic), "ends on the tonic");
            // Inside the phrase the surprise is audible: a suspended fourth, and late beats.
            let fourth = degree_pitch(&affect_to_music(0.4, 0.5, 0.6).scale, 4 - 4);
            let suspended = |n: &&Note| n.start_tick == 2 * BAR_TICKS && n.duration_ticks == BAR_TICKS / 2 - 20;
            assert_eq!(phrase.notes.iter().filter(suspended).map(|n| n.pitch).collect::<Vec<_>>(), [fourth]);
            assert!(phrase.notes.iter().any(|n| n.start_tick % TICKS_PER_BEAT == 240 && n.duration_ticks == 220));
        }
        assert!(peak > 0.0 && peak < TENSE);

        // Without surprise nothing is suspended, and old tension fades.
        let mut calm = ComposerState { tension: 1.0, ..ComposerState::new(3) };
        compose_from_frame(&mut calm, &ExpressionFrame { resolved_surprise: None, ..frame() }, 8);
        assert!(calm.tension < 0.01);
        let unmeasured = compose_from_frame(&mut ComposerState::new(3), &ExpressionFrame { resolved_surprise: None, ..frame() }, 4);
        let zero = compose_from_frame(&mut ComposerState::new(3), &ExpressionFrame { resolved_surprise: Some(0.0), ..frame() }, 4);
        assert_eq!(unmeasured, zero, "missing evidence plays as neutral");
    }

    #[test]
    fn harmony_moves_only_along_allowed_steps() {
        let mut state = ComposerState::new(1);
        let mut previous = state.harmonic_degree;
        for _ in 0..200 {
            let slot = state.phrase_position % PHRASE_BARS;
            compose_from_frame(&mut state, &frame(), 1);
            let now = state.harmonic_degree;
            let forced = slot >= PHRASE_BARS - 2;
            assert!(forced || now == previous || harmonic_options(previous).contains(&now), "{previous} -> {now}");
            previous = now;
        }
    }

    #[test]
    fn wav_is_valid_audible_and_bounded() {
        let mut state = ComposerState::new(2);
        let composition = compose_from_frame(&mut state, &frame(), 2);
        let wav = render_wav(&composition, 16_000);
        let u32_at = |i: usize| u32::from_le_bytes(wav[i..i + 4].try_into().unwrap());
        let u16_at = |i: usize| u16::from_le_bytes(wav[i..i + 2].try_into().unwrap());
        assert_eq!((&wav[0..4], &wav[8..16], &wav[36..40]), (&b"RIFF"[..], &b"WAVEfmt "[..], &b"data"[..]));
        assert_eq!(u32_at(4) as usize, wav.len() - 8);
        assert_eq!((u32_at(16), u16_at(20), u16_at(22), u32_at(24)), (16, 1, 1, 16_000));
        assert_eq!((u32_at(28), u16_at(32), u16_at(34)), (32_000, 2, 16));
        assert_eq!(u32_at(40) as usize, wav.len() - WAV_HEADER_BYTES);
        // Two bars at 110 BPM are 4.36 s, plus the release tail.
        let seconds = (wav.len() - WAV_HEADER_BYTES) as f64 / 32_000.0;
        assert!((seconds - (2.0 * 4.0 * 60.0 / 110.0 + RELEASE_SECONDS)).abs() < 0.01, "{seconds}");
        let samples = pcm(&wav);
        let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap();
        assert!(peak > 2_000 && peak < 32_767, "audible and not clipped: {peak}");
        assert!(samples.iter().filter(|s| s.unsigned_abs() > 200).count() > samples.len() / 2);
        assert_eq!(samples[0], 0, "starts from silence");

        // Sample rate and length are clamped whatever is asked for.
        assert_eq!(u32::from_le_bytes(render_wav(&composition, 1)[24..28].try_into().unwrap()), MIN_SAMPLE_RATE);
        assert_eq!(u32::from_le_bytes(render_wav(&composition, u32::MAX)[24..28].try_into().unwrap()), MAX_SAMPLE_RATE);
        let mut long = Composition::new(1);
        long.notes.push(Note { start_tick: 0, duration_ticks: u32::MAX, pitch: 255, velocity: 255 });
        long.total_ticks = u32::MAX;
        let capped = render_wav(&long, MIN_SAMPLE_RATE);
        assert_eq!(capped.len(), WAV_HEADER_BYTES + (MAX_WAV_SECONDS * MIN_SAMPLE_RATE * 2) as usize);
        assert_eq!(render_wav(&Composition::new(120), 8_000).len(), WAV_HEADER_BYTES + 2 * 720, "only the release tail");
        let mut clamped = ComposerState::new(0);
        assert_eq!(compose_from_frame(&mut clamped, &frame(), u16::MAX).total_ticks, MAX_BARS as u32 * BAR_TICKS);
        assert_eq!(compose_from_frame(&mut clamped, &frame(), 0).total_ticks, BAR_TICKS);
    }

    #[test]
    fn a_duration_ceiling_holds_at_the_final_sample_count() {
        let seconds = |wav: &[u8], rate: u32| (wav.len() - WAV_HEADER_BYTES) as f64 / (2.0 * rate as f64);
        // The release tail is part of the budget: 30 s at 120 BPM is 14 bars, not 15.
        for (tempo, limit, bars) in [
            (60, 1.0, 0), (60, 3.0, 0), (60, 4.0, 0), (60, 5.0, 1), (60, 30.0, 7),
            (120, 30.0, 14), (160, 30.0, 19), (160, 1.0, 0), (160, 2.0, 1),
            (160, 1e9, MAX_BARS), (0, 30.0, 0), (120, 0.0, 0), (120, -1.0, 0), (120, f64::NAN, 0),
        ] {
            assert_eq!(bars_within(tempo, limit), bars, "{tempo} BPM within {limit} s");
        }

        // Whole bars sized with `bars_within` fit, at any sample rate.
        for (arousal, tempo, limit) in [(0.0, 60, 30.0), (0.6, 120, 30.0), (1.0, 160, 30.0), (0.0, 60, 5.0)] {
            let frame = ExpressionFrame::from_affect(0.0, arousal, 0.5);
            assert_eq!(affect_to_music(0.0, arousal, 0.5).tempo_bpm, tempo);
            let bars = bars_within(tempo, limit);
            let mut state = ComposerState::new(1);
            let composition = compose_from_frame(&mut state, &frame, bars);
            assert_eq!(state.phrase_position, bars, "the state is what was composed");
            for rate in [8_000, 44_100] {
                let wav = render_wav_within(&composition, rate, limit);
                assert!(seconds(&wav, rate) <= limit, "{tempo} BPM: {} s", seconds(&wav, rate));
                assert_eq!(wav, render_wav(&composition, rate), "nothing had to be cut");
            }
            // One bar more would not have fitted.
            let over = compose_from_frame(&mut ComposerState::new(1), &frame, bars + 1);
            assert!(seconds(&render_wav(&over, 8_000), 8_000) > limit);
        }

        // A score longer than the ceiling is cut at the ceiling, to the sample:
        // one 4 s bar at 60 BPM never comes out as 4.09 s under a 1 s or 3 s limit.
        let bar = compose_from_frame(&mut ComposerState::new(1), &ExpressionFrame::from_affect(0.0, 0.0, 0.5), 1);
        assert!((seconds(&render_wav(&bar, 8_000), 8_000) - 4.09).abs() < 1e-3);
        for limit in [1.0, 3.0] {
            for rate in [8_000u32, 44_100] {
                let wav = render_wav_within(&bar, rate, limit);
                assert_eq!(wav.len(), WAV_HEADER_BYTES + 2 * (limit * rate as f64) as usize);
                assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize, wav.len() - WAV_HEADER_BYTES);
                assert!(seconds(&wav, rate) <= limit);
            }
        }
        for limit in [0.0, -1.0, f64::NAN] {
            assert_eq!(render_wav_within(&bar, 8_000, limit).len(), WAV_HEADER_BYTES);
        }
        assert_eq!(render_wav_within(&bar, 8_000, f64::INFINITY).len(), WAV_HEADER_BYTES, "not a limit");
        assert_eq!(render_wav_within(&bar, 8_000, 1e9), render_wav(&bar, 8_000), "the absolute ceiling still applies");
    }

    #[test]
    fn appended_sections_keep_their_own_tempo() {
        let mut state = ComposerState::new(4);
        let slow = compose_from_frame(&mut state, &ExpressionFrame::from_affect(0.0, 0.0, 0.5), 1);
        let fast = compose_from_frame(&mut state, &ExpressionFrame::from_affect(0.0, 0.6, 0.5), 1);
        let mut piece = slow.clone();
        piece.append(&fast);
        assert_eq!(piece.tempos, [(0, 60), (BAR_TICKS, 120)]);
        assert_eq!(piece.total_ticks, 2 * BAR_TICKS);
        assert!((piece.seconds_at(BAR_TICKS) - 4.0).abs() < 1e-9 && (piece.seconds_at(2 * BAR_TICKS) - 6.0).abs() < 1e-9);
        let midi = piece.to_midi();
        // 60 BPM first (1 000 000 µs per beat), 120 BPM (500 000) later in the track.
        assert_eq!(&midi[22..29], &[0x00, 0xFF, 0x51, 0x03, 0x0F, 0x42, 0x40]);
        assert!(midi[29..].windows(6).any(|w| w == [0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20]));
        assert!(midi.ends_with(&[0x00, 0xFF, 0x2F, 0x00]));
    }

    #[tokio::test]
    async fn musicgen_fails_closed_without_touching_the_weights() {
        let error = generate_musicgen("a hopeful tune", 5).await.unwrap_err();
        assert!(error.contains("CC-BY-NC-4.0") && error.contains("POST /music/render"));
        // Nothing in this module can name, fetch or load the model any more.
        let source = include_str!("music.rs");
        // (The needles are assembled here so the test does not find itself.)
        for needle in [["facebook", "musicgen-large"].join("/"), ["get", "pretrained"].join("_"), ["audio", "craft"].concat()] {
            assert!(!source.contains(&needle), "{needle}");
        }
        assert!(!source.contains(&["process", "Command"].join("::")), "no subprocess is started for music");
    }
}
