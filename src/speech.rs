//! Speech — TTS and STT for RGW.
//!
//! TTS: text → audio (agent speaks)
//! STT: audio → text (agent listens)
//!
//! Local backends only, selected by `RGW_TTS_ENGINE`:
//!   - `disabled` (default): fails closed
//!   - `apple`: macOS `say`, a system service under Apple's own terms
//!   - `wav_tone`: a deterministic pure-Rust prosody contour (one tone per
//!     word). Not intelligible speech; for headless and offline testing.
//!
//! There is no working STT yet: `whisper` reports that it is unimplemented.

use serde::{Deserialize, Serialize};

use crate::expression::ProsodyControls;
use crate::music::{Composition, Note};

/// Longest text accepted by a backend, in characters.
pub const MAX_SPEECH_CHARS: usize = 2000;
const DEFAULT_SAMPLE_RATE: u32 = 24_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechConfig {
    pub tts_engine: String,      // "apple", "wav_tone", "disabled"
    pub stt_engine: String,      // "whisper", "disabled"
    pub voice_id: String,        // Voice to use; empty selects the backend's default
    pub sample_rate: u32,        // Audio sample rate
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            tts_engine: "disabled".into(),
            stt_engine: "disabled".into(),
            voice_id: String::new(),
            sample_rate: DEFAULT_SAMPLE_RATE,
        }
    }
}

impl SpeechConfig {
    /// `RGW_TTS_ENGINE`, `RGW_TTS_VOICE`, `RGW_STT_ENGINE` and
    /// `RGW_SPEECH_SAMPLE_RATE`. Anything unset stays at the disabled default.
    pub fn from_env() -> Self {
        Self::parse(|name| std::env::var(name).ok())
    }

    fn parse(get: impl Fn(&str) -> Option<String>) -> Self {
        let value = |name: &str| get(name).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let engine = |name: &str| value(name).map_or_else(|| "disabled".into(), |v| v.to_ascii_lowercase());
        Self {
            tts_engine: engine("RGW_TTS_ENGINE"),
            stt_engine: engine("RGW_STT_ENGINE"),
            voice_id: value("RGW_TTS_VOICE").unwrap_or_default(),
            sample_rate: value("RGW_SPEECH_SAMPLE_RATE")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(DEFAULT_SAMPLE_RATE)
                .clamp(crate::music::MIN_SAMPLE_RATE, crate::music::MAX_SAMPLE_RATE),
        }
    }
}

/// Text-to-speech: convert text to WAV bytes, delivered with `prosody`
/// (neutral when `None`).
pub async fn speak(text: &str, config: &SpeechConfig, prosody: Option<&ProsodyControls>) -> Result<Vec<u8>, String> {
    let text = text.trim();
    if text.is_empty() || text.chars().count() > MAX_SPEECH_CHARS {
        return Err(format!("text must be 1..={MAX_SPEECH_CHARS} characters"));
    }
    let prosody = prosody.copied().unwrap_or_default().clamped();
    match config.tts_engine.as_str() {
        "apple" => speak_apple(text, config, &prosody).await,
        "wav_tone" => Ok(speak_tone(text, config, &prosody)),
        "disabled" => Err("TTS disabled".into()),
        other => Err(format!("Unknown TTS engine: {}", other)),
    }
}

/// Speech-to-text: convert audio bytes to text.
pub async fn listen(audio: &[u8], config: &SpeechConfig) -> Result<String, String> {
    match config.stt_engine.as_str() {
        "whisper" => listen_whisper(audio).await,
        "disabled" => Err("STT disabled".into()),
        other => Err(format!("Unknown STT engine: {}", other)),
    }
}

/// Arguments for `say`. The text is one argument after `--`: never a flag,
/// never interpreted by a shell. Rate is the only prosody control `say`
/// takes as a flag; pitch, pause and intensity are not applied by it.
fn apple_args(text: &str, config: &SpeechConfig, prosody: &ProsodyControls, output: &str) -> Result<Vec<String>, String> {
    let voice = config.voice_id.as_str();
    if voice.chars().count() > 64 || !voice.chars().all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '(' | ')')) {
        return Err("RGW_TTS_VOICE is not a valid voice name".into());
    }
    let mut args = vec!["-o".to_string(), output.to_string(), format!("--data-format=LEI16@{}", config.sample_rate)];
    if !voice.is_empty() {
        args.extend(["-v".to_string(), voice.to_string()]);
    }
    args.extend(["-r".to_string(), prosody.clamped().rate_wpm.to_string(), "--".to_string(), text.to_string()]);
    Ok(args)
}

/// Longest a speech backend process may run.
const SPEECH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
/// Largest backend output read into memory: ten minutes of 48 kHz 16-bit mono.
pub const MAX_SPEECH_WAV_BYTES: u64 = 2 * 48_000 * 600 + 4096;

/// A private directory for one backend run, removed when dropped: on
/// success, on error, on timeout, and when the request is cancelled.
struct AudioTempDir(std::path::PathBuf);

impl Drop for AudioTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn audio_temp_dir() -> Result<AudioTempDir, String> {
    let path = std::env::temp_dir().join(format!("rgw_speech_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&path).map_err(|e| format!("Failed to create a temporary directory: {e}"))?;
    Ok(AudioTempDir(path))
}

/// Run a backend that writes audio to `output`, within `timeout`, and read
/// back at most [`MAX_SPEECH_WAV_BYTES`]. The process is killed when the
/// time is up or the caller goes away.
async fn audio_output(
    mut command: tokio::process::Command,
    output: &std::path::Path,
    timeout: std::time::Duration,
) -> Result<Vec<u8>, String> {
    let name = command.as_std().get_program().to_string_lossy().into_owned();
    command.stdin(std::process::Stdio::null()).kill_on_drop(true);
    match tokio::time::timeout(timeout, command.status()).await {
        Err(_) => return Err(format!("{name} command timed out after {} s", timeout.as_secs())),
        Ok(Err(e)) => return Err(format!("{name} command failed: {e}")),
        Ok(Ok(status)) if !status.success() => return Err(format!("{name} command returned non-zero")),
        Ok(Ok(_)) => {}
    }
    let size = tokio::fs::metadata(output).await.map_err(|e| format!("Failed to read audio: {e}"))?.len();
    if size > MAX_SPEECH_WAV_BYTES {
        return Err(format!("audio output of {size} bytes exceeds the {MAX_SPEECH_WAV_BYTES} byte limit"));
    }
    // Bounded again while reading, should the file still be growing.
    use tokio::io::AsyncReadExt;
    let file = tokio::fs::File::open(output).await.map_err(|e| format!("Failed to read audio: {e}"))?;
    let mut audio = Vec::with_capacity(size as usize);
    file.take(MAX_SPEECH_WAV_BYTES + 1).read_to_end(&mut audio).await.map_err(|e| format!("Failed to read audio: {e}"))?;
    if audio.len() as u64 > MAX_SPEECH_WAV_BYTES {
        return Err(format!("audio output exceeds the {MAX_SPEECH_WAV_BYTES} byte limit"));
    }
    Ok(audio)
}

/// Apple TTS via `say` command (macOS only, zero dependencies)
async fn speak_apple(text: &str, config: &SpeechConfig, prosody: &ProsodyControls) -> Result<Vec<u8>, String> {
    if !cfg!(target_os = "macos") {
        return Err("the apple TTS engine needs macOS".into());
    }
    let dir = audio_temp_dir()?;
    let output = dir.0.join("speech.wav");
    let mut command = tokio::process::Command::new("say");
    command.args(apple_args(text, config, prosody, &output.to_string_lossy())?);
    audio_output(command, &output, SPEECH_TIMEOUT).await
}

/// One tone per word, shaped by the prosody controls: rate sets the beat,
/// pitch shift the register, intensity the loudness, and a sentence end
/// takes the pause. The same text and controls give the same bytes.
fn speak_tone(text: &str, config: &SpeechConfig, prosody: &ProsodyControls) -> Vec<u8> {
    const BEAT: u32 = 480;
    let mut contour = Composition::new(prosody.rate_wpm);
    let pause = (prosody.pause_ms as u64 * prosody.rate_wpm as u64 * BEAT as u64 / 60_000) as u32;
    let mut tick = 0u32;
    for word in text.split_whitespace() {
        // FNV-1a: a stable per-word step, so a phrase keeps its contour.
        let hash = word.bytes().fold(0x811C_9DC5u32, |h, b| (h ^ b as u32).wrapping_mul(0x0100_0193));
        contour.notes.push(Note {
            start_tick: tick,
            duration_ticks: BEAT * 3 / 4,
            pitch: (57.0 + prosody.pitch_shift.round() + (hash % 5) as f32) as u8,
            velocity: (40.0 + 80.0 * prosody.intensity) as u8,
        });
        tick += BEAT;
        if word.ends_with(['.', '!', '?']) {
            tick += pause;
        }
    }
    contour.total_ticks = tick;
    crate::music::render_wav(&contour, config.sample_rate)
}

/// Whisper STT (placeholder — needs whisper.cpp integration)
async fn listen_whisper(_audio: &[u8]) -> Result<String, String> {
    Err("Whisper STT not yet implemented — needs whisper.cpp integration".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(pairs: &[(&str, &str)]) -> SpeechConfig {
        SpeechConfig::parse(|name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.to_string()))
    }

    #[test]
    fn config_is_disabled_unless_asked_for() {
        assert_eq!(config(&[]), SpeechConfig::default());
        assert_eq!(config(&[("RGW_TTS_ENGINE", "  "), ("RGW_SPEECH_SAMPLE_RATE", "fast")]), SpeechConfig::default());
        let set = config(&[
            ("RGW_TTS_ENGINE", " Apple "),
            ("RGW_TTS_VOICE", "Samantha"),
            ("RGW_STT_ENGINE", "whisper"),
            ("RGW_SPEECH_SAMPLE_RATE", "16000"),
        ]);
        assert_eq!((set.tts_engine.as_str(), set.voice_id.as_str()), ("apple", "Samantha"));
        assert_eq!((set.stt_engine.as_str(), set.sample_rate), ("whisper", 16_000));
        assert_eq!(config(&[("RGW_SPEECH_SAMPLE_RATE", "9999999")]).sample_rate, crate::music::MAX_SAMPLE_RATE);
    }

    #[tokio::test]
    async fn disabled_unknown_and_unbounded_requests_fail_closed() {
        let tone = config(&[("RGW_TTS_ENGINE", "wav_tone")]);
        assert_eq!(speak("hello", &SpeechConfig::default(), None).await.unwrap_err(), "TTS disabled");
        assert!(speak("hello", &config(&[("RGW_TTS_ENGINE", "cloud")]), None).await.unwrap_err().contains("Unknown"));
        assert!(speak("   ", &tone, None).await.is_err());
        assert!(speak(&"x".repeat(MAX_SPEECH_CHARS + 1), &tone, None).await.is_err());
        assert!(listen(&[], &tone).await.is_err());
        assert!(listen(&[], &config(&[("RGW_STT_ENGINE", "whisper")])).await.unwrap_err().contains("not yet implemented"));
    }

    #[tokio::test]
    async fn tone_backend_is_deterministic_and_follows_prosody() {
        let tone = config(&[("RGW_TTS_ENGINE", "wav_tone"), ("RGW_SPEECH_SAMPLE_RATE", "8000")]);
        let text = "I remember Friday. The newer information says Monday.";
        let neutral = speak(text, &tone, None).await.unwrap();
        assert_eq!(&neutral[0..4], b"RIFF");
        assert_eq!(neutral, speak(text, &tone, Some(&ProsodyControls::default())).await.unwrap());
        assert!(neutral[crate::music::WAV_HEADER_BYTES..].iter().any(|b| *b != 0));

        let slow = ProsodyControls { rate_wpm: 100, ..ProsodyControls::default() };
        let hesitant = ProsodyControls { pause_ms: 900, ..ProsodyControls::default() };
        assert!(speak(text, &tone, Some(&slow)).await.unwrap().len() > neutral.len());
        assert!(speak(text, &tone, Some(&hesitant)).await.unwrap().len() > neutral.len());
        let raised = ProsodyControls { pitch_shift: 4.0, ..ProsodyControls::default() };
        let higher = speak(text, &tone, Some(&raised)).await.unwrap();
        assert!(higher.len() == neutral.len() && higher != neutral);
    }

    /// Runs the real `say` (to a file; nothing is played). Opt in with
    /// `cargo test --lib apple_backend -- --ignored`.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    #[ignore = "runs the macOS say command"]
    async fn apple_backend_writes_wav_and_treats_flag_like_text_as_text() {
        let apple = config(&[("RGW_TTS_ENGINE", "apple"), ("RGW_SPEECH_SAMPLE_RATE", "16000")]);
        let slow = ProsodyControls { rate_wpm: 120, ..ProsodyControls::default() };
        let audio = speak("-o /tmp/rgw_must_not_exist.wav hello", &apple, Some(&slow)).await.unwrap();
        assert_eq!((&audio[0..4], &audio[8..12]), (&b"RIFF"[..], &b"WAVE"[..]));
        assert!(audio.len() > 16_000 && !std::path::Path::new("/tmp/rgw_must_not_exist.wav").exists());
        let fast = ProsodyControls { rate_wpm: 240, ..slow };
        assert!(speak("-o /tmp/rgw_must_not_exist.wav hello", &apple, Some(&fast)).await.unwrap().len() < audio.len());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn backend_runs_are_timed_out_and_their_temporary_files_always_removed() {
        let dir = audio_temp_dir().unwrap();
        let (path, output) = (dir.0.clone(), dir.0.join("speech.wav"));
        let shell = |script: &str| {
            let mut command = tokio::process::Command::new("sh");
            command.args(["-c", script, "sh"]).arg(&output);
            command
        };
        let written = audio_output(shell("printf RIFF > \"$1\""), &output, SPEECH_TIMEOUT).await;
        assert_eq!(written.as_deref(), Ok(&b"RIFF"[..]));
        let slow = audio_output(shell("sleep 30"), &output, std::time::Duration::from_millis(50)).await;
        assert!(slow.unwrap_err().contains("timed out"));
        assert!(audio_output(shell("exit 3"), &output, SPEECH_TIMEOUT).await.unwrap_err().contains("non-zero"));
        assert!(audio_output(shell("rm -f \"$1\""), &output, SPEECH_TIMEOUT).await.unwrap_err().contains("read audio"));

        // Cancelled mid-run (the future is dropped): the directory still goes.
        let cancelled = async {
            let _dir = dir;
            audio_output(shell("printf RIFF > \"$1\"; sleep 30"), &output, SPEECH_TIMEOUT).await
        };
        assert!(tokio::time::timeout(std::time::Duration::from_millis(300), cancelled).await.is_err());
        assert!(!path.exists(), "removed on cancellation");
    }

    #[test]
    fn apple_arguments_keep_text_out_of_the_flags() {
        let apple = config(&[("RGW_TTS_ENGINE", "apple"), ("RGW_TTS_VOICE", "Samantha")]);
        let hostile = "-o /tmp/x; rm -rf ~ $(id) `id`";
        let fast = ProsodyControls { rate_wpm: 9000, ..ProsodyControls::default() };
        let args = apple_args(hostile, &apple, &fast, "/tmp/out.wav").unwrap();
        assert_eq!(args, [
            "-o", "/tmp/out.wav", "--data-format=LEI16@24000", "-v", "Samantha",
            "-r", &crate::expression::MAX_RATE_WPM.to_string(), "--", hostile,
        ]);
        // Default voice: no -v at all. A voice that is not a name is refused.
        let args = apple_args("hi", &config(&[]), &ProsodyControls::default(), "/tmp/out.wav").unwrap();
        assert!(!args.contains(&"-v".to_string()) && args[args.len() - 2] == "--");
        assert!(apple_args("hi", &config(&[("RGW_TTS_VOICE", "--file=/etc/passwd")]), &fast, "/tmp/o.wav").is_err());
    }
}
