//! Speech — TTS and STT for RGW.
//!
//! TTS: text → audio (agent speaks)
//! STT: audio → text (agent listens)
//!
//! Local backends only, selected by `RGW_TTS_ENGINE`:
//!   - `disabled` (default): fails closed
//!   - `apple`: macOS `say`, a system service under Apple's own terms
//!   - `http_tts`: operator-configured local/private HTTP TTS endpoint
//!     (`RGW_TTS_URL`, OpenAI-compatible `/v1/audio/speech` JSON returning WAV,
//!     e.g., Apache-2.0 Kokoro-82M or Qwen3-TTS sidecar)
//!   - `piper`: MIT Piper CLI (`RGW_PIPER_BIN` + `RGW_PIPER_MODEL`)
//!   - `wav_tone`: a deterministic pure-Rust prosody contour (one tone per
//!     word). Not intelligible speech; for headless and offline testing.
//!
//! STT is local as well, selected by `RGW_STT_ENGINE`:
//!   - `disabled` (default): fails closed
//!   - `whisper_cpp`: the whisper.cpp command-line tool (MIT), given as an
//!     absolute path in `RGW_WHISPER_BIN`, with a local model file in
//!     `RGW_WHISPER_MODEL`. Nothing is downloaded; without both it fails closed.
//!   - `whisper`: reserved, reports that it is unimplemented.

use serde::{Deserialize, Serialize};

use crate::expression::ProsodyControls;
use crate::music::{Composition, Note};

/// Longest text accepted by a backend, in characters.
pub const MAX_SPEECH_CHARS: usize = 2000;
const DEFAULT_SAMPLE_RATE: u32 = 24_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeechConfig {
    pub tts_engine: String,      // "apple", "http_tts", "piper", "wav_tone", "disabled"
    pub stt_engine: String,      // "whisper_cpp", "disabled"
    pub voice_id: String,        // Voice to use; empty selects the backend's default
    pub sample_rate: u32,        // Audio sample rate
    /// Operator-configured HTTP TTS endpoint (for `http_tts`; never request-controlled).
    #[serde(default)]
    pub tts_url: String,
    /// Optional model identifier for `http_tts` (defaults to `"kokoro"`).
    #[serde(default)]
    pub tts_model: String,
    /// Absolute path of the Piper CLI (for `piper`).
    #[serde(default)]
    pub piper_bin: String,
    /// Absolute path of a local Piper `.onnx` model file.
    #[serde(default)]
    pub piper_model: String,
    /// Absolute path of the whisper.cpp CLI; empty leaves `whisper_cpp` closed.
    #[serde(default)]
    pub whisper_bin: String,
    /// Absolute path of a local whisper.cpp model file.
    #[serde(default)]
    pub whisper_model: String,
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            tts_engine: "disabled".into(),
            stt_engine: "disabled".into(),
            voice_id: String::new(),
            sample_rate: DEFAULT_SAMPLE_RATE,
            tts_url: String::new(),
            tts_model: String::new(),
            piper_bin: String::new(),
            piper_model: String::new(),
            whisper_bin: String::new(),
            whisper_model: String::new(),
        }
    }
}

impl SpeechConfig {
    /// `RGW_TTS_ENGINE`, `RGW_TTS_VOICE`, `RGW_TTS_URL`, `RGW_TTS_MODEL`,
    /// `RGW_PIPER_BIN`, `RGW_PIPER_MODEL`, `RGW_STT_ENGINE`, `RGW_WHISPER_BIN`,
    /// `RGW_WHISPER_MODEL` and `RGW_SPEECH_SAMPLE_RATE`. Anything unset stays
    /// at the disabled default.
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
            tts_url: value("RGW_TTS_URL").unwrap_or_default(),
            tts_model: value("RGW_TTS_MODEL").unwrap_or_default(),
            piper_bin: value("RGW_PIPER_BIN").unwrap_or_default(),
            piper_model: value("RGW_PIPER_MODEL").unwrap_or_default(),
            whisper_bin: value("RGW_WHISPER_BIN").unwrap_or_default(),
            whisper_model: value("RGW_WHISPER_MODEL").unwrap_or_default(),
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
        "http_tts" => speak_http_tts(text, config, &prosody, SPEECH_TIMEOUT, MAX_SPEECH_WAV_BYTES).await,
        "piper" => speak_piper(text, config, &prosody, SPEECH_TIMEOUT).await,
        "wav_tone" => Ok(speak_tone(text, config, &prosody)),
        "disabled" => Err("TTS disabled".into()),
        other => Err(format!("Unknown TTS engine: {}", other)),
    }
}

/// Speech-to-text: convert WAV bytes to text. A transcript says what was
/// heard, not who said it: attributing it to a listener (and not to the
/// system's own playback) is the caller's job, through an
/// `ObservationOrigin`, before anything is learned from it.
pub async fn listen(audio: &[u8], config: &SpeechConfig) -> Result<String, String> {
    match config.stt_engine.as_str() {
        "whisper_cpp" => listen_whisper_cpp(audio, config, STT_TIMEOUT).await,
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
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&path).map_err(|e| format!("Failed to create a temporary directory: {e}"))?;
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

/// Validate a configured voice identifier (bounded ASCII/alnum subset).
fn valid_voice_name(voice: &str) -> Result<&str, String> {
    if voice.chars().count() > 64 || !voice.chars().all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_' | '(' | ')')) {
        return Err("RGW_TTS_VOICE is not a valid voice name".into());
    }
    Ok(voice)
}

/// Check that returned audio begins with a standard RIFF/WAVE header.
fn validate_wav_header(audio: &[u8]) -> Result<(), String> {
    if audio.len() < crate::music::WAV_HEADER_BYTES || &audio[0..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return Err("TTS backend did not return a valid WAV file".into());
    }
    Ok(())
}

/// Map `ProsodyControls.rate_wpm` onto an OpenAI/Kokoro speed multiplier.
pub fn prosody_speed(prosody: &ProsodyControls) -> f32 {
    let wpm = prosody.clamped().rate_wpm as f32;
    (wpm / 160.0).clamp(0.75, 1.35)
}

/// Validate an operator-configured `RGW_TTS_URL` (http/https, non-empty host,
/// no embedded credentials).
fn parse_tts_url(raw: &str) -> Result<reqwest::Url, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("RGW_TTS_URL is not set".into());
    }
    let url = reqwest::Url::parse(raw).map_err(|_| "RGW_TTS_URL is not a valid URL".to_string())?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err("RGW_TTS_URL must use http or https with a host".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("RGW_TTS_URL must not embed credentials".into());
    }
    Ok(url)
}

/// Local/private HTTP TTS backend (OpenAI-compatible `/v1/audio/speech` JSON
/// returning PCM WAV — compatible with Kokoro-82M CPU ONNX and Qwen3-TTS).
async fn speak_http_tts(
    text: &str,
    config: &SpeechConfig,
    prosody: &ProsodyControls,
    timeout: std::time::Duration,
    max_bytes: u64,
) -> Result<Vec<u8>, String> {
    let url = parse_tts_url(&config.tts_url)?;
    let voice = valid_voice_name(config.voice_id.as_str())?;
    let model = if config.tts_model.is_empty() { "kokoro" } else { config.tts_model.as_str() };
    let body = serde_json::json!({
        "model": model,
        "input": text,
        "voice": if voice.is_empty() { "af_heart" } else { voice },
        "response_format": "wav",
        "speed": prosody_speed(prosody),
    });
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .build()
        .map_err(|e| format!("Failed to construct HTTP TTS client: {e}"))?;
    let mut resp = client
        .post(url)
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("HTTP TTS request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP TTS returned status {}", resp.status().as_u16()));
    }
    if let Some(len) = resp.content_length()
        && len > max_bytes
    {
        return Err(format!("audio output of {len} bytes exceeds the {max_bytes} byte limit"));
    }
    let mut audio = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|e| format!("HTTP TTS read failed: {e}"))? {
        if audio.len() as u64 + chunk.len() as u64 > max_bytes {
            return Err(format!("audio output exceeds the {max_bytes} byte limit"));
        }
        audio.extend_from_slice(&chunk);
    }
    validate_wav_header(&audio)?;
    Ok(audio)
}

/// Piper CLI TTS backend (MIT): text is passed strictly on stdin so hostile
/// strings can never become CLI flags; temp directory is removed on drop.
async fn speak_piper(
    text: &str,
    config: &SpeechConfig,
    prosody: &ProsodyControls,
    timeout: std::time::Duration,
) -> Result<Vec<u8>, String> {
    use tokio::io::AsyncWriteExt;
    let bin = local_file(&config.piper_bin, "RGW_PIPER_BIN")?;
    let model = local_file(&config.piper_model, "RGW_PIPER_MODEL")?;
    let dir = audio_temp_dir()?;
    let output = dir.0.join("speech.wav");
    let length_scale = format!("{:.3}", (1.0 / prosody_speed(prosody)).clamp(0.70, 1.40));
    let mut command = tokio::process::Command::new(bin);
    command
        .args([
            "--model", &model.to_string_lossy(),
            "--output_file", &output.to_string_lossy(),
            "--length_scale", &length_scale,
        ])
        .current_dir(&dir.0)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| format!("piper command failed: {e}"))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(text.as_bytes()).await.map_err(|e| format!("piper stdin failed: {e}"))?;
        let _ = stdin.shutdown().await;
    }
    match tokio::time::timeout(timeout, child.wait()).await {
        Err(_) => return Err(format!("piper command timed out after {} s", timeout.as_secs())),
        Ok(Err(e)) => return Err(format!("piper command failed: {e}")),
        Ok(Ok(status)) if !status.success() => return Err("piper command returned non-zero".into()),
        Ok(Ok(_)) => {}
    }
    let size = tokio::fs::metadata(&output).await.map_err(|e| format!("Failed to read audio: {e}"))?.len();
    if size > MAX_SPEECH_WAV_BYTES {
        return Err(format!("audio output of {size} bytes exceeds the {MAX_SPEECH_WAV_BYTES} byte limit"));
    }
    use tokio::io::AsyncReadExt;
    let file = tokio::fs::File::open(&output).await.map_err(|e| format!("Failed to read audio: {e}"))?;
    let mut audio = Vec::with_capacity(size as usize);
    file.take(MAX_SPEECH_WAV_BYTES + 1).read_to_end(&mut audio).await.map_err(|e| format!("Failed to read audio: {e}"))?;
    if audio.len() as u64 > MAX_SPEECH_WAV_BYTES {
        return Err(format!("audio output exceeds the {MAX_SPEECH_WAV_BYTES} byte limit"));
    }
    validate_wav_header(&audio)?;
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

/// Longest a transcription may run.
const STT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);
/// Largest audio accepted for transcription: five minutes of 16 kHz 16-bit mono.
pub const MAX_STT_AUDIO_BYTES: usize = 2 * 16_000 * 300 + 4096;
/// Largest transcript read back from the backend.
pub const MAX_STT_TEXT_BYTES: u64 = 8 * 1024;

/// An operator-supplied path the STT backend may use: absolute (so it can
/// never be read as a flag or looked up on `PATH`) and an existing file.
fn local_file(path: &str, name: &str) -> Result<std::path::PathBuf, String> {
    if path.is_empty() {
        return Err(format!("{name} is not set"));
    }
    let path = std::path::PathBuf::from(path);
    if !path.is_absolute() {
        return Err(format!("{name} must be an absolute path"));
    }
    if !path.is_file() {
        return Err(format!("{name} does not name a file"));
    }
    Ok(path)
}

/// Arguments for the whisper.cpp CLI: model, input file, no timestamps and
/// nothing printed but the transcript. Every value is a path chosen by the
/// operator or by this process; nothing from a request becomes an argument.
fn whisper_cpp_args(model: &std::path::Path, input: &std::path::Path) -> Vec<std::ffi::OsString> {
    vec!["-m".into(), model.into(), "-f".into(), input.into(), "-nt".into(), "-np".into()]
}

/// Run a backend that prints text, within `timeout`, reading at most
/// [`MAX_STT_TEXT_BYTES`] of it. The process is killed when the time is up,
/// when it prints more than that, or when the caller goes away.
async fn text_output(mut command: tokio::process::Command, timeout: std::time::Duration) -> Result<String, String> {
    use tokio::io::AsyncReadExt;
    let name = command.as_std().get_program().to_string_lossy().into_owned();
    command
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| format!("{name} command failed: {e}"))?;
    let stdout = child.stdout.take().ok_or_else(|| format!("{name} command has no output"))?;
    let run = async {
        let mut text = Vec::new();
        stdout.take(MAX_STT_TEXT_BYTES + 1).read_to_end(&mut text).await.map_err(|e| format!("Failed to read transcript: {e}"))?;
        if text.len() as u64 > MAX_STT_TEXT_BYTES {
            return Err(format!("transcript exceeds the {MAX_STT_TEXT_BYTES} byte limit"));
        }
        match child.wait().await {
            Err(e) => Err(format!("{name} command failed: {e}")),
            Ok(status) if !status.success() => Err(format!("{name} command returned non-zero")),
            Ok(_) => Ok(String::from_utf8_lossy(&text).trim().to_string()),
        }
    };
    // Dropping `run` on timeout or on an oversized transcript drops the
    // child, and kill_on_drop ends the process.
    match tokio::time::timeout(timeout, run).await {
        Err(_) => Err(format!("{name} command timed out after {} s", timeout.as_secs())),
        Ok(result) => result,
    }
}

/// whisper.cpp through its command-line tool. The audio is written to a
/// private temporary directory that is removed however the call ends; the
/// tool is run directly, never through a shell.
async fn listen_whisper_cpp(audio: &[u8], config: &SpeechConfig, timeout: std::time::Duration) -> Result<String, String> {
    if audio.is_empty() || audio.len() > MAX_STT_AUDIO_BYTES {
        return Err(format!("audio must be 1..={MAX_STT_AUDIO_BYTES} bytes"));
    }
    if audio.len() < crate::music::WAV_HEADER_BYTES || &audio[0..4] != b"RIFF" || &audio[8..12] != b"WAVE" {
        return Err("audio must be a WAV file".into());
    }
    let bin = local_file(&config.whisper_bin, "RGW_WHISPER_BIN")?;
    let model = local_file(&config.whisper_model, "RGW_WHISPER_MODEL")?;
    let dir = audio_temp_dir()?;
    let input = dir.0.join("input.wav");
    tokio::fs::write(&input, audio).await.map_err(|e| format!("Failed to write audio: {e}"))?;
    let mut command = tokio::process::Command::new(bin);
    command.args(whisper_cpp_args(&model, &input)).current_dir(&dir.0);
    text_output(command, timeout).await
}

/// Whisper STT (placeholder — use the `whisper_cpp` engine)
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
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&dir.0).unwrap().permissions().mode() & 0o777, 0o700);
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

    /// A stand-in for the whisper.cpp CLI: a shell script in a directory of
    /// its own, removed with it.
    #[cfg(unix)]
    fn whisper_stub(script: &str) -> (AudioTempDir, SpeechConfig) {
        use std::os::unix::fs::PermissionsExt;
        let dir = audio_temp_dir().unwrap();
        let (bin, model) = (dir.0.join("whisper-cli"), dir.0.join("ggml-stub.bin"));
        std::fs::write(&bin, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::write(&model, b"stub").unwrap();
        let stub = SpeechConfig {
            stt_engine: "whisper_cpp".into(),
            whisper_bin: bin.to_string_lossy().into_owned(),
            whisper_model: model.to_string_lossy().into_owned(),
            ..SpeechConfig::default()
        };
        (dir, stub)
    }

    fn silent_wav() -> Vec<u8> {
        crate::music::render_wav(&Composition::new(120), 8000)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn whisper_cpp_transcribes_through_a_stub_and_always_cleans_up() {
        // The stub records its arguments and working directory beside
        // itself, checks that its input is the WAV it was given, and prints
        // a transcript padded with whitespace.
        let (dir, stub) = whisper_stub(
            r#"here=$(dirname "$0")
printf '%s\n' "$@" > "$here/args"
pwd -P > "$here/cwd"
head -c 4 "$4" | grep -q RIFF || exit 9
printf '  Play aurora.\n\n'"#,
        );
        let audio = silent_wav();
        assert_eq!(listen(&audio, &stub).await.as_deref(), Ok("Play aurora."));

        let args = std::fs::read_to_string(dir.0.join("args")).unwrap();
        let args: Vec<&str> = args.lines().collect();
        assert_eq!(args.len(), 6, "{args:?}");
        assert_eq!((args[0], args[1], args[2], args[4], args[5]), ("-m", stub.whisper_model.as_str(), "-f", "-nt", "-np"));
        let input = std::path::Path::new(args[3]);
        assert!(input.is_absolute() && input.ends_with("input.wav"));
        let run_dir = input.parent().unwrap();
        assert_ne!(run_dir, dir.0, "the audio gets a private directory of its own");
        assert!(!run_dir.exists() && !input.exists(), "removed after success");

        // Failure and timeout: an error, and the directory is gone again.
        let cwd = |dir: &AudioTempDir| std::path::PathBuf::from(std::fs::read_to_string(dir.0.join("cwd")).unwrap().trim());
        let (dir, failing) = whisper_stub("pwd -P > \"$(dirname \"$0\")/cwd\"\necho partial\nexit 3");
        assert!(listen(&audio, &failing).await.unwrap_err().contains("non-zero"));
        assert!(!cwd(&dir).exists(), "removed after failure");
        let (dir, hanging) = whisper_stub("pwd -P > \"$(dirname \"$0\")/cwd\"\nsleep 30");
        let started = std::time::Instant::now();
        let timed_out = listen_whisper_cpp(&audio, &hanging, std::time::Duration::from_millis(500)).await;
        assert!(timed_out.unwrap_err().contains("timed out") && started.elapsed() < std::time::Duration::from_secs(10));
        assert!(!cwd(&dir).exists(), "removed after timeout");

        // A backend that never stops talking is cut off at the limit.
        let (_dir, flooding) = whisper_stub("while :; do echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; done");
        assert!(listen(&audio, &flooding).await.unwrap_err().contains("byte limit"));
    }

    #[tokio::test]
    async fn whisper_cpp_fails_closed_without_a_binary_a_model_or_valid_audio() {
        let audio = silent_wav();
        let engine = |bin: &str, model: &str| SpeechConfig {
            stt_engine: "whisper_cpp".into(),
            whisper_bin: bin.into(),
            whisper_model: model.into(),
            ..SpeechConfig::default()
        };
        // Selected by name alone: both paths are still required.
        let unset = config(&[("RGW_STT_ENGINE", "whisper_cpp")]);
        assert_eq!((unset.whisper_bin.as_str(), unset.whisper_model.as_str()), ("", ""));
        assert_eq!(listen(&audio, &unset).await.unwrap_err(), "RGW_WHISPER_BIN is not set");
        let from_env = config(&[
            ("RGW_STT_ENGINE", " Whisper_CPP "),
            ("RGW_WHISPER_BIN", " /opt/whisper-cli "),
            ("RGW_WHISPER_MODEL", "/opt/ggml-base.bin"),
        ]);
        assert_eq!(
            (from_env.stt_engine.as_str(), from_env.whisper_bin.as_str(), from_env.whisper_model.as_str()),
            ("whisper_cpp", "/opt/whisper-cli", "/opt/ggml-base.bin")
        );
        // Paths alone select nothing.
        assert_eq!(listen(&audio, &SpeechConfig { whisper_bin: "/bin/sh".into(), ..SpeechConfig::default() }).await.unwrap_err(), "STT disabled");

        // A real file stands for whichever path is not under test.
        let dir = audio_temp_dir().unwrap();
        let file = dir.0.join("present");
        std::fs::write(&file, b"x").unwrap();
        let present = file.to_string_lossy().into_owned();
        let missing = dir.0.join("missing").to_string_lossy().into_owned();
        let directory = dir.0.to_string_lossy().into_owned();
        for (bin, model, expected) in [
            (present.as_str(), "", "RGW_WHISPER_MODEL is not set"),
            (present.as_str(), missing.as_str(), "RGW_WHISPER_MODEL does not name a file"),
            (missing.as_str(), present.as_str(), "RGW_WHISPER_BIN does not name a file"),
            // Relative names are refused: no PATH lookup, and never a flag.
            ("whisper-cli", present.as_str(), "RGW_WHISPER_BIN must be an absolute path"),
            (present.as_str(), "--model=x", "RGW_WHISPER_MODEL must be an absolute path"),
            (present.as_str(), directory.as_str(), "RGW_WHISPER_MODEL does not name a file"),
        ] {
            assert_eq!(listen(&audio, &engine(bin, model)).await.unwrap_err(), expected);
        }

        // Audio is bounded and must be WAV, before any path is looked at.
        let unchecked = engine("", "");
        assert!(listen(&[], &unchecked).await.unwrap_err().contains("bytes"));
        assert!(listen(&vec![0u8; MAX_STT_AUDIO_BYTES + 1], &unchecked).await.unwrap_err().contains("bytes"));
        assert_eq!(listen(&[b'x'; 64], &unchecked).await.unwrap_err(), "audio must be a WAV file");
        assert_eq!(listen(b"RIFF", &unchecked).await.unwrap_err(), "audio must be a WAV file");

        let args = whisper_cpp_args(std::path::Path::new("/models/ggml-base.bin"), std::path::Path::new("/tmp/run/input.wav"));
        assert_eq!(args, ["-m", "/models/ggml-base.bin", "-f", "/tmp/run/input.wav", "-nt", "-np"]);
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
    #[test]
    fn audio_directories_are_exclusive_and_cleaned_up() {
        let first = audio_temp_dir().unwrap();
        let second = audio_temp_dir().unwrap();
        let path = first.0.as_path().to_owned();
        assert_ne!(path, second.0.as_path());
        assert!(path.is_dir());
        drop(first);
        assert!(!path.exists());
        assert!(second.0.as_path().is_dir());
    }

    #[tokio::test]
    async fn http_tts_sends_prosody_validates_wav_and_blocks_redirects_and_oversize() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        // Missing/invalid URLs fail closed before any network I/O.
        assert_eq!(speak("hello", &config(&[("RGW_TTS_ENGINE", "http_tts")]), None).await.unwrap_err(), "RGW_TTS_URL is not set");
        assert!(speak("hello", &config(&[("RGW_TTS_ENGINE", "http_tts"), ("RGW_TTS_URL", "ftp://127.0.0.1/tts")]), None).await.is_err());
        assert!(speak("hello", &config(&[("RGW_TTS_ENGINE", "http_tts"), ("RGW_TTS_URL", "http://user:pass@127.0.0.1/tts")]), None).await.is_err());

        let wav = silent_wav();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let received = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let rec_clone = received.clone();
        let wav_clone = wav.clone();
        let server = tokio::spawn(async move {
            for mode in ["ok", "non_wav", "redirect", "oversize"] {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                if mode == "ok" {
                    *rec_clone.lock().unwrap() = req;
                    let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", wav_clone.len());
                    sock.write_all(hdr.as_bytes()).await.unwrap();
                    sock.write_all(&wav_clone).await.unwrap();
                } else if mode == "non_wav" {
                    sock.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\nnot-a-wave").await.unwrap();
                } else if mode == "redirect" {
                    sock.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://169.254.169.254/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await.unwrap();
                } else {
                    let big = vec![b'x'; 512];
                    let hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", big.len());
                    sock.write_all(hdr.as_bytes()).await.unwrap();
                    sock.write_all(&big).await.unwrap();
                }
            }
        });

        let cfg = config(&[
            ("RGW_TTS_ENGINE", "http_tts"),
            ("RGW_TTS_URL", &format!("http://{addr}/v1/audio/speech")),
            ("RGW_TTS_VOICE", "bm_fable"),
            ("RGW_TTS_MODEL", "kokoro"),
        ]);
        let fast = ProsodyControls { rate_wpm: 200, ..ProsodyControls::default() };
        let got = speak("First words.", &cfg, Some(&fast)).await.unwrap();
        assert_eq!(got, wav);
        let raw_req = received.lock().unwrap().clone();
        assert!(raw_req.contains("\"voice\":\"bm_fable\""));
        assert!(raw_req.contains("\"model\":\"kokoro\""));
        assert!(raw_req.contains("\"input\":\"First words.\""));
        assert!(raw_req.contains("\"speed\":1.25"));

        assert!(speak("bad", &cfg, None).await.unwrap_err().contains("valid WAV"));
        assert!(speak("redir", &cfg, None).await.unwrap_err().contains("status 302"));
        assert!(speak_http_tts("big", &cfg, &ProsodyControls::default(), SPEECH_TIMEOUT, 128).await.unwrap_err().contains("byte limit"));
        server.await.unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn audio_command_releases_the_caller_on_timeout() {
        let mut command = tokio::process::Command::new("sleep");
        command.arg("3");
        assert_eq!(
            audio_output(command, &audio_temp_dir().unwrap().0.join("speech.wav"), std::time::Duration::from_millis(25)).await.unwrap_err(),
            "sleep command timed out after 0 s",
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn piper_reads_text_on_stdin_validates_wav_and_cleans_up() {
        use std::os::unix::fs::PermissionsExt;
        let dir = audio_temp_dir().unwrap();
        let (bin, model) = (dir.0.join("piper"), dir.0.join("voice.onnx"));
        let wav = silent_wav();
        let wav_path = dir.0.join("fixture.wav");
        std::fs::write(&wav_path, &wav).unwrap();
        let script = format!(
            "#!/bin/sh\nhere=$(dirname \"$0\")\ncat > \"$here/stdin\"\nprintf '%s\\n' \"$@\" > \"$here/args\"\ncp '{}' \"$4\"\n",
            wav_path.display()
        );
        std::fs::write(&bin, script).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::write(&model, b"stub").unwrap();
        let cfg = SpeechConfig {
            tts_engine: "piper".into(),
            piper_bin: bin.to_string_lossy().into_owned(),
            piper_model: model.to_string_lossy().into_owned(),
            ..SpeechConfig::default()
        };
        let out = speak("--model /etc/passwd hello", &cfg, None).await.unwrap();
        assert_eq!(out, wav);
        assert_eq!(std::fs::read_to_string(dir.0.join("stdin")).unwrap(), "--model /etc/passwd hello");
    }
}
