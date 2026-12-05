//! Speech — TTS and STT for RGW.
//!
//! TTS: text → audio
//! STT: audio → text
//!
//! Backends (planned):
//!   - Apple TTS (macOS native, free, low latency)
//!   - Coqui TTS (open source, custom voice cloning)
//!   - Whisper (OpenAI STT, runs locally via whisper.cpp)
//!   - Cloud: Google TTS, ElevenLabs (higher quality, costs money)

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechConfig {
    pub tts_engine: String,      // "apple", "coqui", "elevenlabs", "disabled"
    pub stt_engine: String,      // "whisper", "disabled"
    pub voice_id: String,        // Voice to use
    pub sample_rate: u32,        // Audio sample rate
}

impl Default for SpeechConfig {
    fn default() -> Self {
        Self {
            tts_engine: "disabled".into(),
            stt_engine: "disabled".into(),
            voice_id: "default".into(),
            sample_rate: 24000,
        }
    }
}

/// Text-to-speech: convert text to audio bytes.
pub async fn speak(text: &str, config: &SpeechConfig) -> Result<Vec<u8>, String> {
    match config.tts_engine.as_str() {
        "apple" => speak_apple(text).await,
        "elevenlabs" => Err("ElevenLabs TTS not yet implemented".into()),
        "coqui" => Err("Coqui TTS not yet implemented".into()),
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

pub(crate) fn audio_temp_dir() -> Result<tempfile::TempDir, String> {
    tempfile::Builder::new().prefix(&format!("rgw-{}-", uuid::Uuid::new_v4()))
        .tempdir().map_err(|error| format!("Could not create an audio directory: {error}"))
}

pub(crate) async fn audio_output(
    mut command: tokio::process::Command,
    timeout: std::time::Duration,
) -> Result<std::process::Output, String> {
    tokio::time::timeout(timeout, command.kill_on_drop(true).output())
        .await.map_err(|_| "audio command timed out".to_string())?
        .map_err(|error| format!("audio command failed: {error}"))
}

/// Apple TTS via the macOS `say` command.
async fn speak_apple(text: &str) -> Result<Vec<u8>, String> {
    let dir = audio_temp_dir()?;
    let path = dir.path().join("speech.aiff");
    let mut command = tokio::process::Command::new("say");
    command.arg("-o").arg(&path).arg("--").arg(text);
    let output = audio_output(command, std::time::Duration::from_secs(30)).await?;
    if !output.status.success() {
        return Err("say command returned non-zero".into());
    }
    tokio::fs::read(path).await.map_err(|error| format!("Failed to read audio: {error}"))
}

/// Whisper STT (placeholder — needs whisper.cpp integration)
async fn listen_whisper(_audio: &[u8]) -> Result<String, String> {
    Err("Whisper STT not yet implemented — needs whisper.cpp integration".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn audio_directories_are_exclusive_and_cleaned_up() {
        let first = audio_temp_dir().unwrap();
        let second = audio_temp_dir().unwrap();
        let path = first.path().to_owned();
        assert_ne!(path, second.path());
        assert!(path.is_dir());
        drop(first);
        assert!(!path.exists());
        assert!(second.path().is_dir());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn audio_command_releases_the_caller_on_timeout() {
        let mut command = tokio::process::Command::new("sleep");
        command.arg("3");
        assert_eq!(
            audio_output(command, Duration::from_millis(25)).await.unwrap_err(),
            "audio command timed out",
        );
    }
}
