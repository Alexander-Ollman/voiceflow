#!/usr/bin/env python3
"""Cohere Nano behind VoiceFlow's local speech socket protocol."""

import base64
import time
import wave
from pathlib import Path

from parakeet_asr_daemon import ParakeetDaemon, _decode_wav_to_float32, log, main

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
MODEL_REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"
MODEL_FILES = [
    "model.safetensors", "config.json", "processor_config.json", "generation_config.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
    "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
]
LANGUAGES = {"auto", "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}


class CohereDaemon(ParakeetDaemon):
    def load_model(self, model_id):
        if model_id != MODEL_ID:
            return {"status": "error", "message": f"Expected Cohere checkpoint {MODEL_ID}"}
        if self.model is not None:
            return {"status": "ok", "message": "Model already loaded"}

        start = time.monotonic()
        try:
            from huggingface_hub import snapshot_download
            from mlx_audio.stt import load

            from huggingface_hub.errors import LocalEntryNotFoundError

            try:
                snapshot = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
            except LocalEntryNotFoundError:
                snapshot = None
            if snapshot is None or not all((snapshot / name).is_file() for name in MODEL_FILES):
                snapshot = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES))
            self.model = load(snapshot, strict=True)
        except Exception as exc:
            log.exception("Cohere model preload failed")
            return {"status": "error", "message": str(exc)}

        self.model_id = model_id
        elapsed = int((time.monotonic() - start) * 1000)
        log.info("Cohere model loaded in %dms: %s", elapsed, self.model_id)
        return {"status": "ok", "elapsed_ms": elapsed}

    def handle_command(self, data):
        command = data.get("command")
        if command == "transcribe":
            return self.transcribe(data.get("audio"), data.get("language", "auto"))
        if isinstance(command, str) and command.startswith("stream_"):
            return {"status": "error", "message": "Cohere transcribes after recording ends"}
        return super().handle_command(data)

    def transcribe(self, audio_b64, language="auto"):
        if self.model is None:
            return {"status": "error", "message": "Cohere model is not loaded"}
        if not isinstance(language, str) or language not in LANGUAGES:
            return {"status": "error", "message": "Unsupported Cohere speech language"}
        if not isinstance(audio_b64, str) or not audio_b64:
            return {"status": "error", "message": "audio field required"}
        try:
            audio = _decode_wav_to_float32(base64.b64decode(audio_b64, validate=True), 16000)
            if len(audio) < 3200:
                return {"status": "ok", "text": "", "elapsed_ms": 0}
        except (ValueError, OSError, EOFError, RuntimeError, wave.Error) as exc:
            return {"status": "error", "message": f"Invalid audio: {exc}"}

        try:
            start = time.monotonic()
            result = self.model.generate(
                audio,
                sample_rate=16000,
                language=language,
                transcript_mode="verbatim" if language == "en" else "clean",
                word_timestamps=False,
            )
            text = result.text.strip()
            elapsed = int((time.monotonic() - start) * 1000)
            log.info("Transcribed in %dms with Cohere (%s, %d characters)", elapsed, language, len(text))
            return {"status": "ok", "text": text, "elapsed_ms": elapsed}
        except Exception as exc:
            log.exception("Cohere transcription failed")
            return {"status": "error", "message": str(exc)}


if __name__ == "__main__":
    main(CohereDaemon)
