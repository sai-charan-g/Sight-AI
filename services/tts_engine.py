"""
Visiona Neural Voice Speaking Engine
High-fidelity neural text-to-speech using Microsoft Edge Neural TTS with local fallback.
"""
import io
import os
import base64
import asyncio
import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)

# Primary neural voice
DEFAULT_VOICE = "en-US-JennyNeural"  # Clear, natural, studio-quality female assistant voice
ALT_VOICES = {
    "jenny": "en-US-JennyNeural",
    "guy": "en-US-GuyNeural",
    "aria": "en-US-AriaNeural",
    "neerja": "en-IN-NeerjaNeural",
}

class TTSEngine:
    def __init__(self, voice: str = DEFAULT_VOICE):
        self.voice = voice
        self._cache: Dict[str, str] = {}  # text -> base64 mp3
        self._max_cache_size = 120

    async def generate_speech_base64(self, text: str, voice: Optional[str] = None, rate: str = "-8%") -> Optional[str]:
        """
        Synthesize text to high-quality MP3 and return as base64 string.
        Paced calmly with rate='-8%' so the speech is deliberate, clear, and reassuring.
        """
        if not text or not text.strip():
            return None

        clean_text = text.strip()
        selected_voice = voice or self.voice

        # Check cache
        cache_key = f"{selected_voice}:{rate}:{clean_text}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            import edge_tts
            communicate = edge_tts.Communicate(clean_text, selected_voice, rate=rate)
            chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])

            if not chunks:
                return self._local_fallback(clean_text)

            audio_bytes = b"".join(chunks)
            b64_str = base64.b64encode(audio_bytes).decode("utf-8")

            # Store in cache
            if len(self._cache) >= self._max_cache_size:
                # Remove oldest entry
                oldest = next(iter(self._cache))
                del self._cache[oldest]
            self._cache[cache_key] = b64_str

            return b64_str

        except Exception as e:
            logger.warning(f"Edge-TTS synthesis error: {e}. Falling back to local TTS.")
            return self._local_fallback(clean_text)

    def _local_fallback(self, text: str) -> Optional[str]:
        """Local offline fallback using pyttsx3 or silent return."""
        try:
            import pyttsx3
            engine = pyttsx3.init()
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name
            engine.save_to_file(text, tmp_path)
            engine.runAndWait()
            with open(tmp_path, "rb") as f:
                data = f.read()
            os.remove(tmp_path)
            return base64.b64encode(data).decode("utf-8")
        except Exception as err:
            logger.error(f"Local TTS fallback failed: {err}")
            return None

# Global instance
tts_engine = TTSEngine()
