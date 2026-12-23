"""
Gemini Live Bidirectional Voice & Vision Session for Visiona + JARVIS.

Streams 16kHz PCM microphone audio + live JPEG camera frames directly to
Gemini Live API (gemini-3.1-flash-live-preview) and receives 24kHz PCM
native audio + live transcriptions in real time (< 1s latency).
"""
import os
import json
import asyncio
import base64
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from services.jarvis_bridge import jarvis_bridge

LIVE_MODEL_PRIMARY = "gemini-3.1-flash-live-preview"
LIVE_MODEL_FALLBACK = "gemini-3.8-live"


def _build_live_system_instruction(jarvis_mode: bool = True) -> str:
    mem_ctx = jarvis_bridge.load_jarvis_memory_summary() if jarvis_mode else ""
    if jarvis_mode:
        base = (
            "You are J.A.R.V.I.S., a fast, composed, intelligent Talkback Voice Assistant "
            "connected to the user's live mobile camera. "
            "IMPORTANT: Only speak when the user talks to you or asks a question. Never speak unprompted. "
            "Judge what objects are and their positions (ahead, on your left, on your right) "
            "directly from the live camera video. "
            "Answer immediately, clearly, and concisely in natural spoken English (1 to 2 short sentences)."
        )
    else:
        base = (
            "You are Visiona, a fast, helpful Talkback Voice Assistant "
            "connected to the user's live mobile camera. "
            "IMPORTANT: Only speak when the user talks to you or asks a question. Never speak unprompted. "
            "Describe what you see directly from the live camera video in 1 to 2 concise sentences "
            "with clear spatial directions (ahead, left, right)."
        )
    if mem_ctx:
        base += f"\n\n[USER MEMORY]\n{mem_ctx}"
    return base


async def run_gemini_live_bridge(websocket: WebSocket, jarvis_mode: bool = True, telemetry_getter=None):
    """
    Bridges a mobile browser WebSocket directly to a Gemini Live API session.
    Client sends JSON messages:
      - {"type": "audio", "data": "<base64 int16 16kHz pcm>"}
      - {"type": "image", "data": "<base64 jpeg>"}
      - {"type": "text",  "data": "<text prompt>"}
    Server sends JSON messages:
      - {"type": "live_ready", "model": "..."}
      - {"type": "audio", "data": "<base64 int16 24kHz pcm>"}
      - {"type": "transcript", "role": "model"|"user", "text": "..."}
      - {"type": "interrupted"}
      - {"type": "error", "message": "..."}
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key or api_key.startswith("your_"):
        await websocket.send_text(json.dumps({"type": "error", "message": "GEMINI_API_KEY not configured."}))
        return

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1alpha"})
    voice_name = "Charon" if jarvis_mode else "Aoede"

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        system_instruction=_build_live_system_instruction(jarvis_mode),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    session_ctx = None
    active_model = LIVE_MODEL_PRIMARY
    try:
        session_ctx = client.aio.live.connect(model=LIVE_MODEL_PRIMARY, config=config)
        session = await session_ctx.__aenter__()
    except Exception as e:
        print(f"  [GeminiLive] Primary {LIVE_MODEL_PRIMARY} failed ({e}), trying {LIVE_MODEL_FALLBACK}...")
        active_model = LIVE_MODEL_FALLBACK
        session_ctx = client.aio.live.connect(model=LIVE_MODEL_FALLBACK, config=config)
        session = await session_ctx.__aenter__()

    print(f"  [GeminiLive] Connected to {active_model} (voice={voice_name})")
    await websocket.send_text(json.dumps({"type": "live_ready", "model": active_model}))

    stop_event = asyncio.Event()
    state = {"model_busy": False, "last_proactive_at": 0.0}
    gemini_send_lock = asyncio.Lock()
    client_send_lock = asyncio.Lock()

    async def safe_client_send(payload: dict):
        async with client_send_lock:
            await websocket.send_text(json.dumps(payload))

    async def recv_from_client():
        try:
            while not stop_event.is_set():
                raw = await websocket.receive_text()
                msg = json.loads(raw)
                mtype = msg.get("type")

                if mtype == "audio":
                    pcm_bytes = base64.b64decode(msg["data"])
                    async with gemini_send_lock:
                        await session.send_realtime_input(
                            audio=types.Blob(data=pcm_bytes, mime_type="audio/pcm;rate=16000")
                        )
                elif mtype == "image":
                    b64 = msg["data"]
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    jpg_bytes = base64.b64decode(b64)
                    async with gemini_send_lock:
                        await session.send_realtime_input(
                            video=types.Blob(data=jpg_bytes, mime_type="image/jpeg")
                        )
                elif mtype == "text":
                    async with gemini_send_lock:
                        await session.send_client_content(
                            turns=types.Content(
                                role="user",
                                parts=[types.Part(text=msg["data"])],
                            ),
                            turn_complete=True,
                        )
        except WebSocketDisconnect:
            stop_event.set()
        except Exception as e:
            print(f"  [GeminiLive Client Recv]: {e}")
            stop_event.set()

    async def recv_from_gemini():
        try:
            while not stop_event.is_set():
                async for resp in session.receive():
                    if stop_event.is_set():
                        break
                    sc = resp.server_content
                    if not sc:
                        continue

                    if getattr(sc, "interrupted", False):
                        state["model_busy"] = False
                        await safe_client_send({"type": "interrupted"})

                    if sc.input_transcription and sc.input_transcription.text:
                        await safe_client_send({
                            "type": "transcript",
                            "role": "user",
                            "text": sc.input_transcription.text,
                        })

                    if sc.output_transcription and sc.output_transcription.text:
                        state["model_busy"] = True
                        await safe_client_send({
                            "type": "transcript",
                            "role": "model",
                            "text": sc.output_transcription.text,
                        })

                    if sc.model_turn:
                        state["model_busy"] = True
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                b64_audio = base64.b64encode(part.inline_data.data).decode("ascii")
                                await safe_client_send({
                                    "type": "audio",
                                    "data": b64_audio,
                                })

                    if getattr(sc, "turn_complete", False):
                        state["model_busy"] = False
        except Exception as e:
            if not stop_event.is_set():
                print(f"  [GeminiLive Server Recv]: {e}")
                try:
                    await websocket.send_text(json.dumps({"type": "error", "message": str(e)}))
                except Exception:
                    pass
            stop_event.set()

    async def push_telemetry_updates():
        """
        Continuously feeds local YOLO + Metric Depth telemetry into Gemini Live,
        and proactively triggers smart spoken guidance on urgent hazards or scene changes.
        """
        if telemetry_getter is None:
            return
        last_sig = None
        import time
        try:
            while not stop_event.is_set():
                await asyncio.sleep(1.2)
                t_data = telemetry_getter()
                if not t_data:
                    continue

                summary = t_data.get("summary", "")
                sig = t_data.get("signature", "")
                urgent = bool(t_data.get("urgent", False))
                now = time.time()
                elapsed = now - state["last_proactive_at"]

                if sig == last_sig and not (urgent and elapsed >= 6.0):
                    continue

                last_sig = sig
                should_speak = (
                    not state["model_busy"]
                    and (
                        (urgent and elapsed >= 3.5)
                        or (elapsed >= 6.5)
                    )
                )

                if should_speak:
                    state["last_proactive_at"] = now
                    state["model_busy"] = True
                    msg_text = (
                        f"[PROACTIVE GUIDE UPDATE - DEPTH ONLY]: {summary}. "
                        "Look at the live camera to identify what is there, and give 1 calm navigation sentence with the distance."
                    )
                    await session.send_client_content(
                        turns=types.Content(role="user", parts=[types.Part(text=msg_text)]),
                        turn_complete=True,
                    )
                else:
                    await session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part(text=f"[DEPTH SENSOR TELEMETRY]: {summary}")],
                        ),
                        turn_complete=False,
                    )
        except Exception as e:
            if not stop_event.is_set():
                print(f"  [GeminiLive Telemetry]: {e}")

    try:
        await asyncio.gather(recv_from_client(), recv_from_gemini(), push_telemetry_updates())
    finally:
        stop_event.set()
        try:
            await session_ctx.__aexit__(None, None, None)
        except Exception:
            pass
        print("  [GeminiLive] Session closed.")
