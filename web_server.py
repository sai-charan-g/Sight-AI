import io
import time
import json
import base64
import threading
import cv2
import numpy as np
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from core.config import Config
from perception.vision import VisionSystem
from perception.ocr_reader import ocr_reader
from services.gemini_vlm import gemini_vlm
from services.tts_engine import tts_engine
from services.jarvis_bridge import jarvis_bridge
from services.gemini_live import run_gemini_live_bridge

app = FastAPI(title="Visiona AI + JARVIS Mobile Streamer", version="3.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Visiona components
print("  [Server] Initializing Visiona Vision System on CPU...")
vision_system = VisionSystem()
print("  [Server] Vision System Ready.")

def _get_lan_ip() -> str:
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

_lan_ip = _get_lan_ip()
print("\n  ================================================")
print(f"  OPEN ON PHONE:  https://{_lan_ip}:5000")
print(f"  OPEN ON PC:     https://localhost:5000")
print("  ================================================\n")

# Speech cooldown tracker (let full sentences finish without re-triggering on camera shake)
last_speech_time = 0.0
last_speech_signature = ""
SPEECH_COOLDOWN = 3.2  # minimum seconds between announcements so sentences complete cleanly

_NON_OBSTACLE_LABELS = {"road", "building", "tree"}

def generate_alert_announcement(detections: list, img_w: int = 480) -> Optional[str]:
    global last_speech_time, last_speech_signature
    now = time.time()

    if not detections:
        return None

    valid = [
        d for d in detections
        if d.distance_m is not None and d.label.lower() not in _NON_OBSTACLE_LABELS
    ]
    if not valid:
        return None

    # Sort closest first
    ordered = sorted(valid, key=lambda x: x.distance_m)
    nearby = [d for d in ordered if d.distance_m <= 3.5][:3]
    if not nearby:
        return None

    approaching = [d for d in nearby if getattr(d, 'ttc_sec', None) and d.ttc_sec < 3.0]
    critical = [d for d in nearby if d.distance_m < 1.5]

    parts = []
    for d in nearby:
        x1, _, x2, _ = d.box
        zone = _spatial_zone(int(x1), int(x2), img_w)
        parts.append(f"{d.label} at {d.distance_m:.1f} meters {zone}")

    if approaching:
        top = approaching[0]
        phrase = f"Caution, {top.label} approaching! " + ". ".join(parts) + "."
    elif critical:
        phrase = "Obstacle close: " + ". ".join(parts) + "."
    else:
        phrase = ". ".join(p.capitalize() for p in parts) + "."

    # Signature rounded to 1.0m buckets so slight camera shake does not re-trigger the same objects
    sig = "|".join(
        f"{d.label}:{_spatial_zone(int(d.box[0]), int(d.box[2]), img_w)}:{round(d.distance_m)}"
        for d in nearby
    )

    elapsed = now - last_speech_time
    is_critical = bool(approaching or any(d.distance_m < 0.9 for d in nearby))
    if sig != last_speech_signature and (elapsed >= SPEECH_COOLDOWN or (is_critical and elapsed >= 1.8)):
        last_speech_time = now
        last_speech_signature = sig
        return phrase
    if elapsed > SPEECH_COOLDOWN * 2.5 and (approaching or critical):
        last_speech_time = now
        last_speech_signature = sig
        return phrase

    return None

# Thread-safe shared perception state for Jarvis integration
_state_lock = threading.Lock()
latest_visiona_state: Dict[str, Any] = {
    "timestamp": 0.0,
    "image_width": 0,
    "image_height": 0,
    "detections": [],
    "summary": "No live camera frames received yet.",
    "latest_frame": None,
}

def _spatial_zone(x1: int, x2: int, img_w: int) -> str:
    if img_w <= 0:
        return "ahead"
    cx = (x1 + x2) / 2.0
    ratio = cx / img_w
    if ratio < 0.35:
        return "on your left"
    if ratio > 0.65:
        return "on your right"
    return "directly ahead"

def _format_spatial_summary(det_list: List[Dict[str, Any]]) -> str:
    if not det_list:
        return "Path appears clear. No obstacles detected."
    ordered = sorted(det_list, key=lambda d: d.get("distance_m") if d.get("distance_m") is not None else 99.0)
    parts = []
    for d in ordered[:6]:
        dist = f"{d['distance_m']:.1f}m" if d.get("distance_m") is not None else "unknown distance"
        zone = d.get("zone", "ahead")
        parts.append(f"{d['label']} ({dist}, {zone})")
    return ", ".join(parts)

# (replaced generate_alert_announcement above)

class VlmQueryRequest(BaseModel):
    image_base64: str
    query: Optional[str] = "Describe what is directly in front of me clearly and calmly."

class OcrRequest(BaseModel):
    image_base64: str

class TtsRequest(BaseModel):
    text: str
    voice: Optional[str] = None
    rate: Optional[str] = "-8%"

def decode_b64_image(b64_str: str) -> Optional[np.ndarray]:
    try:
        if "," in b64_str:
            b64_str = b64_str.split(",")[1]
        data = base64.b64decode(b64_str)
        nparr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"  [Decode Error]: {e}")
        return None

@app.post("/api/tts")
async def api_synthesize_speech(payload: TtsRequest):
    b64_audio = await tts_engine.generate_speech_base64(payload.text, payload.voice, rate=payload.rate or "-8%")
    return JSONResponse({"success": bool(b64_audio), "audio_base64": b64_audio})

@app.post("/api/ocr")
async def api_ocr_read(payload: OcrRequest):
    img = decode_b64_image(payload.image_base64)
    if img is None:
        err_msg = "Could not decode camera image."
        b64 = await tts_engine.generate_speech_base64(err_msg, rate="-8%")
        return JSONResponse({"success": False, "spoken": err_msg, "audio_base64": b64})
    
    res = ocr_reader.extract_and_summarize(img)
    spoken_text = res["spoken"]
    audio_base64 = await tts_engine.generate_speech_base64(spoken_text, rate="-8%")
    return JSONResponse({
        "success": True, 
        "spoken": spoken_text, 
        "text": res.get("text", ""),
        "audio_base64": audio_base64
    })

class JarvisAskRequest(BaseModel):
    query: str
    image_base64: Optional[str] = None
    voice: Optional[str] = "en-GB-RyanNeural"

class VisionaAnalyzeRequest(BaseModel):
    query: Optional[str] = "Describe what is directly in front of me clearly and concisely."
    image_base64: Optional[str] = None

@app.get("/api/visiona/state")
async def api_visiona_state():
    """Returns latest live YOLO detections and spatial layout for Jarvis."""
    with _state_lock:
        ts = latest_visiona_state["timestamp"]
        age = round(time.time() - ts, 2) if ts > 0 else None
        return JSONResponse({
            "active": age is not None and age < 10.0,
            "age_sec": age,
            "image_width": latest_visiona_state["image_width"],
            "image_height": latest_visiona_state["image_height"],
            "detections": latest_visiona_state["detections"],
            "summary": latest_visiona_state["summary"],
        })

@app.post("/api/visiona/ocr")
async def api_visiona_ocr_latest():
    """Runs EasyOCR on the latest live camera frame for Jarvis."""
    with _state_lock:
        frame = latest_visiona_state["latest_frame"]
        ts = latest_visiona_state["timestamp"]
        frame_copy = frame.copy() if frame is not None else None
    if frame_copy is None or (time.time() - ts) > 15.0:
        return JSONResponse({
            "success": False,
            "spoken": "No active Visiona camera feed is available to read text from.",
            "text": "",
        })
    res = ocr_reader.extract_and_summarize(frame_copy)
    return JSONResponse({
        "success": True,
        "spoken": res["spoken"],
        "text": res.get("text", ""),
    })

@app.post("/api/visiona/analyze")
async def api_visiona_analyze_latest(payload: VisionaAnalyzeRequest):
    """Runs Gemini 3.5 Flash on the latest live camera frame for Jarvis."""
    img = decode_b64_image(payload.image_base64) if payload.image_base64 else None
    if img is None:
        with _state_lock:
            frame = latest_visiona_state["latest_frame"]
            ts = latest_visiona_state["timestamp"]
            if frame is not None and (time.time() - ts) <= 15.0:
                img = frame.copy()
    if img is None:
        return JSONResponse({
            "success": False,
            "answer": "No active Visiona camera feed is available right now.",
        })
    answer = gemini_vlm.ask_visual_question(img, payload.query or "Describe what is in front of me.")
    return JSONResponse({"success": True, "answer": answer})

@app.post("/api/jarvis/ask")
async def api_jarvis_ask(payload: JarvisAskRequest):
    """Routes mobile spoken question + camera frame to Jarvis memory & persona."""
    img = decode_b64_image(payload.image_base64) if payload.image_base64 else None
    with _state_lock:
        if img is None and latest_visiona_state["latest_frame"] is not None:
            img = latest_visiona_state["latest_frame"].copy()
        spatial_summary = latest_visiona_state["summary"]

    answer = jarvis_bridge.ask_jarvis(
        question=payload.query,
        frame=img,
        spatial_summary=spatial_summary,
    )
    voice_id = payload.voice or "en-GB-RyanNeural"
    audio_base64 = await tts_engine.generate_speech_base64(answer, voice=voice_id, rate="-6%")
    return JSONResponse({
        "success": True,
        "answer": answer,
        "audio_base64": audio_base64,
    })

def get_live_spatial_telemetry() -> Optional[Dict[str, Any]]:
    """
    Thread-safe helper returning depth-only distance & directional zone telemetry
    (omits YOLO class labels so Gemini identifies objects directly from camera frames).
    """
    with _state_lock:
        ts = latest_visiona_state["timestamp"]
        if ts <= 0 or (time.time() - ts) > 5.0:
            return None
        dets = latest_visiona_state["detections"]
        ordered = sorted(
            [d for d in dets if d.get("distance_m") is not None],
            key=lambda x: x["distance_m"],
        )[:4]

        if not ordered:
            depth_summary = "No close obstacles within sensor range."
        else:
            depth_parts = [
                f"object at {d['distance_m']:.1f}m {d.get('zone', 'ahead')}"
                for d in ordered
            ]
            depth_summary = ", ".join(depth_parts)

        urgent = any(
            (d.get("distance_m") is not None and d["distance_m"] < 1.6)
            or (d.get("ttc_s") is not None and d["ttc_s"] < 3.0)
            for d in dets
        )
        sig = "|".join(
            f"{d.get('zone','ahead')}:{round(d['distance_m'])}"
            for d in ordered
        )
        return {
            "summary": depth_summary,
            "urgent": urgent,
            "signature": sig,
            "count": len(dets),
        }

@app.post("/api/gemini")
async def api_gemini_vlm(payload: VlmQueryRequest):
    img = decode_b64_image(payload.image_base64)
    if img is None:
        err_msg = "Could not capture camera frame to analyze."
        b64 = await tts_engine.generate_speech_base64(err_msg, rate="-8%")
        return JSONResponse({"success": False, "answer": err_msg, "audio_base64": b64})
    
    answer = gemini_vlm.ask_visual_question(img, payload.query)
    # Generate calm, unhurried speech
    audio_base64 = await tts_engine.generate_speech_base64(answer, rate="-8%")
    return JSONResponse({
        "success": True, 
        "answer": answer,
        "audio_base64": audio_base64
    })

@app.websocket("/ws/stream")
async def websocket_stream_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("  [WebSocket] Mobile client connected.")
    try:
        while True:
            data = await websocket.receive_bytes()
            t_start = time.time()
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None or frame.size == 0:
                continue

            h, w = frame.shape[:2]
            
            # Run YOLO11 detection and calibrated metric depth
            dets = vision_system.detect(frame, "FRONT")
            
            # Format detection payloads with exact 1:1 image coordinates
            det_list = []
            for d in dets:
                x1, y1, x2, y2 = d.box
                det_list.append({
                    "label": d.label,
                    "confidence": round(d.confidence, 2),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "distance_m": d.distance_m,
                    "zone": _spatial_zone(int(x1), int(x2), w),
                    "speed_mps": getattr(d, 'speed_mps', None),
                    "ttc_s": getattr(d, 'ttc_s', None),
                    "is_high_priority": getattr(d, 'is_high_priority', False)
                })

            with _state_lock:
                latest_visiona_state["timestamp"] = time.time()
                latest_visiona_state["image_width"] = w
                latest_visiona_state["image_height"] = h
                latest_visiona_state["detections"] = det_list
                latest_visiona_state["summary"] = _format_spatial_summary(det_list)
                latest_visiona_state["latest_frame"] = frame.copy()

            announcement = generate_alert_announcement(dets, w)
            latency_ms = round((time.time() - t_start) * 1000, 1)

            await websocket.send_text(json.dumps({
                "type": "FRAME_PROCESSED",
                "detections": det_list,
                "announcement": announcement,
                "announcement_audio": None,
                "latency_ms": latency_ms,
                "image_width": w,
                "image_height": h
            }))
    except WebSocketDisconnect:
        print("  [WebSocket] Mobile client disconnected.")
    except Exception as e:
        print(f"  [WebSocket Error]: {e}")

@app.websocket("/ws/live")
async def websocket_gemini_live_endpoint(websocket: WebSocket, jarvis: bool = True):
    await websocket.accept()
    print(f"  [WebSocket] Gemini Live client connected (jarvis={jarvis}).")
    try:
        await run_gemini_live_bridge(
            websocket,
            jarvis_mode=jarvis,
            telemetry_getter=None,
        )
    except WebSocketDisconnect:
        print("  [WebSocket] Gemini Live client disconnected.")
    except Exception as e:
        print(f"  [Gemini Live WS Error]: {e}")

@app.get("/", response_class=HTMLResponse)
async def serve_mobile_hud(request: Request):
    return HTML_CONTENT

HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
  <title>Visiona AI — Conversational Voice Companion</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background-color: #0A0D14;
      color: #FFFFFF;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      overflow-x: hidden;
      padding: 12px;
      user-select: none;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding-bottom: 10px;
      border-bottom: 2px solid #1E293B;
      margin-bottom: 10px;
    }
    .brand {
      font-size: 22px;
      font-weight: 900;
      letter-spacing: 1.5px;
      color: #FFCC00;
    }
    .badge-group {
      display: flex;
      gap: 6px;
      align-items: center;
    }
    .badge {
      background: #10B981;
      color: #000;
      font-weight: 800;
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 6px;
      letter-spacing: 0.5px;
    }
    .badge-neural {
      background: #8B5CF6;
      color: #FFF;
      font-weight: 800;
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 6px;
    }
    .video-container {
      position: relative;
      width: 100%;
      height: 360px;
      background: #000;
      border-radius: 14px;
      overflow: hidden;
      border: 2px solid #334155;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    video {
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    canvas#overlay {
      position: absolute;
      top: 0;
      left: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .telemetry-bar {
      display: flex;
      justify-content: space-between;
      background: #1E293B;
      border-radius: 10px;
      padding: 10px 14px;
      margin-top: 10px;
      font-size: 13px;
      font-weight: 700;
      color: #94A3B8;
    }
    .telemetry-val { color: #38BDF8; font-weight: 800; }
    
    .mic-status-box {
      background: #1E1B4B;
      border: 2px solid #8B5CF6;
      border-radius: 12px;
      padding: 10px 14px;
      margin-top: 10px;
      display: none;
      align-items: center;
      justify-content: space-between;
      animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
      0% { box-shadow: 0 0 0 0 rgba(139, 92, 246, 0.5); }
      70% { box-shadow: 0 0 0 10px rgba(139, 92, 246, 0); }
      100% { box-shadow: 0 0 0 0 rgba(139, 92, 246, 0); }
    }
    .mic-live-indicator {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 800;
      color: #C4B5FD;
      font-size: 14px;
    }
    .mic-dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #EF4444;
      animation: blink 1s infinite alternate;
    }
    @keyframes blink { from { opacity: 0.3; } to { opacity: 1; } }

    .announcement-box {
      background: #111827;
      border: 2px solid #38BDF8;
      border-radius: 12px;
      padding: 12px 14px;
      margin-top: 10px;
      min-height: 54px;
      display: flex;
      align-items: center;
      gap: 10px;
    }
    .announcement-icon {
      font-size: 22px;
    }
    .announcement-text {
      font-size: 15px;
      font-weight: 800;
      color: #F8FAFC;
      line-height: 1.35;
    }
    .controls-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      margin-top: 12px;
    }
    .btn {
      appearance: none;
      border: none;
      outline: none;
      border-radius: 12px;
      padding: 15px 12px;
      font-size: 15px;
      font-weight: 800;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 4px;
      transition: all 0.15s ease;
      touch-action: manipulation;
    }
    .btn:active {
      transform: scale(0.96);
      filter: brightness(0.9);
    }
    .btn-full {
      grid-column: span 2;
    }
    .btn-cam {
      background: linear-gradient(135deg, #2563EB, #1D4ED8);
      color: #FFFFFF;
      box-shadow: 0 4px 14px rgba(37, 99, 235, 0.4);
    }
    .btn-mic {
      background: linear-gradient(135deg, #7C3AED, #9333EA);
      color: #FFFFFF;
      box-shadow: 0 4px 16px rgba(124, 58, 237, 0.5);
      border: 2px solid #C084FC;
      padding: 18px 12px;
      font-size: 17px;
    }
    .btn-stop {
      background: #334155;
      color: #CBD5E1;
      grid-column: span 2;
      padding: 12px;
      font-size: 13px;
    }
    .btn-sub {
      font-size: 11px;
      font-weight: 600;
      opacity: 0.85;
    }
  </style>
</head>
<body>

  <header>
    <div class="brand">VISIONA<span style="color:#38BDF8">.AI</span></div>
    <div class="badge-group">
      <button id="jarvisToggle" class="badge-neural" style="border:none;cursor:pointer;" onclick="toggleJarvisMode()">🤖 Jarvis Brain</button>
      <div id="connStatus" class="badge">READY</div>
    </div>
  </header>

  <div class="video-container">
    <video id="webcam" playsinline autoplay muted></video>
    <canvas id="overlay"></canvas>
  </div>

  <div class="telemetry-bar">
    <div>OBJECTS: <span id="objCount" class="telemetry-val">0</span></div>
    <div>LATENCY: <span id="latVal" class="telemetry-val">--</span></div>
    <div>CLOSEST: <span id="distVal" class="telemetry-val">--</span></div>
  </div>

  <!-- Live Microphone Listening Feedback -->
  <div id="micStatusBox" class="mic-status-box">
    <div class="mic-live-indicator">
      <div class="mic-dot"></div>
      <span id="micStatusText">Listening to you... Speak now.</span>
    </div>
    <span style="font-size:12px; color:#A78BFA;">Tap again to stop</span>
  </div>

  <div class="announcement-box">
    <span class="announcement-icon">🔊</span>
    <div id="spokenBox" class="announcement-text">Tap "Start Mobile Camera", then tap "Start Voice Assist" to talk.</div>
  </div>

  <div class="controls-grid">
    <!-- Real-Time Voice Assist Bidirectional Voice + Vision Button -->
    <button id="btnMic" class="btn btn-full btn-mic" onclick="toggleVoiceInput()">
      <span>⚡ Start Voice Assist</span>
      <span class="btn-sub">Real-time two-way voice + live vision (&lt;1s)</span>
    </button>

    <button id="btnCam" class="btn btn-full btn-cam" onclick="toggleCamera()">
      <span>📷 Start Mobile Camera</span>
      <span class="btn-sub">Uses Rear Navigation Camera</span>
    </button>

    <button class="btn btn-stop" onclick="stopAudio()">
      <span>🔇 Mute Audio</span>
    </button>
  </div>

  <canvas id="captureCanvas" style="display:none;"></canvas>

  <script>
    const video = document.getElementById("webcam");
    const overlay = document.getElementById("overlay");
    const ctx = overlay.getContext("2d");
    const captureCanvas = document.getElementById("captureCanvas");
    const capCtx = captureCanvas.getContext("2d");

    const statusEl = document.getElementById("connStatus");
    const spokenBox = document.getElementById("spokenBox");
    const objCount = document.getElementById("objCount");
    const latVal = document.getElementById("latVal");
    const distVal = document.getElementById("distVal");
    const micStatusBox = document.getElementById("micStatusBox");
    const micStatusText = document.getElementById("micStatusText");
    const btnMic = document.getElementById("btnMic");

    let ws = null;
    let isStreaming = false;
    let streamInterval = null;
    let currentAudio = null;
    let audioUnlocked = false;
    let isAudioPlaying = false;
    let jarvisMode = true;

    function toggleJarvisMode() {
      jarvisMode = !jarvisMode;
      const badge = document.getElementById("jarvisToggle");
      if (jarvisMode) {
        badge.innerText = "🤖 Jarvis Brain";
        badge.style.background = "#8B5CF6";
        spokenBox.innerText = "Jarvis Brain enabled. Your memory and persona are active.";
      } else {
        badge.innerText = "🎙️ Jenny Calm";
        badge.style.background = "#0EA5E9";
        spokenBox.innerText = "Standard Visiona Jenny voice mode enabled.";
      }
    }

    // Gemini Live Real-Time Bidirectional Audio + Video State
    let liveWs = null;
    let isRecognizing = false;
    let micAudioCtx = null;
    let micStream = null;
    let micProcessor = null;
    let liveVideoTimer = null;
    let playAudioCtx = null;
    let nextPlayTime = 0;
    let activeSources = [];
    let lastLiveAudioEndedAt = 0;

    function downsampleTo16k(float32Arr, inputSampleRate) {
      if (inputSampleRate === 16000) {
        const out = new Int16Array(float32Arr.length);
        for (let i = 0; i < float32Arr.length; i++) {
          const s = Math.max(-1, Math.min(1, float32Arr[i]));
          out[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
        }
        return out;
      }
      const ratio = inputSampleRate / 16000;
      const newLen = Math.round(float32Arr.length / ratio);
      const out = new Int16Array(newLen);
      let offsetResult = 0;
      let offsetBuffer = 0;
      while (offsetResult < out.length) {
        const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
        let accum = 0, count = 0;
        for (let i = offsetBuffer; i < nextOffsetBuffer && i < float32Arr.length; i++) {
          accum += float32Arr[i];
          count++;
        }
        const s = Math.max(-1, Math.min(1, count > 0 ? accum / count : 0));
        out[offsetResult] = s < 0 ? s * 0x8000 : s * 0x7FFF;
        offsetResult++;
        offsetBuffer = nextOffsetBuffer;
      }
      return out;
    }

    function arrayBufferToBase64(buffer) {
      const bytes = new Uint8Array(buffer);
      let binary = "";
      for (let i = 0; i < bytes.byteLength; i++) {
        binary += String.fromCharCode(bytes[i]);
      }
      return btoa(binary);
    }

    function base64ToInt16(b64) {
      const binary = atob(b64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
      }
      return new Int16Array(bytes.buffer);
    }

    function clearLivePlaybackQueue() {
      activeSources.forEach(src => { try { src.stop(); } catch(e) {} });
      activeSources = [];
      if (playAudioCtx) nextPlayTime = playAudioCtx.currentTime;
    }

    function playPcm24Chunk(b64Pcm) {
      if (!playAudioCtx) {
        playAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      }
      if (playAudioCtx.state === "suspended") {
        playAudioCtx.resume();
      }
      const int16 = base64ToInt16(b64Pcm);
      const float32 = new Float32Array(int16.length);
      for (let i = 0; i < int16.length; i++) {
        float32[i] = int16[i] / 32768.0;
      }
      const audioBuf = playAudioCtx.createBuffer(1, float32.length, 24000);
      audioBuf.getChannelData(0).set(float32);

      const src = playAudioCtx.createBufferSource();
      src.buffer = audioBuf;
      src.connect(playAudioCtx.destination);

      const now = playAudioCtx.currentTime;
      if (nextPlayTime < now) nextPlayTime = now + 0.02;
      src.start(nextPlayTime);
      nextPlayTime += audioBuf.duration;
      activeSources.push(src);
      src.onended = () => {
        activeSources = activeSources.filter(s => s !== src);
        if (activeSources.length === 0) {
          lastLiveAudioEndedAt = Date.now();
        }
      };
    }

    async function toggleVoiceInput() {
      unlockMobileAudio();
      if (isRecognizing) {
        stopVoiceInput();
        return;
      }

      if (currentAudio) {
        currentAudio.pause();
        isAudioPlaying = false;
      }

      try {
        if (!playAudioCtx) {
          playAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (playAudioCtx.state === "suspended") await playAudioCtx.resume();

        micStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true
          }
        });

        const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
        liveWs = new WebSocket(`${protocol}//${window.location.host}/ws/live?jarvis=${jarvisMode}`);

        isRecognizing = true;
        micStatusBox.style.display = "flex";
        micStatusText.innerText = "Connecting Voice Assist...";
        btnMic.style.background = "linear-gradient(135deg, #DC2626, #B91C1C)";
        btnMic.innerHTML = `<span>🛑 End Voice Assist</span><span class="btn-sub">Two-way voice + vision active</span>`;

        let modelTranscriptBuffer = "";

        liveWs.onopen = () => {
          micStatusText.innerText = "Voice Assist Connected — Speak naturally!";
          micAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
          const source = micAudioCtx.createMediaStreamSource(micStream);
          micProcessor = micAudioCtx.createScriptProcessor(4096, 1, 1);

          micProcessor.onaudioprocess = (e) => {
            if (!isRecognizing || !liveWs || liveWs.readyState !== WebSocket.OPEN) return;
            // Prevent speaker-to-mic echo from triggering unprompted replies
            if (activeSources.length > 0 || (Date.now() - lastLiveAudioEndedAt) < 350) return;
            const inputData = e.inputBuffer.getChannelData(0);
            const pcm16 = downsampleTo16k(inputData, micAudioCtx.sampleRate);
            liveWs.send(JSON.stringify({
              type: "audio",
              data: arrayBufferToBase64(pcm16.buffer)
            }));
          };

          const silentGain = micAudioCtx.createGain();
          silentGain.gain.value = 0;
          source.connect(micProcessor);
          micProcessor.connect(silentGain);
          silentGain.connect(micAudioCtx.destination);

          function sendLiveVideoFrame() {
            if (!isRecognizing || !isStreaming || !liveWs || liveWs.readyState !== WebSocket.OPEN) return;
            if (video.videoWidth === 0) return;
            captureCanvas.width = 384;
            captureCanvas.height = Math.round((video.videoHeight / video.videoWidth) * 384);
            capCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
            const jpgB64 = captureCanvas.toDataURL("image/jpeg", 0.65);
            liveWs.send(JSON.stringify({ type: "image", data: jpgB64 }));
          }

          // Stream camera frames to Gemini Live immediately + every 1.0s
          sendLiveVideoFrame();
          liveVideoTimer = setInterval(sendLiveVideoFrame, 1000);
        };

        liveWs.onmessage = (event) => {
          const msg = JSON.parse(event.data);
          if (msg.type === "live_ready") {
            micStatusText.innerText = "Voice Assist — Listening...";
            spokenBox.innerText = "Voice Assist active. Speak anytime!";
          } else if (msg.type === "audio") {
            playPcm24Chunk(msg.data);
          } else if (msg.type === "interrupted") {
            clearLivePlaybackQueue();
            modelTranscriptBuffer = "";
          } else if (msg.type === "transcript") {
            if (msg.role === "user") {
              modelTranscriptBuffer = "";
              micStatusText.innerText = `You: "${msg.text}"`;
            } else {
              modelTranscriptBuffer += msg.text;
              spokenBox.innerText = modelTranscriptBuffer;
            }
          } else if (msg.type === "error") {
            spokenBox.innerText = `Live notice: ${msg.message}`;
          }
        };

        liveWs.onclose = () => {
          if (isRecognizing) stopVoiceInput();
        };
      } catch (err) {
        stopVoiceInput();
        alert("Microphone access required for Voice Assist: " + err.message);
      }
    }

    function stopVoiceInput() {
      isRecognizing = false;
      micStatusBox.style.display = "none";
      btnMic.style.background = "linear-gradient(135deg, #7C3AED, #9333EA)";
      btnMic.innerHTML = `<span>⚡ Start Voice Assist</span><span class="btn-sub">Real-time two-way voice + live vision (&lt;1s)</span>`;
      clearLivePlaybackQueue();
      if (liveVideoTimer) { clearInterval(liveVideoTimer); liveVideoTimer = null; }
      if (micProcessor) { try { micProcessor.disconnect(); } catch(e) {} micProcessor = null; }
      if (micAudioCtx) { try { micAudioCtx.close(); } catch(e) {} micAudioCtx = null; }
      if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
      if (liveWs) { try { liveWs.close(); } catch(e) {} liveWs = null; }
    }

    async function askGeminiWithQuestion(userQuestion) {
      if (!isStreaming && !jarvisMode) {
        spokenBox.innerText = "Please start the camera first!";
        playVoice(null, "Please start the camera first.");
        return;
      }

      spokenBox.innerText = jarvisMode
        ? `Jarvis is thinking: "${userQuestion}"...`
        : `Analyzing: "${userQuestion}"...`;
      const b64 = isStreaming ? getBase64Frame() : null;
      const endpoint = jarvisMode ? "/api/jarvis/ask" : "/api/gemini";

      try {
        const res = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            image_base64: b64,
            query: userQuestion
          })
        });
        const data = await res.json();
        playVoice(data.audio_base64, data.answer);
      } catch (err) {
        playVoice(null, "I could not process that request right now.");
      }
    }

    // Mobile Audio Unlocker: triggers on first user tap
    function unlockMobileAudio() {
      if (audioUnlocked) return;
      try {
        const dummy = new Audio();
        dummy.play().catch(() => {});
        audioUnlocked = true;
      } catch (e) {}
    }

    // Play high-quality neural voice MP3 paced calmly
    function playVoice(b64Audio, fallbackText) {
      if (fallbackText) {
        spokenBox.innerText = fallbackText;
      }

      if (b64Audio) {
        try {
          if (currentAudio) {
            currentAudio.pause();
            currentAudio.currentTime = 0;
          }
          currentAudio = new Audio("data:audio/mp3;base64," + b64Audio);
          isAudioPlaying = true;

          currentAudio.onended = () => {
            // Calm pause after speech completes before accepting new proactive alerts
            setTimeout(() => {
              isAudioPlaying = false;
            }, 1200);
          };

          currentAudio.onerror = () => {
            isAudioPlaying = false;
          };

          currentAudio.play().catch(err => {
            console.warn("HTML5 audio playback notice, using synth fallback:", err);
            isAudioPlaying = false;
            speakSynth(fallbackText);
          });
          return;
        } catch (e) {
          console.warn("Neural audio error:", e);
          isAudioPlaying = false;
        }
      }

      if (fallbackText) {
        speakSynth(fallbackText);
      }
    }

    let lastSpeakStartAt = 0;

    function speakSynth(text, interrupt = false) {
      if (!window.speechSynthesis || !text) return;

      const now = Date.now();
      const stillSpeaking = window.speechSynthesis.speaking || isAudioPlaying;

      // Never cut off an in-progress sentence unless it's a critical hazard AND at least 2s passed
      if (stillSpeaking) {
        if (!interrupt || (now - lastSpeakStartAt) < 2000) {
          return;
        }
        window.speechSynthesis.cancel();
      }

      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.02;
      utter.pitch = 1.0;
      utter.onend = () => {
        isAudioPlaying = false;
      };
      utter.onerror = () => {
        isAudioPlaying = false;
      };
      lastSpeakStartAt = now;
      isAudioPlaying = true;
      spokenBox.innerText = text;
      window.speechSynthesis.speak(utter);
    }

    function stopAudio() {
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }
      if (window.speechSynthesis) {
        window.speechSynthesis.cancel();
      }
      isAudioPlaying = false;
      spokenBox.innerText = "Audio muted.";
    }

    let awaitingFrame = false;
    let lastFrameSentAt = 0;

    function connectWebSocket() {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
      ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        statusEl.innerText = "LIVE STREAMING";
        statusEl.style.background = "#10B981";
        awaitingFrame = false;
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === "FRAME_PROCESSED") {
          awaitingFrame = false;
          objCount.innerText = data.detections.length;
          latVal.innerText = `${data.latency_ms}ms`;
          drawDetections(data.detections, data.image_width, data.image_height);

          // Speak instant 0ms navigation alert, never cutting off an in-progress sentence
          if (data.announcement && !isRecognizing && !(currentAudio && !currentAudio.paused)) {
            const urgent = data.announcement.startsWith("Caution");
            speakSynth(data.announcement, urgent);
          }
        }
      };

      ws.onclose = () => {
        awaitingFrame = false;
        statusEl.innerText = "RECONNECTING";
        statusEl.style.background = "#F59E0B";
        setTimeout(connectWebSocket, 3000);
      };
    }

    function drawDetections(dets, imgW, imgH) {
      overlay.width = video.clientWidth;
      overlay.height = video.clientHeight;
      ctx.clearRect(0, 0, overlay.width, overlay.height);

      if (!dets || dets.length === 0) {
        distVal.innerText = "--";
        return;
      }

      let minDist = 999;
      // Exact aspect-ratio scaling matching incoming frame coordinates 1:1
      const scaleX = overlay.width / (imgW || 480);
      const scaleY = overlay.height / (imgH || 360);

      dets.forEach(d => {
        const [x1, y1, x2, y2] = d.bbox;

        const rx1 = x1 * scaleX;
        const ry1 = y1 * scaleY;
        const rw = (x2 - x1) * scaleX;
        const rh = (y2 - y1) * scaleY;

        let color = "#38BDF8"; // Cyan
        if (d.distance_m && d.distance_m < 1.6) color = "#EF4444"; // Red (Critical Proximity)
        else if (d.distance_m && d.distance_m < 3.0) color = "#F59E0B"; // Amber (Warning)

        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(rx1, ry1, rw, rh);

        const distTxt = d.distance_m ? `${d.distance_m}m` : "";
        const tag = `${d.label.toUpperCase()} ${distTxt}`.trim();
        ctx.font = "bold 13px sans-serif";
        const tw = ctx.measureText(tag).width;

        ctx.fillStyle = color;
        ctx.fillRect(rx1, Math.max(0, ry1 - 20), tw + 10, 20);
        ctx.fillStyle = "#000000";
        ctx.fillText(tag, rx1 + 5, Math.max(14, ry1 - 5));

        if (d.distance_m && d.distance_m < minDist) minDist = d.distance_m;
      });

      distVal.innerText = minDist < 999 ? `${minDist}m` : "--";
    }

    async function toggleCamera() {
      unlockMobileAudio();

      if (isStreaming) {
        if (streamInterval) clearInterval(streamInterval);
        if (video.srcObject) {
          video.srcObject.getTracks().forEach(t => t.stop());
        }
        isStreaming = false;
        document.getElementById("btnCam").innerHTML = `<span>📷 Start Mobile Camera</span><span class="btn-sub">Uses Rear Navigation Camera</span>`;
        speakSynth("Camera stopped.");
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: "environment" },
            width: { ideal: 640 },
            height: { ideal: 480 }
          },
          audio: false
        });

        video.srcObject = stream;
        isStreaming = true;
        document.getElementById("btnCam").innerHTML = `<span>⏹ Stop Mobile Camera</span><span class="btn-sub">Camera is Active</span>`;
        speakSynth("Visiona camera active.");

        if (!ws || ws.readyState !== WebSocket.OPEN) {
          connectWebSocket();
        }

        // Poll fast, but sendFrame() drops if previous frame is still in-flight (zero queue lag)
        streamInterval = setInterval(sendFrame, 80);
      } catch (err) {
        alert("Camera permission required: " + err.message);
      }
    }

    function sendFrame() {
      if (!isStreaming || !ws || ws.readyState !== WebSocket.OPEN) return;
      if (video.videoWidth === 0) return;

      const now = Date.now();
      if (awaitingFrame && (now - lastFrameSentAt) < 1500) return;
      awaitingFrame = true;
      lastFrameSentAt = now;

      captureCanvas.width = 480;
      captureCanvas.height = Math.round((video.videoHeight / video.videoWidth) * 480);
      capCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);

      captureCanvas.toBlob(blob => {
        if (blob && ws.readyState === WebSocket.OPEN) {
          ws.send(blob);
        } else {
          awaitingFrame = false;
        }
      }, "image/jpeg", 0.65);
    }

    function getBase64Frame() {
      captureCanvas.width = video.videoWidth || 640;
      captureCanvas.height = video.videoHeight || 480;
      capCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      return captureCanvas.toDataURL("image/jpeg", 0.85);
    }

    async function triggerOcr() {
      unlockMobileAudio();
      if (!isStreaming) {
        alert("Please start camera first!");
        return;
      }
      spokenBox.innerText = "Reading document text carefully...";
      const b64 = getBase64Frame();
      try {
        const res = await fetch("/api/ocr", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_base64: b64 })
        });
        const data = await res.json();
        playVoice(data.audio_base64, data.spoken);
      } catch (err) {
        speakSynth("Could not read document clearly.");
      }
    }

    async function triggerGemini() {
      unlockMobileAudio();
      if (!isStreaming) {
        alert("Please start camera first!");
        return;
      }
      await askGeminiWithQuestion("Describe what is directly in front of me and highlight any obstacles.");
    }

    // Auto connect on page load
    window.addEventListener("load", () => {
      connectWebSocket();
    });
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_server:app", host="0.0.0.0", port=5000, reload=False)
