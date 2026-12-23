"""
MonoDepth — monocular depth via MiDaS (spec §5B-7B).

MiDaS outputs INVERSE depth (disparity-like): higher value = closer object.
Correct formula:  metric_depth_m = scale / midas_value

Calibration (spec §6B):
  scale = real_distance_m * D_ref
  where D_ref = median MiDaS value inside the reference object bounding box.

For a person at ~4m with MiDaS value ~314:
  scale = 4.0 * 314 = 1256  →  depth = 1256 / 314 = 4.0m  ✓

Falls back to bounding-box heuristic if MiDaS unavailable.
Runs depth inference every DEPTH_SKIP_FRAMES for performance.
"""
import logging
from collections import deque
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from core.config import Config

logger = logging.getLogger(__name__)

# Known real-world widths (m) — used to estimate real distance for calibration
_REF_WIDTHS_M = {
    "person": 0.50, "car": 1.80, "truck": 2.50, "bus": 2.50,
    "bicycle": 0.60, "motorcycle": 0.80,
}

# How many frames to skip between MiDaS inference calls (for performance)
_DEPTH_SKIP = 3   # run MiDaS every 3rd frame, cache in between


class MonoDepth:

    def __init__(self):
        self._model       = None
        self._transform   = None
        self._device      = None
        self._load_failed = False
        # scale: metric_depth = scale / midas_value
        # Default: calibrated for typical indoor/outdoor scene
        # Will be updated automatically from detected reference objects
        self._scale: float = Config.MIDAS_DEFAULT_SCALE
        self._calibrated   = False
        self._history: Dict[int, deque] = {}   # track_id → depth history
        self._cached_depth_map: Optional[np.ndarray] = None
        self._frame_skip_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_from_map(
        self,
        depth_map: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        labels: Optional[List[str]] = None,
        frame_shape: Optional[Tuple[int, ...]] = None,
        track_ids: Optional[List[Optional[int]]] = None,
    ) -> List[Optional[float]]:
        """Extracts calibrated metric depth (m) from a precomputed depth map."""
        if labels and not self._calibrated and frame_shape is not None:
            self._calibrate(depth_map, boxes, labels, frame_shape)

        results: List[Optional[float]] = []
        for i, box in enumerate(boxes):
            tid = track_ids[i] if track_ids else None
            midas_val = self._median_roi(depth_map, box)
            if midas_val is None or midas_val <= 0.01:
                results.append(None)
                continue
            metric = round(self._scale / midas_val, 2)
            metric = max(0.3, min(metric, Config.MAX_DISTANCE_M))
            metric = self._smooth(tid, metric)
            results.append(metric)
        return results

    def compute(
        self,
        frame: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        labels: Optional[List[str]] = None,
        track_ids: Optional[List[Optional[int]]] = None,
    ) -> List[Optional[float]]:
        """Returns metric depth (m) per bounding box."""
        self._ensure_loaded()

        if self._load_failed or self._model is None:
            return self._heuristic(boxes, labels, frame_shape=frame.shape)

        # Run ONNX depth every _DEPTH_SKIP frames, cache in between
        self._frame_skip_count += 1
        if self._frame_skip_count >= _DEPTH_SKIP or self._cached_depth_map is None:
            depth_map = self._run_midas(frame)
            if depth_map is not None:
                self._cached_depth_map = depth_map
            self._frame_skip_count = 0
        else:
            depth_map = self._cached_depth_map

        if depth_map is None:
            return self._heuristic(boxes, labels, frame_shape=frame.shape)

        return self.compute_from_map(depth_map, boxes, labels, frame.shape, track_ids)

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @property
    def scale(self) -> float:
        return self._scale

    def _ensure_loaded(self):
        if self._model is not None or self._load_failed:
            return
        try:
            import os
            import onnxruntime as ort
            onnx_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "depth_anything_v2_small.onnx",
            )
            if not os.path.exists(onnx_path):
                print("  [Depth] ONNX depth model not found; using calibrated geometric depth.")
                self._load_failed = True
                return
            print("  [Depth] Loading Depth-Anything-V2-Small ONNX on CPU...")
            self._model = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            self._input_name = self._model.get_inputs()[0].name
            print("  [Depth] Neural ONNX Depth model ready on CPU.")
        except Exception as exc:
            print(f"  [Depth] Depth model note: {exc}. Using calibrated pinhole model.")
            self._load_failed = True

    def _run_midas(self, frame: np.ndarray) -> Optional[np.ndarray]:
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (280, 280), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (resized - mean) / std
            inp = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)
            out = self._model.run(None, {self._input_name: inp})[0]
            depth_map = out[0].astype(np.float32)
            if depth_map.shape[:2] != frame.shape[:2]:
                depth_map = cv2.resize(depth_map, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
            return depth_map
        except Exception as exc:
            logger.warning(f"Depth inference log: {exc}")
            return None

    # ------------------------------------------------------------------
    # Calibration: scale = real_distance * D_ref
    # ------------------------------------------------------------------

    def _calibrate(self, depth_map, boxes, labels, frame_shape):
        """
        Calibrate scale using first detected reference object.
        For a person at estimated real distance R with MiDaS value D:
          scale = R * D  →  metric = scale / D = R  ✓
        """
        orig_h, orig_w = frame_shape[:2]
        for box, label in zip(boxes, labels):
            real_w_m = _REF_WIDTHS_M.get(label.lower())
            if real_w_m is None:
                continue
            x1, y1, x2, y2 = box
            px_w = max(x2 - x1, 1)
            # Estimate real distance using pinhole model as bootstrap
            # real_dist = (real_width_m * focal_px) / pixel_width
            # For 4K frame (3840px wide), focal ~= 2800px (approx 70% of width)
            focal_px = orig_w * 0.73
            real_dist = (real_w_m * focal_px) / px_w
            real_dist = max(0.5, min(real_dist, 15.0))

            d_ref = self._median_roi(depth_map, box)
            if d_ref is None or d_ref <= 0:
                continue

            # scale = real_distance * D_ref
            new_scale = real_dist * d_ref
            if new_scale <= 0:
                continue

            self._scale = new_scale
            self._calibrated = True
            print(f"  [Depth] Calibrated: scale={self._scale:.1f} "
                  f"(ref={label} real_dist={real_dist:.1f}m D_ref={d_ref:.1f})")
            break

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _median_roi(self, depth_map, box) -> Optional[float]:
        x1, y1, x2, y2 = box
        h, w = depth_map.shape[:2]
        x1c, x2c = max(0, x1), min(x2, w)
        y1c, y2c = max(0, y1), min(y2, h)
        if x2c <= x1c or y2c <= y1c:
            return None
        roi = depth_map[y1c:y2c, x1c:x2c]
        return float(np.median(roi)) if roi.size > 0 else None

    def _smooth(self, track_id: Optional[int], depth: float) -> float:
        if track_id is None:
            return depth
        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=Config.DEPTH_SMOOTH_FRAMES)
        self._history[track_id].append(depth)
        return round(float(np.mean(self._history[track_id])), 2)

    # Refined dimensions (width_cm, height_cm) for COCO + 25 ROD assistive obstacle classes
    KNOWN_DIMS_CM = {
        "person": (50, 168),
        "car": (180, 145),
        "truck": (240, 280),
        "bus": (250, 300),
        "bicycle": (60, 105),
        "bike": (60, 105),
        "motorcycle": (75, 110),
        "dog": (35, 55),
        "cat": (25, 25),
        "chair": (50, 85),
        "bench": (140, 80),
        "couch": (180, 85),
        "stairs": (120, 100),
        "manhole": (70, 70),
        "dustbin": (45, 85),
        "plant pot": (40, 60),
        "potted plant": (30, 45),
        "electrical pole": (30, 250),
        "electrical box": (50, 80),
        "guard rail": (150, 90),
        "traffic cone": (35, 70),
        "teraffic barrel": (55, 95),
        "traffic barrel": (55, 95),
        "traffic sign": (60, 180),
        "fire hydrant": (30, 75),
        "bicycle rack": (120, 80),
        "pedestrian crosswalk": (250, 100),
        "bed": (150, 60),
        "dining table": (90, 75),
        "laptop": (35, 24),
        "cell phone": (8, 16),
        "bottle": (8, 25),
        "cup": (9, 12),
        "tv": (95, 60),
        "backpack": (35, 45),
        "umbrella": (80, 80),
        "handbag": (30, 25),
        "suitcase": (45, 65),
        "traffic light": (35, 90),
        "stop sign": (60, 60),
        "door": (85, 205),
    }

    def _heuristic(self, boxes, labels, frame_shape: Optional[Tuple[int, ...]] = None) -> List[Optional[float]]:
        """
        High-precision aspect-ratio aware geometric metric depth estimator.
        Uses both real-world width and height with phone camera focal calibration.
        """
        results = []
        # Dynamic focal length based on image dimensions (typical smartphone camera FOV ~ 65-70 deg)
        if frame_shape and len(frame_shape) >= 2:
            fh, fw = frame_shape[:2]
            focal_px = max(fw, fh) * 0.78
        else:
            focal_px = Config.FOCAL_LENGTH_PX

        for i, box in enumerate(boxes):
            label = (labels[i] if labels and i < len(labels) else "unknown").lower()
            x1, y1, x2, y2 = box
            px_w = max(x2 - x1, 1)
            px_h = max(y2 - y1, 1)

            dims = self.KNOWN_DIMS_CM.get(label)
            if dims:
                real_w, real_h = dims
                # Determine whether height or width is more reliable based on aspect ratio
                dist_from_w = (real_w * focal_px) / (px_w * 100.0)
                dist_from_h = (real_h * focal_px) / (px_h * 100.0)

                # Upright objects like persons, bottles, chairs: height is much less prone to perspective skew
                if real_h > real_w * 1.3:
                    # Weight height 75%, width 25%
                    dist = 0.75 * dist_from_h + 0.25 * dist_from_w
                elif real_w > real_h * 1.3:
                    # Wide objects like cars, couches: weight width 75%
                    dist = 0.75 * dist_from_w + 0.25 * dist_from_h
                else:
                    dist = 0.5 * dist_from_w + 0.5 * dist_from_h
            else:
                real_w = Config.KNOWN_WIDTHS_CM.get(label, Config.AVG_OBJECT_WIDTH_CM)
                dist = (real_w * focal_px) / (px_w * 100.0)

            # Clamp to plausible detection range (0.3m to 15.0m)
            dist = max(0.3, min(round(dist, 2), 15.0))
            results.append(dist)
        return results
