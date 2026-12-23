import re
import os
import cv2
import numpy as np
from typing import Dict, Any, List

class OCRReader:
    """
    Intelligent Optical Character Recognition for Visiona AI.
    Transferred and adapted from Lumin's reading capability, powered by local EasyOCR on CPU.
    """

    def __init__(self, languages: List[str] = None):
        self.languages = languages or ["en"]
        self.reader = None
        self.is_loaded = False
        self._load_engine()

    def _load_engine(self):
        try:
            import easyocr
            model_dir = os.path.expanduser("~/.EasyOCR/model")
            det_model = os.path.join(model_dir, "craft_mlt_25k.pth")
            rec_model = os.path.join(model_dir, "english_g2.pth")

            if os.path.exists(det_model) and os.path.exists(rec_model):
                self.reader = easyocr.Reader(self.languages, gpu=False, download_enabled=False, verbose=False)
                self.is_loaded = True
                print("  [OCR] Local EasyOCR Engine loaded successfully on CPU.")
            else:
                self.reader = easyocr.Reader(self.languages, gpu=False, download_enabled=True, verbose=False)
                self.is_loaded = True
                print("  [OCR] EasyOCR Engine downloaded and initialized.")
        except Exception as e:
            print(f"  [OCR] EasyOCR initialization notice: {e}")
            self.is_loaded = False

    def extract_and_summarize(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Extracts visible text and formats a safe, concise spoken summary for a blind commuter.
        """
        if frame is None or frame.size == 0:
            return {"text": "", "spoken": "No image available to read."}

        if not self.is_loaded or self.reader is None:
            self._load_engine()
            if not self.is_loaded:
                return {"text": "", "spoken": "Text reading engine is initializing. Please try again."}

        try:
            import torch
            with torch.inference_mode():
                # Advanced contrast preprocessing for mobile camera capture
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) > 2 else frame
                # CLAHE enhances local contrast without blowing out bright areas
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                ocr_output = self.reader.readtext(enhanced)

            # Sort top-to-bottom so lines are read in natural order
            ocr_output = sorted(ocr_output, key=lambda item: float(item[0][0][1]) if item and item[0] else 0.0)

            extracted_lines = []
            for item in ocr_output:
                text = item[1].strip()
                conf = float(item[2])
                if text and conf > 0.25:
                    extracted_lines.append(text)

            if not extracted_lines:
                return {
                    "text": "",
                    "spoken": "No clear text detected. Hold the document or packaging steady in front of the camera."
                }

            full_text = " ".join(extracted_lines)
            lower_text = full_text.lower()

            # Structured Parsing
            spoken_parts = []

            # 1. Read ALL detected text lines (capped only at 400 chars for very dense pages)
            all_spoken_text = ", ".join(extracted_lines)
            if len(all_spoken_text) > 400:
                all_spoken_text = all_spoken_text[:400].rsplit(" ", 1)[0] + "..."
            spoken_parts.append(f"Read: {all_spoken_text}")

            # 2. Price
            price_match = re.search(r'(?:mrp|rs\.?|inr|\$)\s*[:.]?\s*([0-9]+(?:\.[0-9]{2})?)', lower_text)
            if price_match:
                spoken_parts.append(f"Price: {price_match.group(1)}")

            # 3. Expiration Date
            exp_match = re.search(r'(?:exp|expiry|best\s+before)[\s.:/-]*([0-9]{1,2}[/-][0-9]{2,4}|[a-z]{3,4}\s*[0-9]{2,4})', lower_text)
            if exp_match:
                spoken_parts.append(f"Expires: {exp_match.group(1).upper()}")

            spoken_summary = ". ".join(spoken_parts) + "."
            return {
                "text": full_text,
                "lines": extracted_lines,
                "spoken": spoken_summary
            }

        except Exception as e:
            print(f"  [OCR] Extraction error: {e}")
            return {"text": "", "spoken": "Could not read text clearly."}

ocr_reader = OCRReader()
