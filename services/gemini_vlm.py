import os
import cv2
import numpy as np
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

class GeminiVLMService:
    """
    Multimodal Visual Question Answering for Visiona AI.
    Powered by Google Gemini 3.5 Flash.
    """

    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY", "")
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
        self.client = None
        self.is_loaded = False

        if self.api_key and not self.api_key.startswith("your_"):
            try:
                from google import genai
                self.client = genai.Client(api_key=self.api_key)
                self.is_loaded = True
                print(f"  [VLM] Gemini 3.5 Flash initialized successfully (Model: {self.model_name})")
            except Exception as e:
                print(f"  [VLM] Gemini initialization warning: {e}")
                self.is_loaded = False
        else:
            print("  [VLM] GEMINI_API_KEY not set in .env. Visual reasoning disabled.")

    def ask_visual_question(
        self,
        frame: np.ndarray,
        question: str = "Describe what is in front of me clearly and concisely.",
        spatial_summary: str = "",
    ) -> str:
        """
        Submits visual frame + local YOLO spatial telemetry to Gemini and returns concise speech-oriented response.
        """
        if not self.is_loaded or self.client is None:
            return "Visual AI is not configured. Please check your API key."

        if frame is None or frame.size == 0:
            return "No camera image available to analyze."

        try:
            # Convert OpenCV BGR to PIL RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            system_instruction = (
                "You are Visiona, a calm, attentive, and reliable assistive guide for a visually impaired user. "
                "Speak in a gentle, unhurried, reassuring cadence. "
                "Describe key landmarks, spatial positions (ahead, on your left, on your right), and immediate obstacles "
                "directly from the image. "
                "Keep your response concise, between 15 to 25 words, strictly natural speech without bullet points, asterisks, or markdown."
            )

            prompt = f"{system_instruction}\nUser question: {question}"
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, pil_img]
            )

            text = response.text.strip() if response and response.text else "I could not analyze the scene."
            return text
        except Exception as e:
            print(f"  [VLM] Gemini request error: {e}")
            return "Visual reasoning temporarily unavailable."

gemini_vlm = GeminiVLMService()
