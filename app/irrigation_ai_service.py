"""Gemini-powered plain-language explanation for the deterministic irrigation estimate."""

from __future__ import annotations

import httpx


class IrrigationAIError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class GeminiIrrigationExplainer:
    """Use Gemini only to explain a calculation; it does not choose irrigation thresholds."""

    API_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str | None, model: str = "gemini-3.5-flash-lite", timeout_seconds: float = 15.0) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def explain(self, *, district: str, crop: str, stage: str, moisture: float,
                      trigger: float, target: float, root_depth_cm: float) -> dict[str, object]:
        if not self.api_key:
            raise IrrigationAIError("AI helper is not set up yet. Add a Gemini API key to the backend settings.", 503)

        needs_attention = moisture < trigger
        estimate_mm = max(0.0, (target - moisture) / 100.0 * root_depth_cm * 10.0) if needs_attention else 0.0
        facts = (
            f"Area: {district}. Crop: {crop}; growth stage: {stage}. "
            f"Farmer-entered soil reading: {moisture:.1f}%. Farmer-entered watering trigger: {trigger:.1f}%. "
            f"Farmer-entered target: {target:.1f}%. Farmer-entered root depth: {root_depth_cm:.0f} cm. "
            f"The app's fixed arithmetic says: {'below the entered trigger; watering may be worth checking' if needs_attention else 'not below the entered trigger'}; "
            f"rough estimated amount to reach the entered target: {estimate_mm:.1f} mm."
        )
        prompt = (
            "Explain the following app calculation to a farmer in simple, friendly English, in 2 or 3 short sentences. "
            "Only explain the supplied facts. Do not change the result or calculate a different amount. "
            "Do not invent weather, rain, soil type, sensor verification, crop-specific thresholds, or field conditions. "
            "Say the reading and settings were entered by the farmer, the amount is a rough estimate, and they should check the field before watering. "
            "Do not present yourself as an agronomist and do not make a definite command to irrigate.\n\n" + facts
        )
        url = self.API_URL.format(model=self.model)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    url,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 180},
                    },
                )
        except httpx.TimeoutException as exc:
            raise IrrigationAIError("Gemini took too long to answer. Please try again.", 504) from exc
        except httpx.HTTPError as exc:
            raise IrrigationAIError("Could not reach Gemini. Please try again later.", 502) from exc

        if response.status_code == 429:
            raise IrrigationAIError("Gemini is busy or its free quota is used up. Please try again later.", 503)
        if response.status_code in (401, 403):
            raise IrrigationAIError("Gemini rejected this API key or project. Check the key and AI Studio access.", 503)
        if response.is_error:
            raise IrrigationAIError("Gemini could not answer this request. Please try again later.", 502)
        try:
            data = response.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise IrrigationAIError("Gemini returned an answer we could not read. Please try again.", 502) from exc
        if not text:
            raise IrrigationAIError("Gemini did not return an explanation. Please try again.", 502)

        return {
            "explanation": text[:900],
            "model": self.model,
            "inputs_are_farmer_entered": True,
            "estimated_water_mm": round(estimate_mm, 1),
            "watering_may_be_needed": needs_attention,
            "disclaimer": "AI explains the app's rough calculation only. It does not use a live sensor or forecast and does not decide whether your field needs water.",
        }
