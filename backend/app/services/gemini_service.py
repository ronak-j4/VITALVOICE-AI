"""Optional Gemini selection of preapproved recording tips; never medical advice."""
import os
import logging
import httpx

TIPS = {
    "quiet": "Choose a quiet room and reduce background noise.",
    "distance": "Keep the microphone at a consistent distance.",
    "task": "Repeat the same recording task under similar conditions.",
}


def select_recording_tip(quality_passed: bool, baseline_available: bool):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    if not key:
        return None
    # Only two boolean flags are shared; no audio, identifiers or medical findings.
    prompt = (f"Quality passed: {quality_passed}. Baseline available: {baseline_available}. "
              "Select one recording tip identifier: quiet, distance, task. Return only the identifier.")
    try:
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json={"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"maxOutputTokens": 512, "temperature": 0, "responseMimeType": "text/plain"}}, timeout=12.0,
        )
        response.raise_for_status()
        choice = response.json()["candidates"][0]["content"]["parts"][0]["text"].strip().lower()
        return TIPS.get(choice.strip("`\". "))
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
