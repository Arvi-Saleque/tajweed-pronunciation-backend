import json
import os
import tempfile

import azure.cognitiveservices.speech as speechsdk
from dotenv import load_dotenv
from fastapi import FastAPI, Query, Request

load_dotenv()

SPEECH_KEY = os.getenv("SPEECH_KEY")
SPEECH_REGION = os.getenv("SPEECH_REGION")

app = FastAPI(title="Tajweed Runner Pronunciation API")


@app.get("/")
def root():
    return {
        "status": "running",
        "message": "Pronunciation backend is ready",
        "speech_key_loaded": SPEECH_KEY is not None,
        "speech_region": SPEECH_REGION,
    }


@app.post("/assess")
async def assess_pronunciation(
    request: Request,
    expected_text: str = Query(...),
    language: str = Query("en-US"),
):
    audio_bytes = await request.body()

    if not audio_bytes:
        return {
            "success": False,
            "error": "No audio received",
        }

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(audio_bytes)
        temp_audio_path = temp_audio.name

    try:
        speech_config = speechsdk.SpeechConfig(
            subscription=SPEECH_KEY,
            region=SPEECH_REGION,
        )

        audio_config = speechsdk.audio.AudioConfig(
            filename=temp_audio_path
        )

        pronunciation_config = speechsdk.PronunciationAssessmentConfig(
            reference_text=expected_text,
            grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
            granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
            enable_miscue=True,
        )

        recognizer = speechsdk.SpeechRecognizer(
            speech_config=speech_config,
            language=language,
            audio_config=audio_config,
        )

        pronunciation_config.apply_to(recognizer)

        result = recognizer.recognize_once()

        if result.reason == speechsdk.ResultReason.Canceled:
            cancellation = speechsdk.CancellationDetails(result)
            return {
                "success": False,
                "error": "Azure recognition canceled",
                "reason": str(cancellation.reason),
                "details": cancellation.error_details,
            }

        if result.reason != speechsdk.ResultReason.RecognizedSpeech:
            return {
                "success": False,
                "error": "No recognizable speech found",
                "reason": str(result.reason),
            }

        raw_json = result.properties.get(
            speechsdk.PropertyId.SpeechServiceResponse_JsonResult
        )

        if not raw_json:
            return {
                "success": False,
                "error": "No JSON result from Azure",
            }

        azure_data = json.loads(raw_json)
        best = azure_data["NBest"][0]
        scores = best["PronunciationAssessment"]

        accuracy = scores.get("AccuracyScore", 0)
        fluency = scores.get("FluencyScore", 0)
        completeness = scores.get("CompletenessScore", 0)
        pronunciation = scores.get("PronScore", 0)

        threshold = 70
        correct = accuracy >= threshold and completeness >= 70

        return {
            "success": True,
            "correct": correct,
            "message": "Correct pronunciation!" if correct else "Try again!",
            "expected_text": expected_text,
            "recognized_text": best.get("Display", ""),
            "scores": {
                "accuracy": accuracy,
                "fluency": fluency,
                "completeness": completeness,
                "pronunciation": pronunciation,
            }
        }

    finally:
        try:
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
        except PermissionError:
            pass