"""Isolated demonstration endpoints; no patient data sent to TTS."""
import os
from datetime import datetime, timedelta, timezone
import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from app.core.deps import get_current_user
from app.services.analytics_service import build_analytics
from integration.hf_model_loader import FEATURE_NAMES

router = APIRouter(prefix='/demo', tags=['Demonstration'])

@router.get('/research-schema')
def research_schema(user=Depends(get_current_user)):
    return {'features': FEATURE_NAMES}

@router.get('/history')
def history(user=Depends(get_current_user)):
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = [{'time': start + timedelta(days=i), 'eligible': i < 5,
             'features': {'pitch_mean': 150 + (i % 3 - 1) * 2, 'hnr': 23 - max(0, i-5)*0.6,
                          'jitter': 0.5 + max(0, i-5)*0.06}} for i in range(12)]
    return {**build_analytics(rows), 'synthetic': True}

@router.post('/speech')
def speech(user=Depends(get_current_user)):
    key = os.getenv('ELEVENLABS_API_KEY', '').strip()
    voice = os.getenv('ELEVENLABS_VOICE_ID', '').strip()
    if not key or not voice or not voice.isalnum():
        raise HTTPException(503, 'Speech provider not configured')
    try:
        r = httpx.post(f'https://api.elevenlabs.io/v1/text-to-speech/{voice}',
            headers={'xi-api-key': key, 'Accept': 'audio/mpeg'},
            json={'text': 'Your VitalVoice AI report is ready. Review your acoustic measurements and recording guidance. This is not a medical diagnosis.', 'model_id': 'eleven_multilingual_v2'}, timeout=15)
        r.raise_for_status()
        if not r.headers.get('content-type', '').startswith('audio/') or not r.content:
            raise ValueError('Invalid audio response')
    except (httpx.HTTPError, ValueError):
        raise HTTPException(503, 'Speech provider unavailable') from None
    return Response(r.content, media_type='audio/mpeg', headers={'Cache-Control': 'no-store'})
