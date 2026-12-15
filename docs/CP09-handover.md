# CP09 — Hackathon MVP handover

Core recording, analysis, history, heatmap and PDF workflow passed operator checks. Browser narration is a new feature requiring local verification. It is not ElevenLabs synthesis.

Research endpoint: POST /api/v1/research/parkinsons/predict-features. Requires 22 compatible named features; do not substitute microphone-derived approximations. Model loading passed; actual prediction and independent clinical validation remain pending.

Gemini authentication passed; generation pending. ElevenLabs TTS and voice ID pending. Keep API keys in ignored backend/.env; never commit credentials. Start backend with --env-file .env.

Before public deployment: replace development secret, review consent and data retention, restrict CORS, review npm audit, verify production database and storage.

Retain feature/audio-processing and develop after PR. Coordinate target branch with team lead.
