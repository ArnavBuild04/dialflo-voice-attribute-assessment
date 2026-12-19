# Project Guidelines

## Scope & Target Attribute
- Stick strictly to the problem statement in `README.md`; avoid unrequested features or scope expansion.
- Implement **language identification** (`language`) using **`speechbrain/lang-id-voxlingua107-ecapa`**.
- Keep `gender` and `age_bracket` at their default `"unknown"` (`confidence: 0.0`) values.

## API Contract
- Preserve the `POST /analyze` contract exactly as defined in `README.md` and `app/models.py`:
  - `contact_id`, `gender`, `age_bracket`, `language`, `processing_ms`, `audio_quality` (`"good" | "degraded" | "insufficient"`).
- Handle invalid, empty, or corrupted audio uploads gracefully by returning `audio_quality="insufficient"` and `"unknown"` predictions instead of HTTP 500 errors.

## Privacy & Audio PII
- Treat all incoming audio as PII and keep it strictly in memory for the duration of the request.
- **Never write audio to disk** (no temporary files; decode via in-memory buffers or `stdin`/`stdout` pipes).
- **Never log audio bytes, decoded waveforms, or uploaded filenames** (log only non-PII metadata such as `contact_id`, `processing_ms`, `audio_quality`, and error types).

## Engineering & Testing Practices
- Keep functions small, single-purpose, and cleanly decoupled so each step (decoding, quality assessment, inference) can be unit tested independently.
- Follow readable, idiomatic, type-annotated Python practices; load model weights once at startup rather than per request.
- Target `< 500ms` end-to-end CPU latency on a 5-second audio clip and ensure `docker compose up` works out of the box with only public weights.
