"""GET /, POST /analyze, and WS /ws/analyze for caller language inference.

Privacy: multipart uploads are streamed directly from request.stream() into an
in-memory bytearray (zero disk spooling even above 1 MB), processed in a bounded
worker pool strictly in memory for the duration of the request, never written
to disk by application code, and never logged (nor are filenames).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from python_multipart.multipart import MultipartParser, parse_options_header

from app.audio import MAX_AUDIO_BYTES, AudioDecodeError, assess_quality, load_audio
from app.inference import Predictor, unknown_attributes
from app.models import AnalyzeResponse, Attribute, WsAnalyzeResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)

MAX_MULTIPART_OVERHEAD_BYTES: int = 64 * 1024
MAX_CONCURRENT_PIPELINES: int = max(1, int(os.getenv("MAX_CONCURRENT_PIPELINES", "4")))
MAX_WS_CONNECTIONS: int = max(1, int(os.getenv("MAX_WS_CONNECTIONS", "8")))
WS_MAX_DURATION_SEC: float = 12.0
WS_DECODE_INTERVAL_SEC: float = 1.0
WS_EARLY_STOP_CONFIDENCE: float = 0.9

_UI_HTML_PATH: Path = Path(__file__).resolve().parent / "static" / "index.html"
_predictor: Predictor | None = None
_predictor_lock = threading.Lock()
_pipeline_semaphore = threading.BoundedSemaphore(MAX_CONCURRENT_PIPELINES)
_ws_lock = asyncio.Lock()
_active_ws_connections: int = 0


def get_predictor() -> Predictor:
    """Return the shared Predictor instance using double-checked locking."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = Predictor()
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(get_predictor)
    yield


app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)


async def read_bounded_multipart_audio(
    request: Request,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> bytes:
    """Stream multipart/form-data 'audio' part strictly in RAM without disk spooling."""
    content_type = request.headers.get("content-type", "")
    media_type, params = parse_options_header(content_type.encode("latin-1"))
    boundary = params.get(b"boundary")
    if media_type.lower() != b"multipart/form-data" or not boundary:
        raise HTTPException(status_code=422, detail="Expected multipart/form-data with boundary.")

    audio_buf = bytearray()
    header_name = bytearray()
    header_val = bytearray()
    in_audio_part = False
    found_audio_part = False
    total_stream_bytes = 0
    max_stream_bytes = max_bytes + MAX_MULTIPART_OVERHEAD_BYTES

    def on_part_begin() -> None:
        nonlocal in_audio_part
        in_audio_part = False
        header_name.clear()
        header_val.clear()

    def on_header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        header_val.extend(data[start:end])

    def on_header_end() -> None:
        nonlocal in_audio_part, found_audio_part
        if header_name.decode("latin-1", errors="ignore").strip().lower() == "content-disposition":
            _, disp_params = parse_options_header(bytes(header_val))
            if disp_params.get(b"name") == b"audio":
                in_audio_part = True
                found_audio_part = True
        header_name.clear()
        header_val.clear()

    def on_part_data(data: bytes, start: int, end: int) -> None:
        if not in_audio_part:
            return
        chunk_len = end - start
        if len(audio_buf) + chunk_len > max_bytes:
            logger.warning("Upload rejected: payload exceeded %d byte limit", max_bytes)
            raise AudioDecodeError(
                f"Audio payload exceeds maximum allowed size of {max_bytes} bytes."
            )
        audio_buf.extend(data[start:end])

    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": on_part_begin,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
            "on_part_data": on_part_data,
        },
        max_size=max_stream_bytes,
    )

    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_stream_bytes += len(chunk)
            if total_stream_bytes > max_stream_bytes:
                logger.warning("Upload rejected: multipart stream exceeded limit")
                raise AudioDecodeError("Multipart stream exceeds maximum allowed size.")
            parser.write(chunk)
        parser.finalize()
    except AudioDecodeError:
        audio_buf.clear()
        raise
    except Exception as exc:
        audio_buf.clear()
        logger.warning("Multipart parse failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=422, detail="Malformed multipart payload.") from exc

    if not found_audio_part:
        raise HTTPException(status_code=422, detail="Missing 'audio' multipart field.")

    if len(audio_buf) == 0:
        logger.warning("Upload rejected: empty payload")
        raise AudioDecodeError("Audio payload is empty.")

    result = bytes(audio_buf)
    audio_buf.clear()
    return result


def run_analysis_pipeline(raw: bytes) -> tuple[str, dict[str, Attribute]]:
    """Run bounded decode, quality gating, and model inference synchronously."""
    with _pipeline_semaphore:
        wave, sr = load_audio(raw)
        quality = assess_quality(wave, sr)
        if quality == "insufficient":
            return quality, unknown_attributes()
        attrs = get_predictor().predict(wave, sr)
        return quality, attrs


def should_early_stop(
    quality: str,
    attrs: dict[str, Attribute],
    confidence_threshold: float = WS_EARLY_STOP_CONFIDENCE,
) -> bool:
    """Stop streaming early once quality is good and confidence reaches threshold."""
    lang = attrs["language"]
    return (
        quality == "good"
        and lang.prediction != "unknown"
        and lang.confidence >= confidence_threshold
    )


def build_ws_payload(
    contact_id: str,
    quality: str,
    attrs: dict[str, Attribute],
    processing_ms: int,
    final: bool,
) -> dict[str, Any]:
    """Build a schema-validated JSON payload for WS /ws/analyze."""
    return WsAnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
        final=final,
    ).model_dump()


def _is_end_message(text: str) -> bool:
    cleaned = text.strip()
    if cleaned.lower() == "end":
        return True
    try:
        parsed = json.loads(cleaned)
        return isinstance(parsed, dict) and str(parsed.get("type", "")).lower() == "end"
    except ValueError:
        return False


async def _safe_evaluate_buffer(raw_bytes: bytes) -> tuple[str, dict[str, Attribute]]:
    if not raw_bytes:
        return "insufficient", unknown_attributes()
    try:
        return await run_in_threadpool(run_analysis_pipeline, raw_bytes)
    except AudioDecodeError:
        return "insufficient", unknown_attributes()
    except Exception as exc:
        logger.warning("WS inference failure error=%s", type(exc).__name__)
        return "insufficient", unknown_attributes()


async def handle_ws_analyze(
    websocket: WebSocket,
    max_duration_sec: float = WS_MAX_DURATION_SEC,
    decode_interval_sec: float = WS_DECODE_INTERVAL_SEC,
    max_buffer_bytes: int = MAX_AUDIO_BYTES,
    max_connections: int = MAX_WS_CONNECTIONS,
) -> None:
    """Buffer MediaRecorder chunks in memory and emit progressive predictions."""
    global _active_ws_connections
    async with _ws_lock:
        if _active_ws_connections >= max_connections:
            await websocket.close(code=1013, reason="Server busy")
            return
        _active_ws_connections += 1

    await websocket.accept()
    contact_id = str(uuid.uuid4())
    buf = bytearray()
    start_t = time.monotonic()
    last_eval_t = 0.0

    try:
        while True:
            remaining = max_duration_sec - (time.monotonic() - start_t)
            if remaining <= 0:
                t0 = time.perf_counter()
                quality, attrs = await _safe_evaluate_buffer(bytes(buf))
                ms = int((time.perf_counter() - t0) * 1000)
                await websocket.send_json(build_ws_payload(contact_id, quality, attrs, ms, final=True))
                break

            try:
                msg = await asyncio.wait_for(websocket.receive(), timeout=remaining)
            except asyncio.TimeoutError:
                t0 = time.perf_counter()
                quality, attrs = await _safe_evaluate_buffer(bytes(buf))
                ms = int((time.perf_counter() - t0) * 1000)
                await websocket.send_json(build_ws_payload(contact_id, quality, attrs, ms, final=True))
                break
            except WebSocketDisconnect:
                break

            if msg.get("type") == "websocket.disconnect":
                break

            text = msg.get("text")
            if text is not None and _is_end_message(text):
                t0 = time.perf_counter()
                quality, attrs = await _safe_evaluate_buffer(bytes(buf))
                ms = int((time.perf_counter() - t0) * 1000)
                await websocket.send_json(build_ws_payload(contact_id, quality, attrs, ms, final=True))
                break

            chunk = msg.get("bytes")
            if not chunk:
                continue

            if len(buf) + len(chunk) > max_buffer_bytes:
                logger.warning("WS upload rejected: buffer exceeded %d bytes", max_buffer_bytes)
                await websocket.send_json(
                    build_ws_payload(contact_id, "insufficient", unknown_attributes(), 0, final=True)
                )
                break

            buf.extend(chunk)
            now = time.monotonic()
            if last_eval_t != 0.0 and (now - last_eval_t) < decode_interval_sec:
                continue

            last_eval_t = now
            t0 = time.perf_counter()
            quality, attrs = await _safe_evaluate_buffer(bytes(buf))
            ms = int((time.perf_counter() - t0) * 1000)
            is_final = should_early_stop(quality, attrs)
            await websocket.send_json(
                build_ws_payload(contact_id, quality, attrs, ms, final=is_final)
            )
            if is_final:
                break
    finally:
        buf.clear()
        async with _ws_lock:
            _active_ws_connections = max(0, _active_ws_connections - 1)
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(_UI_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/healthz")
async def healthz() -> dict:
    return {"ok": True}


@app.post(
    "/analyze",
    response_model=AnalyzeResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["audio"],
                        "properties": {"audio": {"type": "string", "format": "binary"}},
                    }
                }
            },
        }
    },
)
async def analyze(request: Request) -> AnalyzeResponse:
    t0 = time.perf_counter()
    contact_id = str(uuid.uuid4())
    quality = "insufficient"
    attrs = unknown_attributes()

    try:
        raw = await read_bounded_multipart_audio(request, max_bytes=MAX_AUDIO_BYTES)
        quality, attrs = await run_in_threadpool(run_analysis_pipeline, raw)
    except HTTPException:
        raise
    except AudioDecodeError:
        quality = "insufficient"
        attrs = unknown_attributes()
    except Exception as exc:
        logger.warning(
            "Unexpected inference failure contact_id=%s error=%s",
            contact_id,
            type(exc).__name__,
        )
        quality = "insufficient"
        attrs = unknown_attributes()

    processing_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "analyze contact_id=%s audio_quality=%s language=%s confidence=%.3f processing_ms=%d",
        contact_id,
        quality,
        attrs["language"].prediction,
        attrs["language"].confidence,
        processing_ms,
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=attrs["gender"],
        age_bracket=attrs["age_bracket"],
        language=attrs["language"],
        processing_ms=processing_ms,
        audio_quality=quality,
    )


@app.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket) -> None:
    await handle_ws_analyze(
        websocket,
        max_duration_sec=WS_MAX_DURATION_SEC,
        decode_interval_sec=WS_DECODE_INTERVAL_SEC,
        max_buffer_bytes=MAX_AUDIO_BYTES,
        max_connections=MAX_WS_CONNECTIONS,
    )
