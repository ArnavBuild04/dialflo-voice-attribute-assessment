# Caller Language Identification — Submission Summary

## 1. Why Language Identification
For a voice-AI platform handling Indian callers with no prior contact context, **spoken language** is the highest-leverage turn-1 signal: it immediately selects the downstream ASR model, LLM prompt language, and TTS voice. Age bracket and gender remain `"unknown"` (`confidence: 0.0`) per the single-attribute scope.

---

## 2. Model Selection & Dev-Split Threshold Tuning
We benchmarked open-weights, CPU-viable candidates side by side on 5s @ 16 kHz clips:

1. **Primary — `speechbrain/lang-id-voxlingua107-ecapa` (Apache-2.0, ~21M params):**
   - Ran in **`34.6 ms` median** on 5s CPU clips and separated Indic languages cleanly (`bn: 0.985`, `hi: 0.996`, `kn: 0.998`, `ta: 0.999`, `te: 0.992`).
   - **Measured blind spot:** Misclassified Indian-accented English (`en_in`) into non-target acoustic sinks (`la: 0.427`, `cy: 0.840`, `hi: 0.897`).
2. **Fallback — `faster-whisper` `base` `int8` (MIT, ~74M params):**
   - Ran in **`403.9 ms` median** on 5s CPU clips (fixed 30s Mel encoder window), weaker on standalone Indic separation (`kn: 0.392`, `bn: 0.546`), **but** resolved `en_in` accurately (`0.921–0.991`).
3. **Why not larger models?** Meta `mms-lid-126/256` (~1B params, CC-BY-NC 4.0) exceeds the 500 ms CPU budget (`1–3.5s` stock PyTorch).

**Decision policy (`app/inference.py`), tuned on FLEURS `validation` (`N = 130` clips, 5s):**
- Sweeping `(p_thr, fb_thr)` on `validation` showed **`p_thr = 0.75, fb_thr = 0.80`** improved accuracy from `74.6%` (`p_thr = 0.92`) to **`80.8%`** while cutting mean latency from `159.3 ms` to **`101.6 ms`** (`ECE = 0.0559`).
- **Policy rules:**
  1. `primary >= 0.75` → trust VoxLingua107 immediately (skips fallback).
  2. `primary < 0.75` → run Whisper `base` fallback:
     - Agreement (`primary == fallback`, `max >= 0.50`) → accept with calibrated mean confidence `(primary + fallback) / 2` (reduced test answered ECE vs `max()` from `0.0564` to `0.0461` at `0.92`).
     - Disagreement with `primary < 0.50` and `fallback >= 0.80` → trust Whisper fallback.
     - All other disagreements (including `0.50 <= primary < 0.75`, preventing `hi -> ur` overrides) → return `"unknown"` (`0.0`).

---

## 3. Google FLEURS Evaluation Results (Held-Out `test` Split)

### A. Clean Speech (`13` supported languages × `40` clips = `520` clips, `quality_gate=True`, `p_thr=0.75, fb_thr=0.80`)

| Crop | N | Accuracy (Gated) | Unknown % | Fallback % | ECE (All) | ECE (Answered) | Mean Inference (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1s** | 520 | 0.0% | 100.0% | 0.0% | 0.0000 | 0.0000 | 0.0 |
| **2s** | 520 | 33.3% | 52.5% | 42.9% | 0.0967 | 0.2035 | 190.8 |
| **3s** | 520 | 60.0% | 28.1% | 31.7% | 0.0675 | 0.0939 | 154.0 |
| **5s** | 520 | **75.2%** | 15.6% | 20.2% | 0.0579 | **0.0686** | **117.1** |

* **5s per-language accuracy (`p_thr=0.75`):** `en_us: 100.0%`, `as_in: 97.5%`, `ne_np: 90.0%`, `te_in: 87.5%`, `hi_in: 85.0%`, `bn_in: 82.5%`, `ml_in: 80.0%`, `gu_in: 75.0%`, `mr_in: 72.5%`, `kn_in: 67.5%`, `ta_in: 65.0%`, `pa_in: 55.0%`, `ur_pk: 20.0%`.

### B. Noisy Real-World Speech (`test` split + `10 dB` SNR additive Gaussian noise, `13` languages × `10` clips = `130` clips, `5s`, gated)
* **`audio_quality` breakdown:** **`120 degraded` (92.3%)**, `10 good` (7.7%), **`0 insufficient`** (correctly degrades confidence flag without rejecting intelligible noisy speech).
* **5s noisy accuracy (`p_thr=0.75, fb_thr=0.80`):** **`71.5%`** (`16.9%` `"unknown"`, `25.4%` fallback rate, answered `ECE = 0.0912`, mean inference **`133.7 ms`**).

---

## 4. Latency Breakdown
Measured on **Apple M3 Pro (arm64, 11 cores, 18 GB RAM, macOS Darwin)** with `MAX_CONCURRENT_INFERENCES=1` and `INFERENCE_CPU_THREADS=2`:

| Measurement | Scope | p50 | p95 | Mean |
| :--- | :--- | :---: | :---: | :---: |
| **End-to-end `POST /analyze` (`N = 24`, WAV + WebM/Opus)** | Multipart parse + `ffmpeg` pipe + VAD + inference | **93.5 ms** | **496.6 ms** | — |
| End-to-end primary path (`N = 16`) | No fallback | **84.0 ms** | **104.2 ms** | — |
| End-to-end fallback path (`N = 8`) | Primary + Whisper `base` | **486.5 ms** | **497.0 ms** | — |
| Primary inference only (`N = 520` FLEURS `5s`) | `VoxLingua107-ECAPA` (`fp32`) | 34.6 ms | 37.9 ms | 35.3 ms |
| Fallback inference only (`N = 520` FLEURS `5s`) | `faster-whisper base` (`int8`) | 403.9 ms | 433.0 ms | 407.2 ms |

---

## 5. Privacy & Concurrency Architecture
* **Zero disk writes (even > 1 MB):** `POST /analyze` streams `request.stream()` through `python_multipart.MultipartParser` directly into a bounded RAM `bytearray` (`MAX_AUDIO_BYTES = 10 MB`), avoiding Starlette's `1 MB` `SpooledTemporaryFile` disk spill. `app/audio.py` decodes via `ffmpeg` `pipe:0` → `pipe:1` (`f32le` PCM), and `WS /ws/analyze` buffers chunks in a `bytearray` cleared in `finally`.
* **No PII in logs or browser uploads:** Browser UI (`app/static/index.html`) strips local filenames (`"upload.audio"` / `"recording.webm"`). `logging.basicConfig(level=INFO)` emits only `contact_id`, `audio_quality` + reason codes, ISO language code, confidence, `processing_ms`, and error class names / `ffmpeg` exit codes.
* **Bounded concurrency:** `get_predictor()` uses double-checked locking; `Predictor.predict` serializes model calls (`MAX_CONCURRENT_INFERENCES=1`, `INFERENCE_CPU_THREADS=2`); `run_analysis_pipeline` bounds `ffmpeg` jobs (`MAX_CONCURRENT_PIPELINES=4`); `WS /ws/analyze` caps active sockets (`MAX_WS_CONNECTIONS=8`).

---

## 6. Honest Limitations
1. **Unsupported Odia (`or`) & minor dialects:** Neither VoxLingua107 nor Whisper supports Odia, so `or_in` was excluded from eval accuracy totals (`77.5%` returned `"unknown"` when probed separately). Konkani, Maithili, Bhojpuri, Santali, Kashmiri, and Manipuri are also unsupported.
2. **Hindi/Urdu overlap (`ur_pk: 20.0%`) & `en_in` trade-off:** Spoken Urdu frequently classifies as `hi`. Disallowing Whisper overrides when `primary >= 0.50` stops `hi -> ur` overrides, though Indian-English clips where VoxLingua107 scores `>= 0.50` on an acoustic sink (`la`/`cy`/`hi`) resolve to `"unknown"` instead of `en`.
3. **Very short clips (`1s`):** With `MIN_SPEECH_DURATION_SEC = 1.0`, 1s clips are gated as `"insufficient"`.
4. **Non-seekable `pipe:0` containers:** `.mp4`/`.m4a` files with a trailing `moov` atom fail `ffmpeg` pipe decoding and degrade safely to `audio_quality="insufficient"`.

---

## 7. Next Steps
1. Fine-tune or distill an Indic-focused LID head (e.g., AI4Bharat/MMS + `en_in`) to add Odia (`or`), separate Hindi/Urdu, and lift `pa_in`/`kn_in`/`ta_in`.
2. Scale Uvicorn workers behind a reverse proxy with TLS (`MAX_CONCURRENT_INFERENCES=1` per worker).
