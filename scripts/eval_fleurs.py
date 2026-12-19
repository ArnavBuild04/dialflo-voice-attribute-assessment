"""Streaming Google FLEURS evaluation harness for spoken language identification.

Streams a bounded number of clips per language from `google/fleurs` (test split),
caches raw primary (VoxLingua107) and fallback (faster-whisper) outputs per
(clip, crop_sec) keyed by the Whisper model name, and computes:
  - Per-language accuracy (12 Indian languages + English + Odia -> "unknown")
  - Accuracy across 1s, 2s, 3s, and 5s crops
  - 10-bin confidence calibration table and Expected Calibration Error (ECE)
  - Zero-reinference threshold sweeps from the local JSONL cache
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root is importable when invoked as `python scripts/eval_fleurs.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.audio import TARGET_SR, assess_quality_details  # noqa: E402
from app.inference import (  # noqa: E402
    FALLBACK_OVERRIDE_THRESHOLD,
    MIN_AGREEMENT_CONFIDENCE,
    PRIMARY_CONFIDENCE_THRESHOLD,
    Predictor,
    select_prediction,
)

# 13 supported FLEURS test configs: English + 12 Indian languages.
# Odia (or_in) is intentionally excluded because neither VoxLingua107 nor Whisper
# supports Odia, so scoring it against expected="unknown" would conflate OOD
# rejection with supported-language accuracy.
FLEURS_LANGUAGE_MAP: dict[str, str] = {
    "en_us": "en",
    "as_in": "as",
    "bn_in": "bn",
    "gu_in": "gu",
    "hi_in": "hi",
    "kn_in": "kn",
    "ml_in": "ml",
    "mr_in": "mr",
    "ne_np": "ne",
    "pa_in": "pa",
    "ta_in": "ta",
    "te_in": "te",
    "ur_pk": "ur",
}

DEFAULT_CROPS: tuple[int, ...] = (1, 2, 3, 5)


def resample_to_16k(audio_arr: np.ndarray, orig_sr: int) -> np.ndarray:
    """Convert raw dataset waveform to mono float32 at 16 kHz."""
    arr = np.asarray(audio_arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1, dtype=np.float32)
    if orig_sr == TARGET_SR or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    new_len = max(1, int(round(arr.size * TARGET_SR / orig_sr)))
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def load_cache(cache_path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Load cached raw model outputs keyed by (config, clip_id, crop_sec)."""
    records: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not cache_path.exists():
        return records
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (str(row["config"]), str(row["clip_id"]), int(row["crop_sec"]))
            records[key] = row
    return records


def apply_decision_policy(
    row: dict[str, Any],
    primary_threshold: float,
    fallback_threshold: float,
    agreement_threshold: float,
    apply_quality_gate: bool = False,
) -> tuple[str, float, float, bool]:
    """Replay the decision policy on a cached record.

    Returns (prediction, confidence, effective_latency_ms, used_fallback).
    """
    if apply_quality_gate and row.get("quality") == "insufficient":
        return "unknown", 0.0, 0.0, False

    p_lang = str(row["primary_lang"])
    p_conf = float(row["primary_conf"])
    p_ms = float(row["primary_ms"])
    f_lang = str(row["fallback_lang"])
    f_conf = float(row["fallback_conf"])
    f_ms = float(row["fallback_ms"])

    used_fallback = p_lang == "unknown" or p_conf < primary_threshold
    fallback_arg = (f_lang, f_conf) if used_fallback else None
    attr = select_prediction(
        primary=(p_lang, p_conf),
        fallback=fallback_arg,
        primary_threshold=primary_threshold,
        fallback_override_threshold=fallback_threshold,
        min_agreement_confidence=agreement_threshold,
    )
    eff_ms = p_ms + (f_ms if used_fallback else 0.0)
    return attr.prediction, attr.confidence, eff_ms, used_fallback


def compute_ece(
    confidences: list[float],
    correct: list[bool],
    num_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin stats."""
    n = len(confidences)
    if n == 0:
        return 0.0, []

    conf_arr = np.asarray(confidences, dtype=np.float64)
    corr_arr = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0

    for idx in range(num_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        if idx == num_bins - 1:
            mask = (conf_arr >= lo) & (conf_arr <= hi)
        else:
            mask = (conf_arr >= lo) & (conf_arr < hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append({"range": f"[{lo:.1f}, {hi:.1f}]", "count": 0, "avg_conf": 0.0, "acc": 0.0, "gap": 0.0})
            continue
        avg_conf = float(np.mean(conf_arr[mask]))
        acc = float(np.mean(corr_arr[mask]))
        gap = abs(acc - avg_conf)
        ece += (count / n) * gap
        bins.append(
            {
                "range": f"[{lo:.1f}, {hi:.1f}]",
                "count": count,
                "avg_conf": avg_conf,
                "acc": acc,
                "gap": gap,
            }
        )

    return float(ece), bins


def _build_predictor(whisper_model: str, threads: int, model_cache_dir: Path) -> Predictor:
    import torch
    from faster_whisper import WhisperModel
    from speechbrain.inference.classifiers import EncoderClassifier

    torch.set_num_threads(max(1, threads))
    primary = EncoderClassifier.from_hparams(
        source="speechbrain/lang-id-voxlingua107-ecapa",
        savedir=str(model_cache_dir / "voxlingua107"),
        run_opts={"device": "cpu"},
    )
    fallback = WhisperModel(
        whisper_model,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, threads),
        download_root=str(model_cache_dir / "faster_whisper"),
    )
    return Predictor(primary_classifier=primary, fallback_whisper=fallback)


def add_additive_noise(wave_arr: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Add reproducible white Gaussian noise calibrated to the clip's RMS at `snr_db`."""
    sig_rms = float(np.sqrt(np.mean(wave_arr.astype(np.float64) ** 2)))
    if sig_rms <= 1e-8:
        return wave_arr
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    rng = np.random.default_rng(seed)
    noisy = wave_arr + rng.normal(0.0, noise_rms, size=wave_arr.shape).astype(np.float32)
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def populate_cache(
    cache_path: Path,
    whisper_model: str,
    clips_per_lang: int,
    crops: tuple[int, ...],
    threads: int,
    model_cache_dir: Path,
    configs: tuple[str, ...] | None = None,
    split: str = "test",
    noise_snr_db: float | None = None,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Stream FLEURS clips from `split` and cache raw primary + fallback outputs."""
    from datasets import load_dataset

    existing = load_cache(cache_path)
    max_crop = max(crops)
    target_configs = configs or tuple(FLEURS_LANGUAGE_MAP.keys())
    needed_configs: list[str] = []

    for cfg in target_configs:
        have_clips = {
            clip_id
            for (c, clip_id, crop_s) in existing
            if c == cfg and crop_s == max_crop
        }
        if len(have_clips) < clips_per_lang:
            needed_configs.append(cfg)

    if not needed_configs:
        print(f"Cache already complete at {cache_path} ({len(existing)} records).")
        return existing

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    predictor = _build_predictor(whisper_model, threads=threads, model_cache_dir=model_cache_dir)

    with cache_path.open("a", encoding="utf-8") as out_fh:
        for cfg in needed_configs:
            expected = FLEURS_LANGUAGE_MAP[cfg]
            ds = load_dataset(
                "google/fleurs",
                cfg,
                split=split,
                streaming=True,
                trust_remote_code=True,
            )

            collected_ids = {
                clip_id
                for (c, clip_id, crop_s) in existing
                if c == cfg and crop_s == max_crop
            }
            print(f"Streaming {cfg} ({split}, snr={noise_snr_db}, expected={expected}, cached={len(collected_ids)}/{clips_per_lang})...", flush=True)

            for row in ds:
                if len(collected_ids) >= clips_per_lang:
                    break
                clip_id = str(row["id"])
                audio_info = row["audio"]
                wave_arr = resample_to_16k(audio_info["array"], int(audio_info["sampling_rate"]))
                if wave_arr.size < max_crop * TARGET_SR:
                    continue

                for crop_sec in crops:
                    key = (cfg, clip_id, crop_sec)
                    if key in existing:
                        continue
                    crop_wave = np.ascontiguousarray(wave_arr[: crop_sec * TARGET_SR], dtype=np.float32)
                    if noise_snr_db is not None:
                        crop_wave = add_additive_noise(crop_wave, snr_db=noise_snr_db, seed=int(clip_id) if clip_id.isdigit() else 42)
                    quality, _ = assess_quality_details(crop_wave, TARGET_SR)

                    t0 = time.perf_counter()
                    p_lang, p_conf = predictor._predict_primary(crop_wave)
                    p_ms = (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    f_lang, f_conf = predictor._predict_fallback(crop_wave)
                    f_ms = (time.perf_counter() - t1) * 1000.0

                    record = {
                        "config": cfg,
                        "expected": expected,
                        "clip_id": clip_id,
                        "crop_sec": crop_sec,
                        "actual_sec": round(crop_wave.size / TARGET_SR, 2),
                        "quality": quality,
                        "primary_lang": p_lang,
                        "primary_conf": round(p_conf, 6),
                        "primary_ms": round(p_ms, 2),
                        "fallback_lang": f_lang,
                        "fallback_conf": round(f_conf, 6),
                        "fallback_ms": round(f_ms, 2),
                    }
                    out_fh.write(json.dumps(record) + "\n")
                    existing[key] = record

                collected_ids.add(clip_id)
                out_fh.flush()
                time.sleep(0.01)

            gc.collect()

    return existing


def render_report(
    records: list[dict[str, Any]],
    whisper_model: str,
    primary_threshold: float,
    fallback_threshold: float,
    agreement_threshold: float,
    apply_quality_gate: bool,
) -> None:
    """Print per-language, crop-duration, and calibration/ECE tables."""
    if not records:
        print("No cached records found.")
        return

    print(
        f"\n=== FLEURS EVAL REPORT (whisper={whisper_model}, "
        f"p_thr={primary_threshold:.2f}, fb_thr={fallback_threshold:.2f}, "
        f"agree_thr={agreement_threshold:.2f}, quality_gate={apply_quality_gate}) ==="
    )

    by_crop: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_crop[int(rec["crop_sec"])].append(rec)

    print("\n--- Accuracy & ECE by Crop Duration ---")
    print(f"{'Crop':>4} | {'N':>4} | {'Accuracy':>8} | {'Unk%':>6} | {'FB%':>6} | {'ECE(All)':>8} | {'ECE(Ans)':>8} | {'Avg ms':>7}")
    print("-" * 76)

    for crop_sec in sorted(by_crop):
        crop_recs = by_crop[crop_sec]
        confs_all, corr_all = [], []
        confs_ans, corr_ans = [], []
        unk_flags, fb_flags, latencies = [], [], []

        for r in crop_recs:
            pred, conf, ms, used_fb = apply_decision_policy(
                r, primary_threshold, fallback_threshold, agreement_threshold, apply_quality_gate
            )
            is_ok = pred == r["expected"]
            confs_all.append(conf)
            corr_all.append(is_ok)
            latencies.append(ms)
            fb_flags.append(used_fb)
            unk_flags.append(pred == "unknown")
            if pred != "unknown":
                confs_ans.append(conf)
                corr_ans.append(is_ok)

        ece_all, _ = compute_ece(confs_all, corr_all)
        ece_ans, _ = compute_ece(confs_ans, corr_ans)
        print(
            f"{crop_sec:>3}s | {len(crop_recs):>4} | {np.mean(corr_all)*100:>7.1f}% | "
            f"{np.mean(unk_flags)*100:>5.1f}% | {np.mean(fb_flags)*100:>5.1f}% | "
            f"{ece_all:>8.4f} | {ece_ans:>8.4f} | {np.mean(latencies):>7.1f}"
        )

    # Per-language breakdown on longest crop (typically 5s) + all crops combined
    max_crop = max(by_crop)
    by_lang_max: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lang_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lang_all[r["config"]].append(r)
        if int(r["crop_sec"]) == max_crop:
            by_lang_max[r["config"]].append(r)

    print(f"\n--- Per-Language Accuracy ({max_crop}s crop & All Crops) ---")
    print(f"{'Config':<7} | {'Exp':<7} | {'N':>3} | {f'Acc({max_crop}s)':>8} | {'Acc(All)':>8} | {f'Unk({max_crop}s)':>8} | {f'FB({max_crop}s)':>7} | {'Avg ms':>7}")
    print("-" * 78)

    for cfg in FLEURS_LANGUAGE_MAP:
        recs_max = by_lang_max.get(cfg, [])
        recs_all = by_lang_all.get(cfg, [])
        if not recs_max:
            continue
        exp = FLEURS_LANGUAGE_MAP[cfg]
        res_max = [
            apply_decision_policy(r, primary_threshold, fallback_threshold, agreement_threshold, apply_quality_gate)
            for r in recs_max
        ]
        res_all = [
            apply_decision_policy(r, primary_threshold, fallback_threshold, agreement_threshold, apply_quality_gate)
            for r in recs_all
        ]
        acc_max = np.mean([p == exp for p, _, _, _ in res_max]) * 100
        acc_all = np.mean([p == exp for p, _, _, _ in res_all]) * 100
        unk_max = np.mean([p == "unknown" for p, _, _, _ in res_max]) * 100
        fb_max = np.mean([fb for _, _, _, fb in res_max]) * 100
        ms_max = np.mean([ms for _, _, ms, _ in res_max])
        print(
            f"{cfg:<7} | {exp:<7} | {len(recs_max):>3} | {acc_max:>7.1f}% | {acc_all:>7.1f}% | "
            f"{unk_max:>7.1f}% | {fb_max:>6.1f}% | {ms_max:>7.1f}"
        )

    # Calibration table on max_crop (5s) for all predictions & answered-only
    confs_5s, corr_5s = [], []
    confs_5s_ans, corr_5s_ans = [], []
    for r in by_crop[max_crop]:
        pred, conf, _, _ = apply_decision_policy(
            r, primary_threshold, fallback_threshold, agreement_threshold, apply_quality_gate
        )
        ok = pred == r["expected"]
        confs_5s.append(conf)
        corr_5s.append(ok)
        if pred != "unknown":
            confs_5s_ans.append(conf)
            corr_5s_ans.append(ok)

    ece_5s_all, bins_all = compute_ece(confs_5s, corr_5s)
    ece_5s_ans, bins_ans = compute_ece(confs_5s_ans, corr_5s_ans)

    print(f"\n--- Calibration Table ({max_crop}s crop, Answered Predictions; ECE={ece_5s_ans:.4f}) ---")
    print(f"{'Bin':<12} | {'Count':>5} | {'Avg Conf':>8} | {'Accuracy':>8} | {'|Gap|':>7}")
    print("-" * 52)
    for b in bins_ans:
        print(f"{b['range']:<12} | {b['count']:>5} | {b['avg_conf']:>8.3f} | {b['acc']:>8.3f} | {b['gap']:>7.3f}")
    print(f"Overall {max_crop}s ECE (including unknown@0.0): {ece_5s_all:.4f} (bin [0.0,0.1] count={bins_all[0]['count']}, acc={bins_all[0]['acc']:.3f})")
    q_counts: dict[str, int] = defaultdict(int)
    for r in by_crop[max_crop]:
        q_counts[str(r.get("quality", "unknown"))] += 1
    print(f"{max_crop}s audio_quality breakdown: {dict(sorted(q_counts.items()))}")


def run_sweep(records: list[dict[str, Any]], crop_sec: int = 5) -> None:
    """Sweep primary & fallback thresholds purely from cached model outputs."""
    subset = [r for r in records if int(r["crop_sec"]) == crop_sec]
    if not subset:
        print("No records available for sweep.")
        return

    print(f"\n=== THRESHOLD SWEEP ({crop_sec}s crop, N={len(subset)}) ===")
    print(f"{'p_thr':>5} | {'fb_thr':>6} | {'Accuracy':>8} | {'Unk%':>6} | {'FB%':>6} | {'ECE(Ans)':>8} | {'Avg ms':>7}")
    print("-" * 64)

    for p_thr in (0.75, 0.85, 0.90, 0.92, 0.95):
        for fb_thr in (0.65, 0.75, 0.80, 0.85):
            all_ok, unks, fbs, lats, c_ans, ok_ans = [], [], [], [], [], []
            for r in subset:
                pred, conf, ms, fb = apply_decision_policy(
                    r, p_thr, fb_thr, MIN_AGREEMENT_CONFIDENCE, apply_quality_gate=False
                )
                ok = pred == r["expected"]
                all_ok.append(ok)
                unks.append(pred == "unknown")
                fbs.append(fb)
                lats.append(ms)
                if pred != "unknown":
                    c_ans.append(conf)
                    ok_ans.append(ok)
            ece_ans, _ = compute_ece(c_ans, ok_ans)
            print(
                f"{p_thr:>5.2f} | {fb_thr:>6.2f} | {np.mean(all_ok)*100:>7.1f}% | "
                f"{np.mean(unks)*100:>5.1f}% | {np.mean(fbs)*100:>5.1f}% | "
                f"{ece_ans:>8.4f} | {np.mean(lats):>7.1f}"
            )


def _recompute_config_quality(
    cfg: str,
    needed_clips: dict[str, list[int]],
) -> dict[tuple[str, str, int], str]:
    """Stream one FLEURS config and return updated quality labels without model inference."""
    from datasets import load_dataset

    remaining = set(needed_clips.keys())
    updates: dict[tuple[str, str, int], str] = {}
    print(f"Refreshing quality labels for {cfg} ({len(remaining)} clips)...", flush=True)
    ds = load_dataset(
        "google/fleurs",
        cfg,
        split="test",
        streaming=True,
        trust_remote_code=True,
    )
    for row in ds:
        if not remaining:
            break
        clip_id = str(row["id"])
        if clip_id not in remaining:
            continue
        audio_info = row["audio"]
        wave_arr = resample_to_16k(audio_info["array"], int(audio_info["sampling_rate"]))
        for crop_sec in needed_clips[clip_id]:
            crop_wave = np.ascontiguousarray(wave_arr[: crop_sec * TARGET_SR], dtype=np.float32)
            quality, _ = assess_quality_details(crop_wave, TARGET_SR)
            updates[(cfg, clip_id, crop_sec)] = quality
        remaining.remove(clip_id)
    return updates


def recompute_quality_in_cache(
    cache_path: Path,
    configs: tuple[str, ...] | None = None,
    workers: int = 4,
) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Refresh 'quality' labels for cached records using current app.audio rules without re-running models."""
    records = load_cache(cache_path)
    if not records:
        return records

    by_cfg: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for cfg, clip_id, crop_sec in records:
        if configs is None or cfg in configs:
            by_cfg[cfg][clip_id].append(crop_sec)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [
            pool.submit(_recompute_config_quality, cfg, needed)
            for cfg, needed in by_cfg.items()
        ]
        for fut in futures:
            for key, quality in fut.result().items():
                records[key]["quality"] = quality

    tmp_path = cache_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as out_fh:
        for rec in records.values():
            out_fh.write(json.dumps(rec) + "\n")
    tmp_path.replace(cache_path)
    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LID pipeline on Google FLEURS split.")
    parser.add_argument("--whisper-model", default="base", help="faster-whisper model name (cache key)")
    parser.add_argument("--split", default="test", choices=("test", "validation"), help="FLEURS dataset split")
    parser.add_argument("--noise-snr-db", type=float, default=None, help="Optional additive Gaussian noise SNR (dB)")
    parser.add_argument("--clips-per-lang", type=int, default=20, help="Target clips per language")
    parser.add_argument("--configs", default="", help="Optional comma-separated FLEURS configs subset")
    parser.add_argument("--crops", default="1,2,3,5", help="Comma-separated crop durations in seconds")
    parser.add_argument("--cache-dir", default=".eval_cache", help="Directory for cached model outputs")
    parser.add_argument("--model-cache-dir", default="", help="Optional model weights cache directory")
    parser.add_argument("--primary-threshold", type=float, default=PRIMARY_CONFIDENCE_THRESHOLD)
    parser.add_argument("--fallback-threshold", type=float, default=FALLBACK_OVERRIDE_THRESHOLD)
    parser.add_argument("--agreement-threshold", type=float, default=MIN_AGREEMENT_CONFIDENCE)
    parser.add_argument("--apply-quality-gate", action="store_true", help="Gate insufficient audio to unknown")
    parser.add_argument("--threads", type=int, default=2, help="Max CPU threads for torch/ctranslate2")
    parser.add_argument("--workers", type=int, default=4, help="Parallel I/O workers for --recompute-quality")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate from existing cache")
    parser.add_argument("--recompute-quality", action="store_true", help="Refresh quality labels on cached clips without re-running models")
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep over cached outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    crops = tuple(int(c.strip()) for c in args.crops.split(",") if c.strip())
    configs = tuple(c.strip() for c in args.configs.split(",") if c.strip()) or None
    cache_dir = Path(args.cache_dir)
    if args.split == "test" and args.noise_snr_db is None:
        cache_name = f"fleurs_{args.whisper_model}.jsonl"
    else:
        noise_tag = f"_snr{int(round(args.noise_snr_db))}db" if args.noise_snr_db is not None else ""
        cache_name = f"fleurs_{args.whisper_model}_{args.split}{noise_tag}.jsonl"
    cache_path = cache_dir / cache_name
    model_cache = (
        Path(args.model_cache_dir)
        if args.model_cache_dir
        else Path(os.getenv("MODEL_CACHE_DIR", str(Path.home() / ".cache" / "voice-attribute-assessment")))
    )

    if args.recompute_quality:
        records_map = recompute_quality_in_cache(
            cache_path=cache_path,
            configs=configs,
            workers=args.workers,
        )
    elif args.eval_only:
        records_map = load_cache(cache_path)
    else:
        records_map = populate_cache(
            cache_path=cache_path,
            whisper_model=args.whisper_model,
            clips_per_lang=args.clips_per_lang,
            crops=crops,
            threads=args.threads,
            model_cache_dir=model_cache,
            configs=configs,
            split=args.split,
            noise_snr_db=args.noise_snr_db,
        )

    records = [
        rec
        for rec in records_map.values()
        if rec["config"] in FLEURS_LANGUAGE_MAP and (configs is None or rec["config"] in configs)
    ]
    render_report(
        records=records,
        whisper_model=args.whisper_model,
        primary_threshold=args.primary_threshold,
        fallback_threshold=args.fallback_threshold,
        agreement_threshold=args.agreement_threshold,
        apply_quality_gate=args.apply_quality_gate,
    )
    if args.sweep:
        run_sweep(records, crop_sec=max(crops))


if __name__ == "__main__":
    main()
