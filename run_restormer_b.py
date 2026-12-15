#!/usr/bin/env python3
"""Group member B: Restormer inference on the shared BSD68 protocol.

Reads the noisy inputs listed in ``bsd68-run/manifest.csv`` (unclipped float32
HxW ``.npy`` arrays; noise is NEVER regenerated here) and produces predictions
for two conditions using the same frozen grayscale blind-denoising checkpoint:

    restormer_single : reflect-pad to multiples of 8 -> forward -> crop -> clip
    restormer_flip   : single pass on the image and on its horizontal flip,
                       flip the second prediction back, average both -> clip

Outputs (under ``--out-dir``, default ``bsd68-run``)::

    restormer_single/sigma{15,25,50}/{image_id}.npy   float32 (H, W), clipped [0,1]
    restormer_flip/sigma{15,25,50}/{image_id}.npy     float32 (H, W), clipped [0,1]
    predictions_b.csv        image_id, sigma, method, pred_path, ...
    latency_per_image.csv    per image/sigma/method measured latency
    latency_summary.csv      per sigma/method mean & total latency + device info

With ``--out-suffix <tag>`` every output name gets ``_<tag>`` appended, so a rerun
on another device (e.g. Apple MPS) never overwrites existing results::

    restormer_single_<tag>/..., restormer_flip_<tag>/...
    predictions_b_<tag>.csv, latency_per_image_<tag>.csv, latency_summary_<tag>.csv

The default (empty suffix) produces exactly the original file names.

Timing protocol (report/sections_a.tex):
    * float32, batch size 1, same device for both conditions;
    * warm-up runs before any timed run;
    * synchronize the accelerator before and after the timed region;
    * the timed region contains inference compute only:
        - single: pad + forward + unpad
        - flip  : both forwards + horizontal flip / flip back + averaging
      Disk I/O, manifest hashing, model loading, moving results to the host and
      the final clip to [0, 1] are outside the timer.

Usage (from anywhere; paths default to this repository)::

    python run_restormer_b.py --limit 3 --device cpu
    python run_restormer_b.py --device mps --out-suffix mps
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.restormer_arch import build_restormer_gray_blind  # noqa: E402

FACTOR = 8
METHOD_SINGLE = "restormer_single"
METHOD_FLIP = "restormer_flip"
METHODS = (METHOD_SINGLE, METHOD_FLIP)
PRECISION = "float32"
BATCH_SIZE = 1
DEFAULT_MANIFEST = ROOT / "bsd68-run" / "manifest.csv"
DEFAULT_WEIGHTS = ROOT / "pretrained_models" / "gaussian_gray_denoising_blind.pth"
DEFAULT_OUT_DIR = ROOT / "bsd68-run"

PRED_FIELDS = [
    "image_id", "sigma", "method", "pred_path", "input_path", "height", "width",
    "pred_sha256", "pred_min", "pred_max", "weights_sha256",
]
LATENCY_IMAGE_FIELDS = [
    "image_id", "sigma", "method", "height", "width", "device", "latency_s", "latency_ms",
]
LATENCY_SUMMARY_FIELDS = [
    "sigma", "method", "images", "total_latency_s", "mean_latency_s",
    "total_latency_ms", "mean_latency_ms", "device", "device_name", "platform",
    "torch_version", "precision", "batch_size", "warmup_runs", "num_threads",
    "weights_sha256",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restormer single / horizontal-flip inference on the bsd68-run inputs.",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="manifest.csv produced by prepare_baselines.py (default: bsd68-run/manifest.csv)")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="Restormer checkpoint (default: pretrained_models/gaussian_gray_denoising_blind.pth)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="output root for predictions and CSV files (default: bsd68-run)")
    parser.add_argument("--out-suffix", default="",
                        help="optional suffix appended to output directory and CSV names, e.g. 'mps' writes "
                             "predictions_b_mps.csv, latency_per_image_mps.csv, latency_summary_mps.csv and "
                             "restormer_single_mps/ + restormer_flip_mps/ (default: empty, original names)")
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"),
                        help="inference device; auto prefers cuda, then mps, then cpu")
    parser.add_argument("--limit", type=int, default=None,
                        help="only process the first N manifest rows (smoke tests)")
    parser.add_argument("--warmup", type=int, default=2,
                        help="number of untimed warm-up runs per condition before timing (default: 2)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    args.out_suffix = args.out_suffix.strip()
    if args.out_suffix and not (args.out_suffix.replace("_", "").replace("-", "").isalnum()
                                and args.out_suffix[0].isalnum()):
        parser.error("--out-suffix may only contain letters, digits, '_' or '-' and must start with a letter or digit")
    return args


def select_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("error: --device cuda requested but CUDA is not available on this machine")
        return torch.device("cuda")
    if name == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise SystemExit("error: --device mps requested but the MPS backend is not available on this machine")
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Block until all queued work on the accelerator for this device is done."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple MPS"
    return platform.processor() or platform.machine() or "CPU"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(weights: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    if not weights.is_file():
        raise SystemExit(
            f"error: checkpoint not found: {weights}\n"
            "Place gaussian_gray_denoising_blind.pth (official Restormer grayscale blind denoising weights)\n"
            f"at {DEFAULT_WEIGHTS} or pass --weights <path>."
        )
    weights_sha = sha256_file(weights)
    try:
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:  # official checkpoints may carry non-tensor metadata
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    state = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint
    if not isinstance(state, dict):
        raise SystemExit(f"error: unsupported checkpoint layout in {weights}")
    # Official scripts call load_state_dict(checkpoint['params']); strip any DataParallel prefix defensively.
    if state and all(isinstance(k, str) and k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}

    model = build_restormer_gray_blind()
    model = model.float()  # float32 precision, as required by the protocol
    try:
        # strict=False returns missing/unexpected keys but still raises on shape mismatches.
        missing, unexpected = model.load_state_dict(state, strict=False)
    except RuntimeError as exc:
        raise SystemExit(
            f"error: checkpoint {weights} does not match the grayscale blind Restormer "
            f"(inp_channels=1, out_channels=1): {exc}"
        ) from None
    if missing or unexpected:
        raise SystemExit(
            f"error: checkpoint {weights} does not match the grayscale blind Restormer exactly "
            f"({len(missing)} missing, {len(unexpected)} unexpected keys; first missing={missing[:3]}, "
            f"first unexpected={unexpected[:3]})"
        )
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, weights_sha


def read_manifest(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"error: manifest not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_id", "sigma", "height", "width", "input_path"}
    if not rows or not required.issubset(rows[0].keys()):
        raise SystemExit(f"error: {path} is missing required columns {sorted(required)}")
    return rows


def load_input(row: dict, manifest_dir: Path) -> np.ndarray:
    """Load the shared noisy input exactly as stored (float32 HxW, unclipped, unquantized)."""
    path = manifest_dir / row["input_path"]
    if not path.is_file():
        raise SystemExit(f"error: input array not found: {path}")
    raw = path.read_bytes()
    expected_sha = row.get("input_sha256")
    if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
        raise SystemExit(f"error: input_sha256 mismatch for {path}; inputs were modified?")
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    height, width = int(row["height"]), int(row["width"])
    if array.dtype != np.float32:
        raise SystemExit(f"error: {path} has dtype {array.dtype}, expected float32")
    if array.ndim != 2 or array.shape != (height, width):
        raise SystemExit(f"error: {path} has shape {array.shape}, expected {(height, width)}")
    return array


def forward_padded(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reflect-pad (1,1,H,W) so H and W are multiples of 8, run the model, crop back."""
    height, width = x.shape[-2:]
    pad_h = (FACTOR - height % FACTOR) % FACTOR
    pad_w = (FACTOR - width % FACTOR) % FACTOR
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    out = model(x)
    return out[..., :height, :width]


def infer_single(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Timed region for restormer_single: pad -> forward -> unpad."""
    return forward_padded(model, x)


def infer_flip(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Timed region for restormer_flip: two padded forwards, flip/flip-back, average."""
    flipped = torch.flip(x, dims=(-1,))
    pred = forward_padded(model, x)
    pred_flipped = forward_padded(model, flipped)
    pred_flipped = torch.flip(pred_flipped, dims=(-1,))
    return (pred + pred_flipped) * 0.5


def timed(operation, device: torch.device) -> tuple[torch.Tensor, float]:
    synchronize(device)
    start = time.perf_counter()
    result = operation()
    synchronize(device)
    elapsed = time.perf_counter() - start
    return result, elapsed


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest_dir = manifest_path.parent
    out_dir = args.out_dir.resolve()
    device = select_device(args.device)

    rows = read_manifest(manifest_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    model, weights_sha = load_model(args.weights.resolve(), device)
    device_label = str(device)
    device_desc = device_name(device)
    thread_count = torch.get_num_threads()

    suffix_tag = f"_{args.out_suffix}" if args.out_suffix else ""
    method_dirs = {method: f"{method}{suffix_tag}" for method in METHODS}

    out_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for sigma in sorted({int(r["sigma"]) for r in rows}):
            (out_dir / method_dirs[method] / f"sigma{sigma}").mkdir(parents=True, exist_ok=True)

    pred_path_csv = out_dir / f"predictions_b{suffix_tag}.csv"
    latency_image_csv = out_dir / f"latency_per_image{suffix_tag}.csv"
    latency_summary_csv = out_dir / f"latency_summary{suffix_tag}.csv"

    print(f"manifest : {manifest_path} ({len(rows)} rows selected)")
    print(f"weights  : {args.weights.resolve()} (sha256 {weights_sha[:16]}...)")
    print(f"device   : {device_label} ({device_desc}), torch {torch.__version__}, threads={thread_count}")
    print(f"output   : {out_dir}")
    if suffix_tag:
        print(f"suffix   : {suffix_tag} -> prediction dirs {method_dirs[METHOD_SINGLE]}/, {method_dirs[METHOD_FLIP]}/; "
              f"CSV names {pred_path_csv.name}, {latency_image_csv.name}, {latency_summary_csv.name}")

    latency_records: list[dict] = []
    warmup_done = False
    operations = {METHOD_SINGLE: infer_single, METHOD_FLIP: infer_flip}

    with pred_path_csv.open("w", encoding="utf-8", newline="") as pred_handle, \
            latency_image_csv.open("w", encoding="utf-8", newline="") as latency_handle, \
            torch.no_grad():
        pred_writer = csv.DictWriter(pred_handle, fieldnames=PRED_FIELDS)
        latency_writer = csv.DictWriter(latency_handle, fieldnames=LATENCY_IMAGE_FIELDS)
        pred_writer.writeheader()
        latency_writer.writeheader()

        for index, row in enumerate(rows, start=1):
            image_id = row["image_id"]
            sigma = int(row["sigma"])
            height, width = int(row["height"]), int(row["width"])

            # ---- outside the timer: load the shared noisy input, move it to the device ----
            noisy = load_input(row, manifest_dir)
            tensor = torch.from_numpy(np.ascontiguousarray(noisy)).to(device=device, dtype=torch.float32)
            tensor = tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W), batch size 1

            if not warmup_done:
                for _ in range(args.warmup):
                    for method in METHODS:
                        warmup_out = operations[method](model, tensor)
                        synchronize(device)
                        del warmup_out
                warmup_done = True

            timings = {}
            for method in METHODS:
                # ---- timed region: inference compute only ----
                output, elapsed = timed(lambda op=operations[method]: op(model, tensor), device)
                # ---- outside the timer: move to host, clip to [0, 1], save ----
                prediction = output[0, 0].detach().to("cpu", dtype=torch.float32).numpy()
                prediction = np.clip(prediction, np.float32(0.0), np.float32(1.0)).astype(np.float32, copy=False)
                if prediction.shape != (height, width) or prediction.dtype != np.float32:
                    raise RuntimeError(f"unexpected prediction shape/dtype: {prediction.shape} {prediction.dtype}")
                if not np.isfinite(prediction).all() or prediction.min() < 0.0 or prediction.max() > 1.0:
                    raise RuntimeError(f"prediction out of range for {image_id} sigma={sigma} {method}")

                pred_file = out_dir / method_dirs[method] / f"sigma{sigma}" / f"{image_id}.npy"
                np.save(pred_file, prediction, allow_pickle=False)
                rel_path = pred_file.relative_to(out_dir).as_posix()

                pred_writer.writerow({
                    "image_id": image_id,
                    "sigma": sigma,
                    "method": method,
                    "pred_path": rel_path,
                    "input_path": row["input_path"],
                    "height": height,
                    "width": width,
                    "pred_sha256": sha256_file(pred_file),
                    "pred_min": f"{float(prediction.min()):.6f}",
                    "pred_max": f"{float(prediction.max()):.6f}",
                    "weights_sha256": weights_sha,
                })
                pred_handle.flush()

                latency_ms = elapsed * 1000.0
                timings[method] = latency_ms
                latency_writer.writerow({
                    "image_id": image_id,
                    "sigma": sigma,
                    "method": method,
                    "height": height,
                    "width": width,
                    "device": device_label,
                    "latency_s": f"{elapsed:.6f}",
                    "latency_ms": f"{latency_ms:.3f}",
                })
                latency_handle.flush()
                latency_records.append({"sigma": sigma, "method": method, "latency_s": elapsed})

            print(f"[{index:3d}/{len(rows)}] {image_id} sigma={sigma:2d} "
                  f"single={timings[METHOD_SINGLE]:8.2f} ms  flip={timings[METHOD_FLIP]:8.2f} ms", flush=True)

    # ---- latency summary grouped by (sigma, method) ----
    summary_rows = []
    for sigma in sorted({record["sigma"] for record in latency_records}):
        for method in METHODS:
            values = [r["latency_s"] for r in latency_records if r["sigma"] == sigma and r["method"] == method]
            total = float(sum(values))
            mean = total / len(values)
            summary_rows.append({
                "sigma": sigma,
                "method": method,
                "images": len(values),
                "total_latency_s": f"{total:.6f}",
                "mean_latency_s": f"{mean:.6f}",
                "total_latency_ms": f"{total * 1000.0:.3f}",
                "mean_latency_ms": f"{mean * 1000.0:.3f}",
                "device": device_label,
                "device_name": device_desc,
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "precision": PRECISION,
                "batch_size": BATCH_SIZE,
                "warmup_runs": args.warmup,
                "num_threads": thread_count,
                "weights_sha256": weights_sha,
            })
    with latency_summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LATENCY_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"wrote {pred_path_csv}")
    print(f"wrote {latency_image_csv}")
    print(f"wrote {latency_summary_csv}")
    print(f"done: {len(rows)} inputs x {len(METHODS)} methods = {len(rows) * len(METHODS)} predictions")


if __name__ == "__main__":
    main()
