import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import scipy
import skimage
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

SIGMAS = (15, 25, 50)
SEED = 20261215
BLUR = 1.0
SOURCE = "https://github.com/cszn/DnCNN/tree/e93b27812d3ff523a3a79d19e5e50d233d7a8d0a/testsets/BSD68"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def preview(root, seed_cases):
    panel, gutter, row_height = 152, 12, 166
    board = Image.new("RGB", (4 * panel + 5 * gutter, 34 + 3 * row_height), "white")
    draw = ImageDraw.Draw(board)
    for col, title in enumerate(("Clean reference", "Noisy (display clipped)", "Gaussian filter", "Shared crop")):
        draw.text((gutter + col * (panel + gutter), 9), title, fill="black")
    cases = []
    for row, (sigma, ref_path, input_path, blur_path) in enumerate(seed_cases):
        with Image.open(root / ref_path) as image:
            ref = image.copy()
        y = np.load(root / input_path, allow_pickle=False)
        g = np.load(root / blur_path, allow_pickle=False)
        images = [ref] + [Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype("uint8")) for a in (y, g)]
        x0, y0 = (ref.width - 72) // 2, (ref.height - 72) // 2
        box = (x0, y0, x0 + 72, y0 + 72)
        top = 31 + row * row_height
        cases.append(dict(sigma=sigma, reference=ref_path, crop_xyxy=list(box)))
        for col, image in enumerate(images):
            thumb = image.copy()
            thumb.thumbnail((panel, 115), Image.Resampling.LANCZOS)
            left = gutter + col * (panel + gutter)
            board.paste(thumb, (left, top))
            crop = image.crop(box).resize((46, 46), Image.Resampling.NEAREST)
            board.paste(crop, (gutter + 3 * (panel + gutter) + col * 49, top + 29))
        draw.text((gutter + 3 * (panel + gutter), top), f"{ref_path.rsplit('/', 1)[-1]} | sigma={sigma}", fill="black")
        draw.text((gutter + 3 * (panel + gutter), top + 80), "clean / noisy / filtered", fill="black")
    board = board.crop((0, 0, board.width, 31 + 2 * row_height + 125))
    board.save(root / "baseline_examples.png")
    (root / "baseline_examples.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="生成统一的 BSD68 浮点输入和两组基线")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.source.glob("*.png"))
    if len(files) != 68:
        parser.error(f"预期恰好 68 张 PNG，实际 {len(files)} 张：{args.source}")
    if args.out.exists():
        parser.error(f"输出路径已存在，请指定新目录：{args.out}")
    root = args.out
    (root / "clean").mkdir(parents=True)
    manifest, scores, examples = [], [], []
    for index, path in enumerate(files, start=1):
        with Image.open(path) as image:
            if image.mode != "L":
                raise ValueError(f"预期 8 位单通道图像：{path} ({image.mode})")
            clean = np.asarray(image, dtype=np.float32) / np.float32(255)
        ref = f"clean/{path.name}"
        if path.resolve() != (root / ref).resolve():
            shutil.copyfile(path, root / ref)
        for sigma in SIGMAS:
            inp = f"noisy/sigma{sigma}/{path.stem}.npy"
            filt = f"gaussian/sigma{sigma}/{path.stem}.npy"
            for relative in (inp, filt):
                (root / relative).parent.mkdir(parents=True, exist_ok=True)
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, index, sigma])))
            noise = rng.normal(0.0, sigma / 255.0, clean.shape).astype(np.float32)
            y = clean + noise
            filtered = np.clip(gaussian_filter(y, sigma=BLUR, mode="reflect", truncate=4.0), 0, 1)
            np.save(root / inp, y, allow_pickle=False)
            np.save(root / filt, filtered, allow_pickle=False)
            manifest.append(dict(image_id=path.stem, image_index=index, sigma=sigma, height=clean.shape[0],
                                 width=clean.shape[1], root_seed=SEED, clean_path=ref, input_path=inp,
                                 gaussian_path=filt, clean_sha256=digest(root / ref),
                                 input_sha256=digest(root / inp), gaussian_sha256=digest(root / filt)))
            for method, prediction in (("noisy_identity", np.clip(y, 0, 1)), ("gaussian_filter", filtered)):
                scores.append(dict(image_id=path.stem, sigma=sigma, method=method,
                                   psnr_db=f"{peak_signal_noise_ratio(clean, prediction, data_range=1.0):.9f}",
                                   ssim=f"{structural_similarity(clean, prediction, data_range=1.0, win_size=7, gaussian_weights=False, use_sample_covariance=True, channel_axis=None):.9f}"))
            if index == {15: 8, 25: 31, 50: 54}[sigma]:
                examples.append((sigma, ref, inp, filt))
    summary = []
    for sigma in SIGMAS:
        for method in ("noisy_identity", "gaussian_filter"):
            subset = [r for r in scores if r["sigma"] == sigma and r["method"] == method]
            summary.append(dict(sigma=sigma, method=method, images=len(subset),
                                mean_psnr_db=f"{np.mean([float(r['psnr_db']) for r in subset]):.6f}",
                                mean_ssim=f"{np.mean([float(r['ssim']) for r in subset]):.6f}"))
    csv_write(root / "manifest.csv", manifest)
    csv_write(root / "baseline_per_image.csv", scores)
    csv_write(root / "baseline_summary.csv", summary)
    (root / "protocol.json").write_text(json.dumps(dict(
        protocol="bsd68-a-v1", source=SOURCE, sigmas_8bit=SIGMAS, root_seed=SEED,
        rng="NumPy PCG64(SeedSequence([root_seed, one_based_sorted_image_index, sigma]))",
        input_format="float32 HxW, clean/255 + Gaussian noise, unclipped",
        scoring="clip predictions to [0,1]; no rounding or border crop; macro-average over images per sigma",
        filter=dict(spatial_sigma_px=BLUR, mode="reflect", truncate=4.0),
        ssim=dict(win_size=7, gaussian_weights=False, use_sample_covariance=True, data_range=1.0),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, scikit_image=skimage.__version__)),
        indent=2) + "\n", encoding="utf-8")
    preview(root, examples)
    print(f"{len(files)} 张参考图，{len(manifest)} 个输入，{len(scores)} 条基线记录：{root}")


if __name__ == "__main__":
    main()
