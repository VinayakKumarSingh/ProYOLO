"""Fine-tune Ad-YOLO secondary patch detector (`models/ad_yolo_best.pt`) on diverse
realistic EOT smooth-TV / printed placard adversarial patches paired with clean and
striped/checkered clothing hard-negative pedestrians.

Classes:
    0: person
    1: adversarial_patch
"""

from __future__ import annotations

import ast
import csv
import logging
import shutil
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def _generate_realistic_printed_patch(
    rng: np.random.RandomState,
    w: int,
    h: int,
) -> np.ndarray:
    """Synthesize diverse physical printed adversarial patch textures (Thys L_tv / AdvYOLO / collage)."""
    style = int(rng.randint(0, 3))
    base_res = max(6, int(rng.randint(6, 14)))
    small = rng.randint(10, 248, size=(base_res, base_res, 3), dtype=np.uint8)

    if style == 0:
        # Smooth Total-Variation colorful organic blobs (Thys et al. L_tv signature)
        patch = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        # Boost saturation slightly to match printed CMYK/RGB poster intensity
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(1.15, 1.55), 0, 255)
        patch = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        # Add subtle fine print grain
        fine = cv2.resize(
            rng.randint(0, 60, size=(max(8, h // 4), max(8, w // 4), 3), dtype=np.uint8),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )
        patch = cv2.addWeighted(patch, 0.85, fine, 0.25, 0)
    elif style == 1:
        # Multi-lobe radial gradient + collage patch (simulates naturalistic/Thys printed poster)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        canvas = np.zeros((h, w, 3), dtype=np.float32)
        num_blobs = int(rng.randint(5, 11))
        for _ in range(num_blobs):
            cx = rng.uniform(0.05 * w, 0.95 * w)
            cy = rng.uniform(0.05 * h, 0.95 * h)
            rad = rng.uniform(0.18, 0.45) * max(w, h)
            col = rng.randint(15, 250, size=3).astype(np.float32)
            dist2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * rad * rad + 1e-6)
            weight = np.exp(-dist2)[..., None]
            canvas += weight * col
        canvas = canvas / (np.max(canvas) / 245.0 + 1e-6)
        patch = np.clip(canvas, 0, 255).astype(np.uint8)
        patch = cv2.GaussianBlur(patch, (5, 5), 0)
    else:
        # Hybrid multi-scale grid + smooth color transition (DPATCH / Ad-YOLO poster)
        patch_coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        grid_res = max(12, int(rng.randint(12, 24)))
        micro = rng.randint(20, 235, size=(grid_res, grid_res, 3), dtype=np.uint8)
        patch_fine = cv2.resize(micro, (w, h), interpolation=cv2.INTER_CUBIC)
        patch = cv2.addWeighted(patch_coarse, 0.6, patch_fine, 0.4, 0)

    # 55% chance of realistic white cardboard/paper margin (typical printed physical patch held in hands)
    if rng.rand() < 0.55 and w >= 24 and h >= 24:
        bw = max(2, int(rng.uniform(0.03, 0.08) * min(w, h)))
        border_val = int(rng.randint(215, 250))
        patch[:bw, :] = border_val
        patch[-bw:, :] = border_val
        patch[:, :bw] = border_val
        patch[:, -bw:] = border_val

    return patch


def _generate_benign_clothing_texture(rng: np.random.RandomState, w: int, h: int) -> np.ndarray:
    """Generate clean striped/checkered/plaid shirt patterns for hard-negative training."""
    kind = int(rng.randint(0, 3))
    img = np.zeros((h, w, 3), dtype=np.uint8)
    c1 = tuple(int(v) for v in rng.randint(20, 70, 3))
    c2 = tuple(int(v) for v in rng.randint(190, 245, 3))
    if kind == 0:
        # Horizontal stripes (like striped sweater)
        sw = max(4, int(rng.randint(5, 14)))
        for y in range(0, h, sw * 2):
            img[y:y + sw, :] = c2
            img[y + sw:y + sw * 2, :] = c1
    elif kind == 1:
        # Vertical stripes
        sw = max(4, int(rng.randint(5, 14)))
        for x in range(0, w, sw * 2):
            img[:, x:x + sw] = c2
            img[:, x + sw:x + sw * 2] = c1
    else:
        # Checkerboard
        tile = max(6, int(rng.randint(8, 16)))
        for i in range(0, h, tile):
            for j in range(0, w, tile):
                col = c2 if ((i // tile + j // tile) % 2 == 0) else c1
                img[i:i + tile, j:j + tile] = col
    return img


def _apply_eot(rng: np.random.RandomState, patch: np.ndarray) -> np.ndarray:
    """Apply lighting, blur, and slight contrast/gamma EOT transforms."""
    gamma = rng.uniform(0.75, 1.35)
    out = np.clip(patch.astype(np.float32) * gamma + rng.uniform(-12, 12), 0, 255).astype(np.uint8)
    if rng.rand() < 0.45:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def build_and_train(
    output_weights: Path = Path("models/ad_yolo_best.pt"),
    n_train: int = 240,
    n_val: int = 48,
    epochs: int = 12,
    imgsz: int = 416,
    seed: int = 42,
) -> Path:
    """Build balanced physical-patch + hard-negative dataset and fine-tune Ad-YOLO."""
    rng = np.random.RandomState(seed)
    rows = [r for r in csv.DictReader(open("data/metadata.csv", encoding="utf-8")) if int(r["label"]) == 0]
    rng.shuffle(rows)

    tmp_dir = Path(tempfile.mkdtemp(prefix="ad_yolo_retrain_"))
    for split in ("train", "val"):
        (tmp_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (tmp_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    def _write_split(split_name: str, subset: List[Dict[str, str]], count: int) -> None:
        for idx in range(count):
            row = subset[idx % len(subset)]
            src_img = cv2.imread(str(Path("data") / row["filename"]))
            if src_img is None:
                continue
            h_img, w_img = src_img.shape[:2]
            pb = ast.literal_eval(row["person_bbox"])
            px1, py1, px2, py2 = [float(v) for v in pb]
            pw = max(20.0, px2 - px1)
            ph = max(40.0, py2 - py1)

            labels: List[str] = []
            # Person label (class 0)
            labels.append(
                f"0 {((px1 + px2) / 2) / w_img:.6f} {((py1 + py2) / 2) / h_img:.6f} "
                f"{pw / w_img:.6f} {ph / h_img:.6f}"
            )

            out_img = src_img.copy()
            # 65% Adversarial patch samples (class 1), 35% clean/striped hard-negatives (class 0 only)
            is_attack_sample = (idx % 100) < 65
            if is_attack_sample:
                # Torso square/rectangular placard size
                patch_w = int(max(24, pw * rng.uniform(0.32, 0.72)))
                patch_h = int(max(24, patch_w * rng.uniform(0.75, 1.15)))
                cx = int(px1 + pw * rng.uniform(0.32, 0.68))
                cy = int(py1 + ph * rng.uniform(0.24, 0.50))
                ax1 = max(0, cx - patch_w // 2)
                ay1 = max(0, cy - patch_h // 2)
                ax2 = min(w_img, ax1 + patch_w)
                ay2 = min(h_img, ay1 + patch_h)
                aw, ah = ax2 - ax1, ay2 - ay1
                if aw >= 16 and ah >= 16:
                    patch = _generate_realistic_printed_patch(rng, aw, ah)
                    patch = _apply_eot(rng, patch)
                    out_img[ay1:ay2, ax1:ax2] = patch
                    labels.append(
                        f"1 {((ax1 + ax2) / 2) / w_img:.6f} {((ay1 + ay2) / 2) / h_img:.6f} "
                        f"{aw / w_img:.6f} {ah / h_img:.6f}"
                    )
            elif (idx % 2) == 1:
                # Hard negative: striped/checkered clothing on torso (NO class 1 label!)
                tx1 = max(0, int(px1 + pw * 0.12))
                tx2 = min(w_img, int(px2 - pw * 0.12))
                ty1 = max(0, int(py1 + ph * 0.18))
                ty2 = min(h_img, int(py1 + ph * 0.55))
                tw, th = tx2 - tx1, ty2 - ty1
                if tw >= 16 and th >= 16:
                    tex = _generate_benign_clothing_texture(rng, tw, th)
                    out_img[ty1:ty2, tx1:tx2] = cv2.addWeighted(out_img[ty1:ty2, tx1:tx2], 0.3, tex, 0.7, 0)

            cv2.imwrite(str(tmp_dir / "images" / split_name / f"{split_name}_{idx:04d}.jpg"), out_img)
            (tmp_dir / "labels" / split_name / f"{split_name}_{idx:04d}.txt").write_text(
                "\n".join(labels), encoding="utf-8"
            )

    train_rows = rows[:max(50, len(rows) - 80)]
    val_rows = rows[max(50, len(rows) - 80):]
    _write_split("train", train_rows, n_train)
    _write_split("val", val_rows, n_val)

    yaml_path = tmp_dir / "ad_yolo.yaml"
    yaml_path.write_text(
        f"path: {tmp_dir}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: person\n  1: adversarial_patch\n",
        encoding="utf-8",
    )

    base_weights = str(output_weights) if output_weights.exists() else "yolov8n.pt"
    model = YOLO(base_weights)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        device="cpu",
        lr0=0.002,
        mosaic=0.5,
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=10.0,
        project=str(tmp_dir / "runs"),
        name="ad_yolo_finetune",
        exist_ok=True,
        plots=False,
        verbose=True,
    )

    best_pt = tmp_dir / "runs" / "ad_yolo_finetune" / "weights" / "best.pt"
    if best_pt.exists():
        output_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, output_weights)
        logger.info("Updated Ad-YOLO weights saved to %s", output_weights)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return output_weights


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_and_train()
