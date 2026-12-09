"""Dual Visual and Temporal Feature Extraction Engine for ProYOLO.

Extracts temporal anomaly indicators (confidence drop, bounding box area/aspect ratio
stability, consecutive IoU consistency, flicker rate), visual perturbation signatures
(Laplacian gradient variance/entropy, HSV color dispersion), and spatial feature norm
clipping anomaly metrics (DPATCH grid monopolization ratio, JPEG recompression delta)
for tracked persons.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.detection.tracker import Track

logger = logging.getLogger(__name__)

# Complete schema of extracted feature names (15-dimensional vector)
FEATURE_NAMES: List[str] = [
    "conf_current",
    "conf_drop",
    "conf_std",
    "area_stability",
    "aspect_ratio_stability",
    "mean_consecutive_iou",
    "min_consecutive_iou",
    "flicker_rate",
    "laplacian_var_norm",
    "laplacian_entropy",
    "color_hue_entropy",
    "color_sat_entropy",
    "color_val_entropy",
    "max_grid_norm_ratio",
    "jpeg_recompression_delta",
]


class FeaturePacket(NamedTuple):
    """Encapsulates the extracted 1D feature vector, metadata, and dictionary breakdown."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    feature_vector: np.ndarray  # 1D float32 array of shape (15,)
    feature_dict: Dict[str, float]
    upper_body_roi: Optional[np.ndarray] = None
    candidate_patch_rois: Optional[List[List[float]]] = None
    delta_p_obj: float = 0.0


class SpatialFeatureNormClipper:
    """PyTorch forward hook to counter DPATCH RoI hijacking and localize physical adversarial patches.

    Attaches to the final backbone stages of a YOLO model (before the neck/SPPF).
    - Computes channel-wise L2 norm at each spatial grid cell: E_{i,j} = ||F_{:, i, j}||_2.
    - Calculates spatial mean (\\mu_E) and standard deviation (\\sigma_E) across H x W grid.
    - Clamps outlier activation spikes where E_{i,j} > \\tau (\\tau = \\mu_E + alpha * \\sigma_E, default alpha=2.0)
      by scaling the feature vector: F'_{:, i, j} = F_{:, i, j} * min(1.0, \\tau / (E_{i,j} + 1e-6)).
    - Stores the pre-clipped spatial anomaly heatmap (where E_{i,j} > \\tau) merged with a JPEG
      recompression difference map ||X - JPEG(X, quality=75)||_2^2 to output candidate `patch_rois`
      (list of [x1, y1, x2, y2] bounding boxes in image coordinates).
    """

    def __init__(
        self,
        alpha: float = 2.0,
        quality: int = 75,
        target_layer: Optional[Union[nn.Module, int, str]] = None,
        image_size: Tuple[int, int] = (640, 640),
        border_margin: float = 0.06,
    ) -> None:
        self.alpha = float(alpha)
        self.quality = int(quality)
        self.target_layer = target_layer
        self.image_size = image_size
        self.border_margin = float(border_margin)
        self.hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self.current_image: Optional[np.ndarray] = None

        # State outputs
        self.patch_rois: List[List[float]] = []
        self.spatial_anomaly_heatmap: Optional[np.ndarray] = None
        self.jpeg_diff_map: Optional[np.ndarray] = None
        self.merged_heatmap: Optional[np.ndarray] = None
        self.max_grid_norm_ratio: float = 0.0
        self.jpeg_recompression_delta: float = 1.0
        self.last_tau: float = 0.0
        self.last_mu_E: float = 0.0
        self.last_sigma_E: float = 0.0

    def set_image(self, image: Optional[Union[np.ndarray, torch.Tensor]]) -> None:
        """Cache the current image frame for JPEG recompression difference calculation."""
        if image is None:
            self.current_image = None
            return

        if isinstance(image, torch.Tensor):
            t = image.detach().cpu()
            if t.ndim == 4:
                t = t[0]
            if t.ndim == 3 and t.shape[0] in (1, 3):
                t = t.permute(1, 2, 0)
            arr = t.numpy()
            if arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
            self.current_image = arr
        elif isinstance(image, np.ndarray):
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    self.current_image = (image * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    self.current_image = image.clip(0, 255).astype(np.uint8)
            else:
                self.current_image = image
        else:
            self.current_image = None

        # Automatically localize spatial and compression anomalies in image coordinates (ONNX-compatible)
        if self.current_image is not None:
            self.localize_image_anomalies(self.current_image)

    def localize_image_anomalies(self, image: Optional[np.ndarray]) -> List[List[float]]:
        """Compute spatial gradient & JPEG compression anomaly map directly on image (ONNX-compatible)."""
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        target_w, target_h = 320, 320
        scale_x = w / float(target_w)
        scale_y = h / float(target_h)
        small_img = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)

        m_h = max(1, int(self.border_margin * target_h))
        m_w = max(1, int(self.border_margin * target_w))
        interior = grad_mag[m_h:target_h - m_h, m_w:target_w - m_w]
        if interior.size == 0:
            return []

        mu = float(np.mean(interior))
        sigma = float(np.std(interior))
        tau = mu + self.alpha * sigma

        max_g = float(np.max(interior))
        self.max_grid_norm_ratio = float(max_g / (mu + 1e-6))
        self.last_mu_E = mu
        self.last_sigma_E = sigma
        self.last_tau = tau

        anomaly = np.clip(grad_mag - tau, 0.0, None)
        a_max = float(np.max(anomaly))
        if a_max > 1e-4:
            s_map = (anomaly / a_max).astype(np.float32)
        else:
            s_map = np.zeros_like(anomaly, dtype=np.float32)

        jpeg_diff = self.compute_jpeg_diff_map(small_img, quality=self.quality)
        self.jpeg_diff_map = jpeg_diff
        self.spatial_anomaly_heatmap = s_map

        merged = s_map * (0.5 + 0.5 * jpeg_diff)
        merged[0:m_h, :] = 0.0
        merged[target_h - m_h:target_h, :] = 0.0
        merged[:, 0:m_w] = 0.0
        merged[:, target_w - m_w:target_w] = 0.0

        m_max = float(np.max(merged))
        if m_max > 1e-4:
            self.merged_heatmap = (merged / m_max).astype(np.float32)
            small_rois = self._extract_candidate_rois(self.merged_heatmap)
            scaled_rois: List[List[float]] = []
            for r in small_rois:
                scaled_rois.append([
                    round(r[0] * scale_x, 1),
                    round(r[1] * scale_y, 1),
                    round(r[2] * scale_x, 1),
                    round(r[3] * scale_y, 1),
                ])
            self.patch_rois = scaled_rois
        else:
            self.merged_heatmap = np.zeros_like(merged, dtype=np.float32)
            self.patch_rois = []

        if image is not None and self.patch_rois:
            self.jpeg_recompression_delta = self.compute_jpeg_recompression_delta(
                image, candidate_roi=self.patch_rois[0], quality=self.quality
            )
        else:
            self.jpeg_recompression_delta = 1.0

        return self.patch_rois

    @staticmethod
    def compute_jpeg_diff_map(image: np.ndarray, quality: int = 75) -> np.ndarray:
        """Compute normalized squared L2 difference map ||X - JPEG(X, quality)||_2^2."""
        if image is None or image.size == 0:
            return np.zeros((640, 640), dtype=np.float32)

        if image.dtype != np.uint8:
            if np.max(image) <= 1.0:
                img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            else:
                img_u8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_u8 = image

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        success, enc = cv2.imencode(".jpg", img_u8, encode_param)
        if not success:
            return np.zeros(img_u8.shape[:2], dtype=np.float32)

        jpeg_img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if jpeg_img is None:
            return np.zeros(img_u8.shape[:2], dtype=np.float32)

        diff = (img_u8.astype(np.float32) - jpeg_img.astype(np.float32)) ** 2
        diff_map = np.sum(diff, axis=-1)  # (H, W)
        max_d = float(np.max(diff_map))
        if max_d > 0:
            return (diff_map / max_d).astype(np.float32)
        return diff_map.astype(np.float32)

    @staticmethod
    def compute_jpeg_recompression_delta(
        image: np.ndarray,
        candidate_roi: Optional[Sequence[float]] = None,
        quality: int = 75,
    ) -> float:
        """Compute ratio of high-frequency energy lost under Q=75 JPEG compression inside candidate ROI vs background."""
        if image is None or image.size == 0:
            return 1.0

        if image.dtype != np.uint8:
            if np.max(image) <= 1.0:
                img_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            else:
                img_u8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_u8 = image

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        success, enc = cv2.imencode(".jpg", img_u8, encode_param)
        if not success:
            return 1.0

        jpeg_img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if jpeg_img is None:
            return 1.0

        diff = np.sum((img_u8.astype(np.float32) - jpeg_img.astype(np.float32)) ** 2, axis=-1)
        h, w = diff.shape[:2]

        if candidate_roi is None or len(candidate_roi) < 4:
            return 1.0

        x1 = max(0, min(w - 1, int(round(candidate_roi[0]))))
        y1 = max(0, min(h - 1, int(round(candidate_roi[1]))))
        x2 = max(x1 + 1, min(w, int(round(candidate_roi[2]))))
        y2 = max(y1 + 1, min(h, int(round(candidate_roi[3]))))

        roi_diff = diff[y1:y2, x1:x2]
        if roi_diff.size == 0:
            return 1.0

        roi_energy = float(np.mean(roi_diff))

        bg_mask = np.ones((h, w), dtype=bool)
        bg_mask[y1:y2, x1:x2] = False
        bg_diff = diff[bg_mask]

        if bg_diff.size == 0:
            return 1.0

        bg_energy = float(np.mean(bg_diff))
        delta = roi_energy / (bg_energy + 1e-6)
        return float(np.clip(delta, 0.0, 100000.0))

    def _extract_candidate_rois(
        self,
        merged_heatmap: np.ndarray,
        min_area: float = 16.0,
    ) -> List[List[float]]:
        """Extract candidate patch ROIs [x1, y1, x2, y2] from merged heatmap.

        Masks out the outer 6% border of the frame before thresholding contours, and rejects
        any candidate patch_roi whose center lies within 6% of the frame edge or touches
        x1 <= 5, y1 <= 5, x2 >= W - 5, or y2 >= H - 5.
        """
        if merged_heatmap is None or merged_heatmap.size == 0:
            return []

        h, w = merged_heatmap.shape[:2]
        heatmap = merged_heatmap.copy()

        # Mask out outer 6% border of the frame before thresholding contours
        top_m = int(0.06 * h)
        bot_m = int(0.94 * h)
        left_m = int(0.06 * w)
        right_m = int(0.94 * w)

        heatmap[0:top_m, :] = 0.0
        heatmap[bot_m:h, :] = 0.0
        heatmap[:, 0:left_m] = 0.0
        heatmap[:, right_m:w] = 0.0

        max_val = float(np.max(heatmap))
        if max_val <= 1e-4:
            return []

        norm_map = heatmap / max_val
        thresh = (norm_map >= 0.25).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        raw_rois: List[List[float]] = []

        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                x, y, cw, ch = cv2.boundingRect(cnt)
                raw_rois.append([float(x), float(y), float(x + cw), float(y + ch)])

        if not raw_rois:
            ys, xs = np.where(norm_map >= 0.25)
            if len(xs) > 0:
                raw_rois.append([
                    float(np.min(xs)),
                    float(np.min(ys)),
                    float(np.max(xs) + 1),
                    float(np.max(ys) + 1),
                ])

        filtered_rois: List[List[float]] = []
        for roi in raw_rois:
            x1, y1, x2, y2 = roi
            if x2 <= x1 or y2 <= y1:
                continue

            # Reject if touches x1 <= 5, y1 <= 5, x2 >= W - 5, or y2 >= H - 5
            if x1 <= 5.0 or y1 <= 5.0 or x2 >= (w - 5.0) or y2 >= (h - 5.0):
                continue

            # Reject if center lies within 6% of the frame edge
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if cx < 0.06 * w or cx > 0.94 * w or cy < 0.06 * h or cy > 0.94 * h:
                continue

            filtered_rois.append([x1, y1, x2, y2])

        filtered_rois.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
        return filtered_rois

    def clip_features(
        self,
        F: torch.Tensor,
        image: Optional[Union[np.ndarray, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Apply border-safe spatial feature norm clipping to feature map F of shape (B, C, H, W)."""
        if image is not None:
            self.set_image(image)

        is_3d = False
        if F.ndim == 3:
            is_3d = True
            F = F.unsqueeze(0)

        # 1. Channel-wise L2 norm at each spatial grid cell: E_{i,j} = ||F_{:, i, j}||_2
        E = torch.linalg.vector_norm(F, ord=2, dim=1)  # shape (B, H, W)
        B, H, W = E.shape

        # CRITICAL BORDER FIX: Zero out the outer 1-grid-cell border of E_{i,j} (or outer 6% margin)
        # BEFORE computing spatial mean (\mu_E) and std (\sigma_E) so Conv2d zero-padding spikes
        # at the camera edges are ignored.
        margin_h = max(1, int(self.border_margin * H)) if H >= 3 else 0
        margin_h = min(margin_h, (H - 1) // 2) if H >= 3 else 0
        margin_w = max(1, int(self.border_margin * W)) if W >= 3 else 0
        margin_w = min(margin_w, (W - 1) // 2) if W >= 3 else 0

        interior_mask = torch.zeros((H, W), dtype=torch.bool, device=F.device)
        if H > 2 * margin_h and W > 2 * margin_w:
            interior_mask[margin_h : H - margin_h, margin_w : W - margin_w] = True

        # Zero out outer border
        E_masked = E.clone()
        if not interior_mask.all():
            E_masked[:, ~interior_mask] = 0.0

        # 2. Spatial mean (\mu_E) and standard deviation (\sigma_E) across valid interior grid
        if interior_mask.any():
            E_interior = E_masked[:, interior_mask]  # shape (B, num_interior)
            mu_E = torch.mean(E_interior, dim=-1, keepdim=True).unsqueeze(-1)  # shape (B, 1, 1)
            sigma_E = torch.std(E_interior, dim=-1, keepdim=True).unsqueeze(-1)  # shape (B, 1, 1)
        else:
            mu_E = torch.mean(E_masked, dim=(-2, -1), keepdim=True)
            sigma_E = torch.std(E_masked, dim=(-2, -1), keepdim=True)

        # 3. Threshold \tau = \mu_E + alpha * \sigma_E
        tau = mu_E + self.alpha * sigma_E  # shape (B, 1, 1)

        # Cache metrics
        E_det = E_masked.detach()
        mu_det = mu_E.detach()
        sigma_det = sigma_E.detach()
        tau_det = tau.detach()

        self.last_mu_E = float(mu_det[0, 0, 0].item())
        self.last_sigma_E = float(sigma_det[0, 0, 0].item())
        self.last_tau = float(tau_det[0, 0, 0].item())

        # max_grid_norm_ratio: max(E_{i,j}) / (\mu_E + 1e-6) (captures DPATCH grid monopolization)
        self.max_grid_norm_ratio = float((torch.max(E_det) / (mu_det[0, 0, 0] + 1e-6)).item())

        # 4. Clamp outlier activation spikes where E_{i,j} > \tau by scaling feature vector:
        # F'_{:, i, j} = F_{:, i, j} * min(1.0, \tau / (E_{i,j} + 1e-6))
        # Note: border cells have E_masked = 0 <= tau, so scale is 1.0 (border spikes are ignored).
        scale = torch.clamp(tau / (E_masked + 1e-6), max=1.0)  # shape (B, H, W)
        F_clipped = F * scale.unsqueeze(1)  # shape (B, C, H, W)

        # 5. Store pre-clipped spatial anomaly heatmap (where E_{i,j} > \tau)
        anomaly = torch.clamp(E_det[0] - tau_det[0, 0, 0], min=0.0).cpu().numpy()
        a_max = float(np.max(anomaly))
        if a_max > 0:
            self.spatial_anomaly_heatmap = (anomaly / a_max).astype(np.float32)
        else:
            self.spatial_anomaly_heatmap = np.zeros_like(anomaly, dtype=np.float32)

        # 6. Merge with JPEG recompression difference map ||X - JPEG(X, quality=75)||_2^2
        img = self.current_image
        if img is not None:
            img_h, img_w = img.shape[:2]
            jpeg_diff = self.compute_jpeg_diff_map(img, quality=self.quality)
        else:
            img_h, img_w = self.image_size
            jpeg_diff = np.ones((img_h, img_w), dtype=np.float32)

        self.jpeg_diff_map = jpeg_diff

        # Upsample spatial anomaly heatmap to image coordinates
        a_up = cv2.resize(self.spatial_anomaly_heatmap, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
        merged = a_up * (0.5 + 0.5 * jpeg_diff)

        # Mask out the outer 6% border of the frame before thresholding contours
        top_m = int(0.06 * img_h)
        bot_m = int(0.94 * img_h)
        left_m = int(0.06 * img_w)
        right_m = int(0.94 * img_w)

        merged[0:top_m, :] = 0.0
        merged[bot_m:img_h, :] = 0.0
        merged[:, 0:left_m] = 0.0
        merged[:, right_m:img_w] = 0.0

        m_max = float(np.max(merged))
        if m_max > 0:
            self.merged_heatmap = (merged / m_max).astype(np.float32)
        else:
            self.merged_heatmap = np.zeros_like(merged, dtype=np.float32)

        # 7. Output candidate patch_rois (list of [x1, y1, x2, y2] bounding boxes in image coordinates)
        if m_max > 0:
            self.patch_rois = self._extract_candidate_rois(self.merged_heatmap)
        else:
            self.patch_rois = []

        # 8. Compute jpeg_recompression_delta
        if img is not None and self.patch_rois:
            self.jpeg_recompression_delta = self.compute_jpeg_recompression_delta(
                img, candidate_roi=self.patch_rois[0], quality=self.quality
            )
        else:
            self.jpeg_recompression_delta = 1.0

        if is_3d:
            return F_clipped.squeeze(0)
        return F_clipped

    def forward_hook(self, module: nn.Module, inp: Any, output: Any) -> Any:
        """PyTorch forward hook execution callback."""
        if isinstance(output, torch.Tensor):
            return self.clip_features(output, image=self.current_image)
        elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            clipped = self.clip_features(output[0], image=self.current_image)
            return type(output)((clipped, *output[1:]))
        return output

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Support PyTorch forward hook or direct feature tensor call."""
        if len(args) == 3 and isinstance(args[0], nn.Module):
            return self.forward_hook(args[0], args[1], args[2])
        elif len(args) >= 1 and isinstance(args[0], torch.Tensor):
            img = kwargs.get("image", args[1] if len(args) > 1 else None)
            return self.clip_features(args[0], image=img)
        raise TypeError(f"Invalid arguments for SpatialFeatureNormClipper: {args}")

    @staticmethod
    def _find_backbone_stage(model: Any) -> Optional[nn.Module]:
        """Locate final backbone stage before SPPF in YOLO or PyTorch model."""
        m = model
        if hasattr(m, "model"):
            m = m.model
        if hasattr(m, "model"):
            m = m.model

        children = list(m.named_children())
        for idx, (name, child) in enumerate(children):
            if "sppf" in type(child).__name__.lower() or "sppf" in name.lower():
                if idx > 0:
                    return children[idx - 1][1]

        if hasattr(m, "__getitem__") and len(m) >= 9:
            return m[8]

        if isinstance(model, nn.Module):
            return model
        return None

    def attach(self, model: Any, layer: Optional[Any] = None) -> SpatialFeatureNormClipper:
        """Attach forward hook to the final backbone stage (before neck/SPPF)."""
        target = layer
        if target is None:
            target = self._find_backbone_stage(model)
        elif isinstance(target, int):
            m = model
            if hasattr(m, "model"):
                m = m.model
            if hasattr(m, "model"):
                m = m.model
            target = m[target]

        if target is None or not isinstance(target, nn.Module):
            raise ValueError(f"Could not resolve target layer for attaching hook: {target}")

        self.detach()
        self.hook_handle = target.register_forward_hook(self)
        self.target_layer = target
        logger.info("SpatialFeatureNormClipper attached to %s", type(target).__name__)
        return self

    def detach(self) -> None:
        """Remove registered forward hook."""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def remove(self) -> None:
        """Alias for detach."""
        self.detach()

    def __enter__(self) -> SpatialFeatureNormClipper:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()


class DualFeatureExtractor:
    """Computes fused temporal and visual features for physical patch attack detection.

    Attributes:
        torso_vertical_ratio: Tuple (top_ratio, bottom_ratio) for upper body cropping.
        torso_horizontal_inset: Percentage inset from left and right edges.
        clipper: Optional attached SpatialFeatureNormClipper instance.
    """

    def __init__(
        self,
        torso_vertical_ratio: Tuple[float, float] = (0.15, 0.65),
        torso_horizontal_inset: float = 0.10,
        clipper: Optional[SpatialFeatureNormClipper] = None,
    ) -> None:
        self.torso_top_ratio = torso_vertical_ratio[0]
        self.torso_bottom_ratio = torso_vertical_ratio[1]
        self.torso_horizontal_inset = torso_horizontal_inset
        self.clipper = clipper

    def crop_upper_body(self, frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        """Crop the upper body / chest region of a detected person silhouette."""
        h_frame, w_frame = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))

        # Upper body region: 15% to 65% down from head, 10% inset from left/right
        ty1 = max(0, int(round(y1 + self.torso_top_ratio * bh)))
        ty2 = min(h_frame, int(round(y1 + self.torso_bottom_ratio * bh)))
        tx1 = max(0, int(round(x1 + self.torso_horizontal_inset * bw)))
        tx2 = min(w_frame, int(round(x2 - self.torso_horizontal_inset * bw)))

        if ty2 > ty1 and tx2 > tx1:
            return frame[ty1:ty2, tx1:tx2]

        # Fallback to bounded full box if torso crop is collapsed
        by1 = max(0, min(h_frame - 1, int(y1)))
        by2 = max(by1 + 1, min(h_frame, int(y2)))
        bx1 = max(0, min(w_frame - 1, int(x1)))
        bx2 = max(bx1 + 1, min(w_frame, int(x2)))
        return frame[by1:by2, bx1:bx2]

    # =========================================================================
    # Temporal Anomaly Feature Calculations
    # =========================================================================

    @staticmethod
    def compute_temporal_features(track: Track) -> Dict[str, float]:
        """Compute sliding-window temporal stability metrics from track history."""
        history = list(track.history)
        raw_hist = list(getattr(track, "raw_conf_history", []))
        use_raw = len(raw_hist) == len(history) and len(raw_hist) > 0
        conf_current = float(raw_hist[-1]) if use_raw else track.latest_confidence

        if len(history) < 2:
            return {
                "conf_current": float(np.clip(conf_current, 0.0, 1.0)),
                "conf_drop": 0.0,
                "conf_std": 0.0,
                "area_stability": 0.0,
                "aspect_ratio_stability": 0.0,
                "mean_consecutive_iou": 1.0,
                "min_consecutive_iou": 1.0,
                "flicker_rate": 0.0,
            }

        # 1. Confidence metrics (prefer Pass 1 raw confidence so Pass 2 recovery doesn't mask suppression)
        confs = raw_hist if use_raw else [r.confidence for r in history]
        prior_mean_conf = float(np.mean(confs[:-1]))
        conf_drop = float(max(0.0, prior_mean_conf - conf_current))
        conf_std = float(np.std(confs))

        # 2. Area stability: relative standard deviation (coefficient of variation)
        areas = np.array([r.area for r in history], dtype=np.float32)
        mean_area = float(np.mean(areas))
        area_stability = float(np.std(areas) / (mean_area + 1e-4)) if mean_area > 0 else 0.0
        area_stability = float(np.clip(area_stability, 0.0, 2.0))

        # 3. Aspect ratio stability
        ars = [r.aspect_ratio for r in history]
        aspect_ratio_stability = float(np.clip(np.std(ars), 0.0, 1.0))

        # 4. Consecutive IoU consistency
        ious = track.consecutive_ious
        mean_iou = float(np.clip(np.mean(ious), 0.0, 1.0)) if ious else 1.0
        min_iou = float(np.clip(np.min(ious), 0.0, 1.0)) if ious else 1.0

        # 5. Flicker rate (missed detection frame drops in sliding window)
        expected_span = max(1, history[-1].frame_idx - history[0].frame_idx + 1)
        actual_count = len(history)
        frame_drops = max(0, expected_span - actual_count)
        flicker_rate = float(np.clip(frame_drops / expected_span, 0.0, 1.0))

        return {
            "conf_current": float(np.clip(conf_current, 0.0, 1.0)),
            "conf_drop": float(np.clip(conf_drop, 0.0, 1.0)),
            "conf_std": float(np.clip(conf_std, 0.0, 1.0)),
            "area_stability": area_stability,
            "aspect_ratio_stability": aspect_ratio_stability,
            "mean_consecutive_iou": mean_iou,
            "min_consecutive_iou": min_iou,
            "flicker_rate": flicker_rate,
        }

    # =========================================================================
    # Visual Feature Calculations (Spatial Gradient & Color Dispersion)
    # =========================================================================

    @staticmethod
    def compute_visual_features(roi: np.ndarray) -> Dict[str, float]:
        """Compute Laplacian gradient entropy and HSV color dispersion on upper body ROI."""
        if roi is None or roi.size == 0 or roi.shape[0] < 4 or roi.shape[1] < 4:
            return {
                "laplacian_var_norm": 0.0,
                "laplacian_entropy": 0.0,
                "color_hue_entropy": 0.0,
                "color_sat_entropy": 0.0,
                "color_val_entropy": 0.0,
            }

        # Downscale large ROI to max 128x128 for sub-millisecond CPU execution
        h_roi, w_roi = roi.shape[:2]
        if h_roi > 128 or w_roi > 128:
            scale = 128.0 / max(h_roi, w_roi)
            roi = cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # 1. Laplacian gradient variance and entropy
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        lap_var = float(np.var(laplacian))

        # Log-normalization of variance into [0.0, 1.0] (typical var ranges 0..10000)
        lap_var_norm = float(np.clip(np.log10(1.0 + lap_var) / np.log10(10001.0), 0.0, 1.0))

        # Laplacian gradient magnitude entropy
        abs_lap = np.abs(laplacian)
        lap_hist, _ = np.histogram(abs_lap, bins=32, range=(0.0, 256.0))
        lap_p = lap_hist.astype(np.float32) / float(max(1.0, np.sum(lap_hist)))
        lap_entropy = float(
            -np.sum(lap_p * np.log2(lap_p + 1e-12)) / np.log2(32.0)
        )
        lap_entropy = float(np.clip(lap_entropy, 0.0, 1.0))

        # 2. Color dispersion in HSV color space
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Hue distribution (16 bins, range 0..180 in OpenCV)
        h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
        h_p = h_hist / float(max(1.0, np.sum(h_hist)))
        h_entropy = float(-np.sum(h_p * np.log2(h_p + 1e-12)) / np.log2(16.0))

        # Saturation distribution (8 bins, range 0..256)
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
        s_p = s_hist / float(max(1.0, np.sum(s_hist)))
        s_entropy = float(-np.sum(s_p * np.log2(s_p + 1e-12)) / np.log2(8.0))

        # Value distribution (8 bins, range 0..256)
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten()
        v_p = v_hist / float(max(1.0, np.sum(v_hist)))
        v_entropy = float(-np.sum(v_p * np.log2(v_p + 1e-12)) / np.log2(8.0))

        return {
            "laplacian_var_norm": lap_var_norm,
            "laplacian_entropy": lap_entropy,
            "color_hue_entropy": float(np.clip(h_entropy, 0.0, 1.0)),
            "color_sat_entropy": float(np.clip(s_entropy, 0.0, 1.0)),
            "color_val_entropy": float(np.clip(v_entropy, 0.0, 1.0)),
        }

    # =========================================================================
    # DPATCH & JPEG Feature Calculations
    # =========================================================================

    @staticmethod
    def compute_grid_norm_ratio(roi: np.ndarray, grid_size: Tuple[int, int] = (8, 8)) -> float:
        """Compute max spatial grid cell energy to mean grid cell energy ratio over ROI."""
        if roi is None or roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            return 1.0

        h, w = roi.shape[:2]
        gh, gw = grid_size
        cell_h = h // gh
        cell_w = w // gw
        if cell_h == 0 or cell_w == 0:
            return 1.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

        cell_norms = []
        for i in range(gh):
            for j in range(gw):
                cell = lap[i * cell_h : (i + 1) * cell_h, j * cell_w : (j + 1) * cell_w]
                cell_norms.append(float(np.linalg.norm(cell)))

        norms = np.array(cell_norms, dtype=np.float32)
        mean_norm = float(np.mean(norms))
        max_norm = float(np.max(norms))
        return float(max_norm / (mean_norm + 1e-6))

    @staticmethod
    def compute_jpeg_recompression_delta(
        frame: np.ndarray,
        candidate_roi: Optional[Sequence[float]] = None,
        quality: int = 75,
    ) -> float:
        """Compute ratio of high-frequency energy lost under Q=75 JPEG compression inside candidate ROI vs background."""
        return SpatialFeatureNormClipper.compute_jpeg_recompression_delta(
            frame, candidate_roi=candidate_roi, quality=quality
        )

    # =========================================================================
    # Extraction Pipeline
    # =========================================================================

    def extract_single(
        self,
        frame: np.ndarray,
        track: Track,
        clipper: Optional[SpatialFeatureNormClipper] = None,
    ) -> FeaturePacket:
        """Extract fused 1D feature vector for a single tracked person."""
        bbox = track.latest_bbox
        roi = self.crop_upper_body(frame, bbox)

        temporal_feats = self.compute_temporal_features(track)
        visual_feats = self.compute_visual_features(roi)

        active_clipper = clipper or self.clipper
        track_patch = getattr(track, "patch_roi", None)

        def _overlaps_person(patch_box: Sequence[float], person_box: Sequence[float]) -> bool:
            if len(patch_box) < 4 or len(person_box) < 4:
                return False
            px1, py1, px2, py2 = [float(v) for v in person_box[:4]]
            rx1, ry1, rx2, ry2 = [float(v) for v in patch_box[:4]]
            rcx, rcy = (rx1 + rx2) / 2.0, (ry1 + ry2) / 2.0
            pw, ph = max(1.0, px2 - px1), max(1.0, py2 - py1)
            return bool(
                (px1 + 0.05 * pw) <= rcx <= (px2 - 0.05 * pw)
                and (py1 + 0.05 * ph) <= rcy <= (py2 - 0.05 * ph)
                and 0.01 <= ((max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)) / (pw * ph)) <= 0.60
            )

        candidate_patch_rois: List[List[float]] = []
        if track_patch is not None and len(track_patch) >= 4:
            candidate_patch_rois.append([float(v) for v in track_patch[:4]])
        if active_clipper is not None and getattr(active_clipper, "patch_rois", None):
            for r in active_clipper.patch_rois:
                if _overlaps_person(r, bbox):
                    candidate_patch_rois.append([float(v) for v in r[:4]])

        # Upper-body bounding coords fallback for localized JPEG delta when no explicit patch_roi matched
        bx1, by1, bx2, by2 = [float(v) for v in bbox[:4]]
        bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)
        torso_coords = [
            bx1 + self.torso_horizontal_inset * bw,
            by1 + self.torso_top_ratio * bh,
            bx2 - self.torso_horizontal_inset * bw,
            by1 + self.torso_bottom_ratio * bh,
        ]
        roi_for_jpeg = candidate_patch_rois[0] if candidate_patch_rois else torso_coords

        local_grid_norm = self.compute_grid_norm_ratio(roi)
        if active_clipper is not None and active_clipper.max_grid_norm_ratio > 0 and candidate_patch_rois:
            max_grid_norm_ratio = max(local_grid_norm, float(active_clipper.max_grid_norm_ratio))
        else:
            max_grid_norm_ratio = local_grid_norm

        jpeg_recompression_delta = self.compute_jpeg_recompression_delta(
            frame, candidate_roi=roi_for_jpeg
        )

        dpatch_feats: Dict[str, float] = {
            "max_grid_norm_ratio": float(max_grid_norm_ratio),
            "jpeg_recompression_delta": float(jpeg_recompression_delta),
        }

        fused_dict: Dict[str, float] = {}
        fused_dict.update(temporal_feats)
        fused_dict.update(visual_feats)
        fused_dict.update(dpatch_feats)

        # Assemble fixed-order 1D float32 vector matching FEATURE_NAMES
        vector = np.array(
            [fused_dict.get(name, 0.0) for name in FEATURE_NAMES],
            dtype=np.float32,
        )

        # Sanitize against any NaN or Inf
        vector = np.nan_to_num(vector, nan=0.0, posinf=1.0, neginf=0.0)

        delta_p_obj = float(getattr(track, "delta_p_obj", 0.0))
        return FeaturePacket(
            track_id=track.track_id,
            bbox=bbox,
            feature_vector=vector,
            feature_dict=fused_dict,
            upper_body_roi=roi,
            candidate_patch_rois=candidate_patch_rois,
            delta_p_obj=delta_p_obj,
        )

    def extract_batch(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        clipper: Optional[SpatialFeatureNormClipper] = None,
    ) -> List[FeaturePacket]:
        """Extract features for all active tracks in the current frame."""
        return [self.extract_single(frame, trk, clipper=clipper) for trk in tracks]

    def extract_feature_matrix(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        clipper: Optional[SpatialFeatureNormClipper] = None,
    ) -> np.ndarray:
        """Extract 2D feature matrix of shape (num_tracks, 15) for fast tabular model inference."""
        packets = self.extract_batch(frame, tracks, clipper=clipper)
        if not packets:
            return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32)
        return np.vstack([p.feature_vector for p in packets])
