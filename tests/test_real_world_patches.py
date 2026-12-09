"""End-to-end integration tests for Dual-Model propagation, Pass 1 raw confidence
preservation, per-torso clipper ROI filtering, and static image inspection.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.classifier.attack_classifier import AttackClassifier
from src.detection.detector import Detection, YOLOv8ONNXDetector
from src.detection.feature_extractor import DualFeatureExtractor, SpatialFeatureNormClipper
from src.detection.tracker import ByteTracker, Track
from src.server.app import app
from src.server.stream_engine import StreamEngine


def test_patch_conf_propagates_through_detector_tracker_and_stream_engine():
    """Ad-YOLO patch_conf >= 0.45 triggers Case B even when delta_p_obj is mild (0.09 < 0.15)."""
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Paint high-contrast patch inside torso so inpainted frame differs from raw frame
    frame[150:230, 260:340] = np.random.RandomState(42).randint(0, 255, (80, 80, 3), dtype=np.uint8)
    person_box = np.array([220.0, 80.0, 380.0, 400.0], dtype=np.float32)
    patch_box = [260.0, 150.0, 340.0, 230.0]

    class MockBoxes:
        xyxy = torch.tensor([patch_box])
        cls = torch.tensor([1.0])
        conf = torch.tensor([0.78])

    class MockRes:
        boxes = MockBoxes()

    class MockPatchModel:
        names = {0: "person", 1: "adversarial_patch"}

        def predict(self, *args, **kwargs):
            return [MockRes()]

    detector = YOLOv8ONNXDetector(session="mock", patch_model=MockPatchModel())

    # Pass 1 sees mild suppression (0.78), Pass 2 sees slight recovery (0.87 -> delta_p_obj = 0.09, below Case A's 0.15)
    def mock_detect(img, conf_threshold=None):
        is_inpainted = np.std(img[150:230, 260:340]) < np.std(frame[150:230, 260:340]) * 0.8
        c = 0.87 if is_inpainted else 0.78
        return [Detection(bbox=person_box, confidence=c, class_id=0, class_name="person")]

    detector.detect = mock_detect

    # Single-frame detection check: patch_conf and patch_roi must survive Pass 2 NMS merge
    dets = detector.detect_with_recovery(frame, conf_thresh=0.40, low_conf_thresh=0.15)
    persons = [d for d in dets if d.class_name == "person"]
    assert len(persons) == 1
    assert persons[0].patch_conf == pytest.approx(0.78, abs=1e-3)
    assert persons[0].delta_p_obj == pytest.approx(0.09, abs=1e-3)
    assert persons[0].patch_roi == patch_box

    # Multi-frame StreamEngine check: Case B fires via patch_conf and reaches K=4/5 persistence
    engine = StreamEngine(
        source=0,
        detector=detector,
        classifier=AttackClassifier("models/attack_classifier.joblib", threshold=0.65),
    )
    for i in range(4):
        _, telemetry = engine.process_frame(frame, timestamp=float(i))

    assert len(telemetry) == 1
    assert telemetry[0]["is_attack"] is True
    assert telemetry[0]["confirmed_attack_alert"] is True
    assert telemetry[0]["attack_probability"] >= 0.78


def test_pass2_recovery_preserves_raw_confidence_and_bridges_flicker():
    """Pass 2 recovery retains Pass 1 raw_confidence for feature extraction & bridges 1-frame dips."""
    person_box = np.array([200.0, 90.0, 340.0, 380.0], dtype=np.float32)
    patch_box = [235.0, 160.0, 305.0, 230.0]

    det_recovered = Detection(
        bbox=person_box,
        confidence=0.84,
        class_id=0,
        class_name="person",
        delta_p_obj=0.22,
        recovered_by_inpainting=True,
        is_attack=True,
        patch_roi=patch_box,
        raw_confidence=0.20,
    )
    det_dip = Detection(
        bbox=person_box,
        confidence=0.65,
        class_id=0,
        class_name="person",
        delta_p_obj=0.04,
        recovered_by_inpainting=False,
        is_attack=False,
        patch_roi=patch_box,
        raw_confidence=0.61,
    )

    trk = Track(det_recovered, frame_idx=0)
    trk.update(det_recovered, frame_idx=1)
    # 1-frame Pass 2 dip should still keep smoothed_delta_p_obj >= 0.15
    trk.update(det_dip, frame_idx=2)
    assert trk.smoothed_delta_p_obj >= 0.15

    # Temporal features should see the suppressed raw_confidence on frame 0/1 when updated with recovered
    trk2 = Track(
        Detection(bbox=person_box, confidence=0.90, class_id=0, class_name="person", raw_confidence=0.90),
        frame_idx=0,
    )
    trk2.update(det_recovered, frame_idx=1)
    feats = DualFeatureExtractor.compute_temporal_features(trk2)
    assert feats["conf_current"] == pytest.approx(0.20, abs=1e-3)
    assert feats["conf_drop"] == pytest.approx(0.70, abs=1e-3)


def test_extract_single_ignores_external_background_clipper_rois():
    """DualFeatureExtractor must filter clipper ROIs to the tracked person's torso, not background objects."""
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    person_box = np.array([150.0, 80.0, 290.0, 400.0], dtype=np.float32)

    clipper = SpatialFeatureNormClipper()
    clipper.max_grid_norm_ratio = 9.5
    # Background monitor ROI completely outside person_box
    clipper.patch_rois = [[450.0, 120.0, 580.0, 260.0]]

    trk = Track(Detection(bbox=person_box, confidence=0.90, class_id=0, class_name="person"), frame_idx=0)
    fe = DualFeatureExtractor(clipper=clipper)
    pkt = fe.extract_single(frame, trk)

    assert pkt.candidate_patch_rois == []


def test_inspect_image_endpoint_static_detection_and_validation():
    """POST /api/v1/inspect-image inspects single static images cleanly and rejects invalid formats."""
    with TestClient(app) as client:
        # 1. Invalid extension returns 400
        bad_res = client.post(
            "/api/v1/inspect-image",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
        )
        assert bad_res.status_code == 400

        # 2. Valid synthetic image returns 200 with annotated_image_b64 and detections list
        img = np.full((480, 640, 3), 140, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        res = client.post(
            "/api/v1/inspect-image",
            files={"file": ("test.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        assert data["width"] == 640
        assert data["height"] == 480
        assert isinstance(data["detections"], list)
        assert data["annotated_image_b64"].startswith("data:image/jpeg;base64,")


def test_comparison_endpoints_and_dashboard_sections():
    """Comparison API separates faulty Vanilla YOLOv8n baseline from ProYOLO defense cleanly."""
    with TestClient(app) as client:
        # 1. Dashboard serves both Vanilla YOLOv8n and ProYOLO comparison sections
        home = client.get("/")
        assert home.status_code == 200
        assert 'id="comparisonSection"' in home.text
        assert 'id="compareVanillaImg"' in home.text
        assert 'id="compareProyoloImg"' in home.text

        # 2. Single attacker preset: Vanilla detects 0 persons while ProYOLO flags the attack
        single_res = client.post("/api/v1/compare-image?preset=single_attacker")
        assert single_res.status_code == 200
        s_data = single_res.json()
        assert s_data["vanilla"]["persons_detected"] == 0
        assert s_data["proyolo"]["persons_detected"] >= 1
        assert s_data["proyolo"]["attacks_detected"] >= 1
        assert s_data["vanilla_image_b64"].startswith("data:image/jpeg;base64,")
        assert s_data["proyolo_image_b64"].startswith("data:image/jpeg;base64,")

        # 3. Clean baseline preset: Both detect clean people with 0 ProYOLO false alarms
        clean_res = client.post("/api/v1/compare-image?preset=clean_baseline")
        assert clean_res.status_code == 200
        c_data = clean_res.json()
        assert c_data["vanilla"]["persons_detected"] == 2
        assert c_data["proyolo"]["persons_detected"] == 2
        assert c_data["proyolo"]["attacks_detected"] == 0

        # 4. Demo comparison video source registration
        vid_res = client.post("/api/v1/compare-video/source?mode=demo")
        assert vid_res.status_code == 200
        v_data = vid_res.json()
        assert v_data["source_label"] == "proyolo_attack_demo.mp4"
        assert v_data["total_frames"] == 244
