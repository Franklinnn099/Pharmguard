"""
End-to-end integration tests for PharmaGuard pipeline.
"""

import numpy as np
import pytest
from pharmaguard.config import PharmaGuardConfig
from pharmaguard.pipeline import PharmaGuardPipeline, PipelineOutput


def test_pipeline_end_to_end_synthetic_frame():
    config = PharmaGuardConfig()
    config.detector.device = "cpu"
    pipeline = PharmaGuardPipeline(config)

    # Synthetic RGB frame (640x480)
    frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    # Process frame
    output = pipeline.process_frame(frame)

    assert isinstance(output, PipelineOutput)
    assert output.annotated_frame_rgb.shape == (480, 640, 3)
    assert output.connection_status == "ONLINE"
    assert output.latency_ms > 0
    assert output.fps >= 0
    assert isinstance(output.active_ids, list)


def test_pipeline_reset_state():
    config = PharmaGuardConfig()
    config.detector.device = "cpu"
    pipeline = PharmaGuardPipeline(config)

    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    pipeline.process_frame(frame)
    pipeline.reset_state()

    assert pipeline.frame_counter == 0
    assert len(pipeline.alert_manager.alert_history) == 0
    assert len(pipeline.tracker.tracked_registry) == 0


def test_bag_detector_cadence_is_time_based_not_frame_based():
    """Bag boxes refresh every objects.interval_sec of frame time, so a 10 fps phone and a 30 fps webcam run the
    bag model equally often over the same seconds."""
    from pharmaguard.detector import DetectionResult

    class Empty:
        def detect(self, frame):
            return DetectionResult()

        def get_model_info(self):
            return {"device": "cpu", "model_name": "empty", "has_keypoints": True}

    class CountingBags(Empty):
        calls = 0

        def detect(self, frame):
            CountingBags.calls += 1
            return DetectionResult()

    def runs(fps):
        cfg = PharmaGuardConfig()
        cfg.objects.enabled, cfg.recording.enabled = False, False
        cfg.objects.on_demand = False                  # run continuously so only the cadence is measured
        p = PharmaGuardPipeline(cfg, detector=Empty())
        p.object_detector, CountingBags.calls = CountingBags(), 0
        frame = np.zeros((240, 320, 3), np.uint8)
        for i in range(int(3.0 * fps)):
            p.process_frame(frame, timestamp=i / fps)
        return CountingBags.calls

    assert abs(runs(10) - runs(30)) <= 1 and 9 <= runs(30) <= 11      # 3 s / 0.3 s
