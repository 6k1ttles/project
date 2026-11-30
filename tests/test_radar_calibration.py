import unittest

import numpy as np

from scanner_app.detection import POSITIONS, POSITIONS_PER_SIDE, STEPS_PER_POSITION, RoomCalibration
from scanner_app.geometry import Geometry
from scanner_app.model import ScannerModel
from scanner_app.protocol import Flags, Frame, Mode, SonarState


def frame(sweep: int, direction: int, slot: int, status: int = 5, *, pose_valid: bool = True) -> Frame:
    steps = (slot - POSITIONS_PER_SIDE) * STEPS_PER_POSITION
    flags = Flags.FULL_SWEEP | (Flags.POSE_VALID if pose_valid else Flags(0))
    return Frame(
        boot=1, command=1, sequence=slot, sweep=sweep, time_us=slot * 100_000,
        steps=steps, yaw=steps * 360 / 4096, pitch=0, direction=direction, mode=Mode.RADAR, flags=flags,
        sonar_state=SonarState.OFF, sonar_mm=0, sonar_us=0, sonar_yaw=0, sonar_pitch=0,
        depth_mm=np.full((8, 8), 500, dtype=np.int16), target_status=np.full((8, 8), status, dtype=np.uint8),
    )


class RadarCalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = Geometry()
        self.calibration = RoomCalibration()

    def add(self, sample: Frame):
        scan = self.geometry.project(sample, 1.5) if sample.pose_valid else None
        return self.calibration.update(sample, scan)

    def test_completes_two_passes_at_ten_hz(self):
        slots = np.rint(np.linspace(1, POSITIONS - 2, 19)).astype(int)
        for sweep, direction in ((1, 1), (2, -1)):
            path = slots if direction == 1 else reversed(slots)
            for n, slot in enumerate(path):
                self.assertIsNone(self.add(frame(sweep, direction, int(slot), pose_valid=n > 0)))

        background = self.add(frame(3, 1, 1))
        self.assertIsNotNone(background)
        self.assertEqual(self.calibration.complete, {-1, 1})
        self.assertAlmostEqual(background.depth[0, POSITIONS_PER_SIDE, 3, 3], 0.5)
        self.assertTrue(np.isfinite(background.depth[1]).any())

    def test_rejects_part_of_a_pass_or_a_large_gap(self):
        for sweep, positions in ((1, range(9, POSITIONS)), (2, (*range(6), *range(22, POSITIONS)))):
            for slot in positions:
                self.add(frame(sweep, 1, slot))
        self.add(frame(3, -1, POSITIONS - 1))
        self.assertEqual(self.calibration.complete, set())

    def test_preview_reports_frames_without_reliable_measurements_or_pose(self):
        model = ScannerModel()
        model.ingest(frame(1, 1, 1, status=9), 1.0)
        self.assertIn("0 зон со статусом 5", model.snapshot(1.0).lidar_status)
        self.assertEqual(len(model.snapshot(1.0).lidar), 0)
        model.ingest(frame(1, 1, 3, pose_valid=False), 1.7)
        self.assertIn("ожидание угла", model.snapshot(1.7).lidar_status)


if __name__ == "__main__":
    unittest.main()

