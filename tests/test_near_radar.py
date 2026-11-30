import unittest
from unittest.mock import Mock

import numpy as np

from scanner_app.detection import POSITIONS_PER_SIDE, Background, Detection, Tracker, merge_radar_detections
from scanner_app.geometry import RADIAL_FACTOR, RAYS, RangeProfile, Scan
from scanner_app.protocol import Flags, Frame, Mode, SerialLink, SonarState


def scan_at_depth(meters: float) -> Scan:
    depth = np.full((8, 8), meters)
    origin = np.array((0.0, 0.0, 0.0675))
    valid = np.zeros((8, 8), dtype=bool)
    valid[6, 3:5] = True
    return Scan(depth, valid, origin + depth[..., None] * RAYS, depth * RADIAL_FACTOR, origin,
                np.empty((0, 3)), None)


class NearRadarTest(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = RangeProfile.for_cm(30)

    def test_table_return_is_rejected_and_target_above_plane_is_kept(self):
        baseline = Background()
        table_depth = -0.0675 / RAYS[6, 3, 2]
        baseline.depth[1, POSITIONS_PER_SIDE, 6, 3:5] = table_depth
        frame = Frame(1, 1, 1, 1, 100000, 0, 0.0, 0.0, 1, Mode.RADAR, Flags.POSE_VALID,
                      SonarState.OFF, 0, 0, 0.0, 0.0, np.zeros((8, 8)), np.zeros((8, 8)))
        plane = (np.array((0.0, 0.0, 1.0)), np.zeros(3))

        jitter = scan_at_depth(table_depth - 0.021)
        candidates, _ = baseline.compare(frame, jitter, self.profile)
        self.assertEqual(candidates.sum(), 2)
        filtered, _ = baseline.compare(frame, jitter, self.profile, table_plane=plane)
        self.assertFalse(filtered.any())

        target = scan_at_depth(table_depth - 0.052)
        raised, _ = baseline.compare(frame, target, self.profile, table_plane=plane)
        self.assertEqual(raised.sum(), 2)

    def test_merges_one_target_across_heights_and_leaves_separate_target(self):
        scan = scan_at_depth(0.5)
        detections = [
            Detection(np.array((0.020, 0.192, 0.02)), True, True),
            Detection(np.array((-0.020, 0.218, 0.09)), True, True),
            Detection(np.array((0.085, 0.20, 0.06)), True, True),
        ]
        merged = merge_radar_detections(detections, scan.origin, self.profile)
        self.assertEqual(len(merged), 2)

        tracker = Tracker()
        tracker.update(merged, scan, self.profile, 1.0, near_radar=True)
        self.assertFalse(tracker.markers(1.0, near_radar=True))
        tracker.update(detections[1:], scan, self.profile, 1.25, near_radar=True)
        self.assertEqual(sum(m.visible for m in tracker.markers(1.25, near_radar=True)), 2)
        self.assertFalse(any(m.visible for m in tracker.markers(2.6, near_radar=True)))

    def test_step_command_keeps_existing_mode_commands(self):
        link = SerialLink.__new__(SerialLink)
        link._serial = Mock()
        link.set_mode(Mode.RADAR, 12, step_radar=True)
        link._serial.write.assert_called_once_with(b"\nRADAR:STEP 12\nMODE:RADAR 12\n")
        link._serial.reset_mock()
        link.set_mode(Mode.SCAN3D, 13, step_radar=True)
        link._serial.write.assert_called_once_with(b"\nMODE:SCAN3D 13\n")
        link._serial.reset_mock()
        link.set_mode(Mode.RADAR, 14)
        link._serial.write.assert_called_once_with(b"\nMODE:RADAR 14\n")


if __name__ == "__main__":
    unittest.main()

