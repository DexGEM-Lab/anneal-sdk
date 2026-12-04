import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ego_anno import ClientError, e2e


def imu_document():
    return {
        "schema": "anneal-imu/v1",
        "timestamp_unit": "seconds",
        "accelerometer_unit": "g",
        "gyroscope_unit": "deg/s",
        "accelerometer_semantics": "specific_force",
        "imu_frame": "capture-sensor",
        "camera_frame": "opencv",
        "T_camera_imu": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        "camera_clock_offset_seconds": -1000,
        "max_gap_seconds": 0.25,
        "provenance": {"source_id": "capture/original.csv", "source_sha256": "AB" * 32},
        "samples": [
            {"timestamp_seconds": 1000 + frame / 15,
             "accelerometer": [0, 0, 1], "gyroscope": [0, 0, 12]}
            for frame in range(31)
        ],
    }


class IMUFileTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "imu.json"

    def test_preserves_original_bytes_timestamps_units_and_provenance(self):
        original = json.dumps(imu_document(), indent=2).encode() + b"\n"
        self.path.write_bytes(original)
        self.assertEqual(e2e.load_imu(self.path), original)
        self.assertIsNone(e2e.load_imu(None))

    def test_rejects_non_object_nonfinite_invalid_and_non_utf8_json(self):
        for data in (b"[]", b"null", b"{} trailing", b'{"a":NaN}', b'{"a":Infinity}',
                     b'{"a":1e999}', b'{"a":"\xff"}'):
            with self.subTest(data=data):
                self.path.write_bytes(data)
                with self.assertRaisesRegex(ClientError, "finite UTF-8 JSON object"):
                    e2e.load_imu(self.path)
        with self.assertRaisesRegex(ClientError, "file path"):
            e2e.load_imu(imu_document())

    def test_enforces_raw_size_including_whitespace(self):
        self.assertEqual(e2e.MAX_IMU_BYTES, 16 * 1024 * 1024)
        with self.path.open("wb") as out:
            out.write(b"{}")
            out.seek(e2e.MAX_IMU_BYTES)
            out.write(b" ")
        with self.assertRaisesRegex(ClientError, "exceeds 16 MiB"):
            e2e.load_imu(self.path)

    def test_size_boundary_and_canonical_json_expansion(self):
        with mock.patch.object(e2e, "MAX_IMU_BYTES", 100):
            original = b"{}" + b" " * 98
            self.path.write_bytes(original)
            self.assertEqual(e2e.load_imu(self.path), original)
            self.path.write_bytes(json.dumps({"a": "é" * 30}, ensure_ascii=False).encode())
            with self.assertRaisesRegex(ClientError, "canonical JSON exceeds"):
                e2e.load_imu(self.path)


if __name__ == "__main__":
    unittest.main()
