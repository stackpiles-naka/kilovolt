import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.baseline import (
    Stages, atomic_json, read_files, summarize_trials, summary,
)


class BaselineTests(unittest.TestCase):
    def test_summary_retains_sample_count_and_median(self):
        self.assertIsNone(summary([]))
        self.assertEqual(summary([3, 1, 2]), {"n": 3, "min": 1, "median": 2, "max": 3})

    def test_read_files_digest_and_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_bytes(b"abc")
            b.write_bytes(b"defgh")
            result = read_files([a, b], digest=True, chunk_mib=1)
            self.assertEqual(result["bytes"], 8)
            self.assertEqual(result["hashes"][0]["sha256"], hashlib.sha256(b"abc").hexdigest())
            self.assertEqual(result["hashes"][1]["bytes"], 5)

    def test_atomic_json_replaces(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sub" / "report.json"
            atomic_json(path, {"status": "running"})
            atomic_json(path, {"status": "success"})
            self.assertEqual(json.loads(path.read_text()), {"status": "success"})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_stage_retained(self):
        stages = Stages()
        with self.assertRaises(ValueError):
            with stages.stage("load"):
                raise ValueError()
        self.assertEqual(stages.intervals[0]["status"], "failed")
        self.assertEqual(stages.current, "load")

    def test_failure_count_and_stage_aggregation(self):
        report = summarize_trials([
            {"status": "success", "launch_to_ready_s": 2,
             "stages": [{"name": "load", "seconds": 1, "status": "success"}]},
            {"status": "failed", "launch_to_ready_s": 100},
        ])
        self.assertEqual(report["successful"], 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["launch_to_ready_s"]["median"], 2)
        self.assertEqual(report["stage_seconds"]["load"]["median"], 1)


if __name__ == "__main__":
    unittest.main()
