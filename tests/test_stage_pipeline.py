import tempfile
import threading
import unittest
from pathlib import Path

from benchmarks.baseline import Stages
from benchmarks.pipeline import round_order, summarize
from benchmarks.staged import VARIANTS
from kilovolt import image, stage_pipeline

try:
    import torch
except ImportError:
    torch = None


class StageScheduleTests(unittest.TestCase):
    def test_balanced_order_and_reference(self):
        for position in range(len(VARIANTS)):
            self.assertEqual({round_order(i,VARIANTS)[position] for i in range(5)},set(VARIANTS))
        trials=[
            {"variant":"baseline","round":1,"status":"success","stages":[
                {"name":"model_from_pretrained","seconds":6,"status":"success"}]},
            {"variant":"v3","round":1,"status":"success","image_restore_total_s":3,"stages":[]},
            {"variant":"stage2","round":1,"status":"success","image_restore_total_s":2,"stages":[]},
        ]
        out=summarize(trials,VARIANTS,("baseline","v3"))
        self.assertEqual(out["comparisons"]["stage2"]["baseline"]["model_load_speedup"],3)
        self.assertEqual(out["comparisons"]["stage2"]["v3"]["model_load_speedup"],1.5)


@unittest.skipIf(torch is None,"PyTorch not installed")
class StageRestoreTests(unittest.TestCase):
    @staticmethod
    def make(device):
        with torch.device(device):
            m=torch.nn.Module()
            m.a=torch.nn.Parameter(torch.arange(23,dtype=torch.float32),requires_grad=False)
            m.tied=m.a
            m.register_buffer("b",m.a.detach()[1::2],persistent=False)
            m.register_buffer("c",torch.arange(7,dtype=torch.int64))
            m.register_buffer("d",torch.arange(43,dtype=torch.int32))
            m.register_buffer("e",torch.arange(3,dtype=torch.int16))
            return m

    def test_roundtrip_and_corruption_with_small_ring(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"image"
            src=self.make("cpu")
            manifest=image.capture(src,path,"cpu",{"test_cpu":True},11)
            expected=sum(b["nbytes"] for b in manifest["blocks"])
            for workers in (1,2,4):
                with self.subTest(workers=workers):
                    stats={}
                    blocks=stage_pipeline.load_blocks(path,manifest,"cpu",13,Stages(),
                                                      hash_workers=workers,slots=2,metrics=stats)
                    dst=image.bind(self.make("meta"),manifest,blocks)
                    self.assertTrue(image.verify_readback(dst,manifest,"cpu",9)["bitwise_storage_equal"])
                    self.assertIs(dst.a,dst.tied)
                    self.assertTrue(torch.equal(dst.b,src.b))
                    self.assertEqual(stats["bytes_hashed"],expected)
                    self.assertEqual(stats["bytes_read"],expected)
                    self.assertEqual(stats["bytes_cpu_copy"],expected)
                    self.assertEqual(stats["block_checksums_verified"],4)
                    self.assertEqual(stats["buffer_count"],2)
                    self.assertEqual(len(stats["hash_worker_details"]),workers)
            with (path/"payload.bin").open("r+b") as f:
                f.write(b"\xff")
            for workers in (1,4):
                with self.subTest(corrupt=workers),self.assertRaisesRegex(ValueError,"checksum"):
                    stage_pipeline.load_blocks(path,manifest,"cpu",13,Stages(),
                                               hash_workers=workers,slots=2)
            self.assertFalse(any(t.name.startswith("kilovolt-hash-") or
                                 t.name=="kilovolt-read" for t in threading.enumerate()))

    def test_reader_failure_joins_workers(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"image"
            manifest=image.capture(self.make("cpu"),path,"cpu",{"test_cpu":True},11)
            with (path/"payload.bin").open("r+b") as f:
                f.truncate(manifest["payload_bytes"]-1)
            with self.assertRaisesRegex(ValueError,"truncated payload"):
                stage_pipeline.load_blocks(path,manifest,"cpu",13,Stages(),hash_workers=4,slots=2)
            self.assertFalse(any(t.name.startswith("kilovolt-hash-") or
                                 t.name=="kilovolt-read" for t in threading.enumerate()))


if __name__=="__main__":
    unittest.main()
