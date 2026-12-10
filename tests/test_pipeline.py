import tempfile
import threading
import unittest
from pathlib import Path

from benchmarks.baseline import Stages
from benchmarks.pipeline import VARIANTS, round_order, summarize
from kilovolt import image, restore_pipeline

try:
    import torch
except ImportError:
    torch = None


class PipelineTests(unittest.TestCase):
    def test_rotated_order(self):
        orders=[round_order(i) for i in range(5)]
        self.assertEqual({o[0] for o in orders},set(VARIANTS))
        for position in range(5):
            self.assertEqual({o[position] for o in orders},set(VARIANTS))

    def test_overlapped_joins_and_propagates(self):
        barrier=threading.Barrier(2, timeout=5)
        def skeleton():
            barrier.wait()
            return "model"
        def load():
            barrier.wait()
            return "blocks"
        self.assertEqual(restore_pipeline.overlapped(skeleton,load),("model","blocks"))
        def fail():
            raise ValueError("load failed")
        with self.assertRaisesRegex(ValueError,"load failed"):
            restore_pipeline.overlapped(lambda:None,fail)

    def test_summary_matched_rounds(self):
        base={"variant":"baseline","round":1,"status":"success",
              "stages":[{"name":"model_from_pretrained","seconds":6,"status":"success"}]}
        v0={"variant":"v0","round":1,"status":"success","image_restore_total_s":5,"stages":[]}
        v1={"variant":"v1","round":1,"status":"success","image_restore_total_s":3,"stages":[]}
        out=summarize([base,v0,v1])
        self.assertEqual(out["comparisons"]["v1"]["baseline"]["model_load_speedup"],2)
        self.assertEqual(out["comparisons"]["v1"]["v0"]["paired_load_seconds_saved"]["median"],2)
        self.assertIsNone(out["variants"]["v3"]["model_load_s"])


@unittest.skipIf(torch is None,"PyTorch not installed")
class VerifiedRestoreTests(unittest.TestCase):
    def test_both_paths_and_corruption(self):
        def make(device):
            with torch.device(device):
                m=torch.nn.Module()
                m.a=torch.nn.Parameter(torch.arange(23,dtype=torch.float32),requires_grad=False)
                m.tied=m.a
                m.register_buffer("b",m.a.detach()[1::2],persistent=False)
                m.register_buffer("c",torch.arange(7,dtype=torch.int64))
                return m
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"image"
            src=make("cpu")
            manifest=image.capture(src,path,"cpu",{"test_cpu":True},11)
            for double in (False,True):
                with self.subTest(double=double):
                    stats={}
                    blocks=restore_pipeline.load_blocks(path,manifest,"cpu",13,Stages(),
                                                        pipeline=double,metrics=stats)
                    dst=image.bind(make("meta"),manifest,blocks)
                    self.assertTrue(image.verify_readback(dst,manifest,"cpu",9)["bitwise_storage_equal"])
                    self.assertIs(dst.a,dst.tied)
                    self.assertTrue(torch.equal(dst.b,src.b))
                    self.assertEqual(stats["buffer_count"],2 if double else 1)
                    self.assertEqual(stats["bytes_hashed"],148)
                    self.assertEqual(stats["bytes_read"],148)
                    self.assertEqual(stats["bytes_cpu_copy"],148)
                    self.assertEqual(stats["block_checksums_verified"],2)
            with (path/"payload.bin").open("r+b") as f:
                f.write(b"\xff")
            for double in (False,True):
                with self.assertRaisesRegex(ValueError,"checksum"):
                    restore_pipeline.load_blocks(path,manifest,"cpu",13,Stages(),pipeline=double)


if __name__=="__main__":
    unittest.main()
