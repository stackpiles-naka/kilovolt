import tempfile
import unittest
from pathlib import Path

from benchmarks.baseline import Stages
from kilovolt import image

try:
    import torch
except ImportError:
    torch = None


def example():
    return {"version":0,"byteorder":"little","source":{"test_cpu":True},
            "payload_bytes":16,
            "blocks":[{"id":0,"offset":0,"nbytes":16,"device_kind":"cpu","sha256":"0"*64}],
            "tensors":[{"name":"a","kind":"parameter","persistent":True,"block":0,"object":0,
                        "dtype":"float32","shape":[4],"stride":[1],"storage_offset":0,
                        "requires_grad":False},
                       {"name":"b","kind":"buffer","persistent":False,"block":0,"object":1,
                        "dtype":"float32","shape":[2],"stride":[2],"storage_offset":0,
                        "requires_grad":False}]}


class ManifestTests(unittest.TestCase):
    def test_valid_alias_and_strided_view(self):
        self.assertEqual(image.validate_manifest(example(),16)["payload_bytes"],16)

    def test_invalid_metadata(self):
        for field,value in [("storage_offset",1),("stride",[100]),("dtype","unknown"),("block",1),
                            ("shape",[0]),("object",-1)]:
            m=example()
            m["tensors"][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                image.validate_manifest(m,16)

    def test_reject_uncovered_storage(self):
        m=example()
        m["tensors"][0]["shape"]=[3]
        with self.assertRaises(ValueError):
            image.validate_manifest(m,16)

    def test_reject_conflicting_alias(self):
        m=example()
        m["tensors"][1]["object"]=0
        with self.assertRaises(ValueError):
            image.validate_manifest(m,16)

    def test_reject_payload_mismatch(self):
        with self.assertRaises(ValueError):
            image.validate_manifest(example(),15)


@unittest.skipIf(torch is None,"PyTorch not installed; run in benchmark environment")
class TensorRoundTripTests(unittest.TestCase):
    def test_roundtrip_alias_view_and_corruption(self):
        def model(device="cpu"):
            with torch.device(device):
                m=torch.nn.Module()
                m.a=torch.nn.Parameter(torch.arange(8,dtype=torch.float32),requires_grad=False)
                m.tied=m.a
                m.register_buffer("b",m.a.detach()[1::2],persistent=False)
                m.register_buffer("c",torch.tensor([1,2,3],dtype=torch.int64))
                m.attr=m.b
                return m
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"image"
            src=model()
            m=image.capture(src,path,"cpu",{"test_cpu":True},7)
            self.assertEqual(len(m["blocks"]),2)
            dst=model('meta')
            blocks=image.load_blocks(path,image.load_manifest(path),"cpu",5,Stages())
            image.bind(dst,m,blocks)
            self.assertTrue(image.verify_readback(dst,m,"cpu",3)["bitwise_storage_equal"])
            self.assertIs(dst.a,dst.tied)
            self.assertIs(dst.attr,dst.b)
            self.assertEqual(dst.b.stride(),(2,))
            self.assertEqual(dst.b.storage_offset(),1)
            self.assertTrue(torch.equal(src.a,dst.a))
            self.assertTrue(torch.equal(src.b,dst.b))
            with (path/"payload.bin").open("r+b") as f:
                f.seek(0)
                f.write(b"\xff")
            with self.assertRaisesRegex(ValueError,"checksum"):
                image.load_blocks(path,m,"cpu",7,Stages())


if __name__=="__main__":
    unittest.main()
