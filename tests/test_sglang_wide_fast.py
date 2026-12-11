import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.sglang_wide_fast import (
    header_extents, SelectiveShardFilter, patch_weight_utils, Stages,
)


def write_fake(path, rows):
    header = json.dumps(rows,separators=(",",":")).encode()
    n = sum(b["data_offsets"][1]-b["data_offsets"][0] for b in rows.values())
    path.write_bytes(len(header).to_bytes(8,"little")+header+b"\0"*n)


class SelectiveTests(unittest.TestCase):
    def test_header_and_exact_plan(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"x.safetensors"
            write_fake(p,{"model.language_model.layers.0.a":{"data_offsets":[0,4]},
                          "other":{"data_offsets":[4,8]}})
            self.assertEqual(header_extents(p),{"model.language_model.layers.0.a":4,"other":4})
            f=SelectiveShardFilter([p],{"model.layers.0.a"},4,Path(td))
            self.assertTrue(f.omits(p))
            with self.assertRaisesRegex(ValueError,"coverage"):
                SelectiveShardFilter([p],{"model.layers.0.a"},5,Path(td))
            with self.assertRaisesRegex(ValueError,"coverage"):
                SelectiveShardFilter([p],{"missing"},4,Path(td))

    def test_native_patch(self):
        src='''def buffered_multi_thread_safetensors_weights_iterator(hf_weights_files, disable_mmap=False):
    """Native sliding window."""
    def _load_file(st_file):
        if disable_mmap:
            result = original(st_file)
        else:
            result = other(st_file)
        return result
    for p in hf_weights_files:
        yield from _load_file(p)
'''
        result=patch_weight_utils(src)
        compile(result,"<fixture>","exec")
        self.assertIn("elif disable_mmap:",result)
        self.assertIn("_kv_filter.finish()",result)
        self.assertIn("_KILOVOLT_DRAFT_LOAD.get() is False",result)


try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class PipelineDestinationTests(unittest.TestCase):
    def test_existing_cpu_destination(self):
        from kilovolt.stage_pipeline import load_blocks
        payload=b"abcdefgh"*1024
        block={"id":0,"offset":0,"nbytes":len(payload),"device_kind":"cpu",
               "sha256":hashlib.sha256(payload).hexdigest()}
        manifest={"payload_bytes":len(payload),"blocks":[block]}
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/"payload.bin").write_bytes(payload)
            dest=torch.empty(len(payload),dtype=torch.uint8)
            out=load_blocks(td,manifest,"cpu",1024,Stages(),destination_blocks=[dest])
            self.assertIs(out[0],dest)
            self.assertEqual(bytes(dest.numpy()),payload)
            with self.assertRaisesRegex(ValueError,"destination"):
                load_blocks(td,manifest,"cpu",1024,Stages(),destination_blocks=[dest[:-1]])
            bad={**manifest,"blocks":[{**block,"sha256":"0"*64}]}
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_blocks(td,bad,"cpu",1024,Stages(),destination_blocks=[dest])


@unittest.skipIf(torch is None,"PyTorch unavailable")
class DirectReaderTests(unittest.TestCase):
    def test_exact_source_bytes_and_zero_extent(self):
        from benchmarks.sglang_wide_fast import (
            readinto_shard, tensor_digest, certify_retained, header_extents,
        )
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"mixed.safetensors"
            original={"omitted":torch.arange(9,dtype=torch.float32),
                      "retained":torch.tensor([1.0,-0.0,3.0],dtype=torch.bfloat16),
                      "scalar":torch.tensor(7,dtype=torch.int64),
                      "empty":torch.empty((0,3),dtype=torch.float32)}
            save_file(original,str(path))
            names=set(original)-{"omitted"}
            f=SelectiveShardFilter([path],{"omitted"},36,Path(td))
            cert,stats=certify_retained([path],f.plan)
            self.assertEqual(stats["keys"],len(names))
            retained=cert["shards"][path.name]
            result,metrics=readinto_shard(path,names,retained)
            self.assertEqual(set(result),names)
            self.assertEqual(metrics["payload_bytes_read"],14)
            for name in names:
                self.assertEqual(result[name].dtype,original[name].dtype)
                self.assertEqual(result[name].shape,original[name].shape)
                self.assertEqual(tensor_digest(result[name]),tensor_digest(original[name]))
            retained["retained"]["sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"checksum"):
                readinto_shard(path,names,retained)

    def test_overlap_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"bad.safetensors"
            write_fake(path,{"a":{"data_offsets":[0,4]},
                             "b":{"data_offsets":[2,6]}})
            with self.assertRaisesRegex(ValueError,"overlapping"):
                header_extents(path)
