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
