import copy
import unittest

from benchmarks.sglang_wide_storage import (
    LAYERS, LINEAR, SOURCE_KEYS, TOTAL_BYTES, SOURCE_BYTES,
    INDEX_SCHEMA, source_names, layer_bytes, expected_names, validate_index,
)


def index_fixture():
    return {"schema":INDEX_SCHEMA,"payload_bytes":TOTAL_BYTES,
            "source_keys":SOURCE_KEYS,"checkpoint_input_bytes":SOURCE_BYTES,
            "layers":[{"layer":i,"linear":i in LINEAR,"bytes":layer_bytes(i),
                       "source_checks":len(source_names(i)),"manifest_sha256":"a"*64}
                      for i in range(LAYERS)]}


class WidePlanTests(unittest.TestCase):
    def test_exact_plan(self):
        self.assertEqual(len(LINEAR),30)
        self.assertEqual(TOTAL_BYTES,33739904640)
        self.assertEqual(SOURCE_BYTES,33739902720)
        self.assertEqual(SOURCE_KEYS,61650)
        names=set().union(*(source_names(i) for i in range(LAYERS)))
        self.assertEqual(len(names),SOURCE_KEYS)
        self.assertEqual(sum(layer_bytes(i) for i in range(LAYERS)),TOTAL_BYTES)
        self.assertEqual(len(expected_names(0)),13)
        self.assertEqual(len(expected_names(3)),4)
        self.assertFalse(any("ple" in n or "mtp" in n for n in names))

    def test_index_validation(self):
        item=index_fixture()
        self.assertEqual(len(validate_index(item)),64)
        for change in ({"layer":1},{"linear":False},{"bytes":1},
                       {"source_checks":1},{"manifest_sha256":"z"*64}):
            broken=copy.deepcopy(item)
            broken["layers"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_index(broken)
        broken=copy.deepcopy(item)
        broken["layers"].pop()
        with self.assertRaises(ValueError):
            validate_index(broken)


try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class WideProofTests(unittest.TestCase):
    def test_only_named_widening(self):
        from benchmarks.sglang_storage_sample import prove_tensor_bytes
        x=torch.tensor([-2.,1.],dtype=torch.bfloat16)
        _,n,cast=prove_tensor_bytes(x.float(),x,"model.layers.39.linear_attn.A_log",
                                    allow_layer_a_log=True)
        self.assertEqual(n,8)
        self.assertEqual(cast["operation"],"bf16_to_fp32")
        for name in ("model.layers.40.linear_attn.A_log","model.layers.3.other.A_log"):
            with self.assertRaises(ValueError):
                prove_tensor_bytes(x.float(),x,name,allow_layer_a_log=True)
