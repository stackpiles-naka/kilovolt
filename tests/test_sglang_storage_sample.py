import copy
import unittest
from benchmarks.sglang_storage_sample import validate, SCHEMA


def manifest():
    block = {"id": 0, "offset": 0, "nbytes": 16, "device": "cpu",
             "pinned": True, "region": "full", "source_storage_bytes": 16,
             "sha256": "a"*64}
    view = {"path": "weight", "block": 0, "object": 0, "dtype": "torch.bfloat16",
            "shape": [8], "stride": [1], "byte_offset": 0,
            "kind": "parameter", "requires_grad": False}
    return {"schema": SCHEMA, "blocks": [block], "views": [view],
            "payload_bytes": 16}


class StorageSampleTests(unittest.TestCase):
    def test_shared_views(self):
        m = manifest()
        v = dict(m["views"][0], path="tied")
        m["views"].append(v)
        m["views"].append(dict(v, path="view", object=1, shape=[2],
                               byte_offset=4, kind="tensor"))
        self.assertEqual(validate(m), 16)

    def test_reject_invalid(self):
        for update in (
            {"byte_offset": 1}, {"byte_offset": 2}, {"shape": [2]},
            {"stride": [2]}, {"dtype": "torch.int8"}, {"block": -1},
        ):
            with self.subTest(update=update):
                m = manifest()
                m["views"][0].update(update)
                with self.assertRaises(ValueError):
                    validate(m)

    def test_reject_bad_alias(self):
        m = manifest()
        m["views"].append(dict(m["views"][0], path="other", shape=[2]))
        with self.assertRaises(ValueError):
            validate(m)

    def test_prefix_is_explicit(self):
        m = manifest()
        m["blocks"][0]["source_storage_bytes"] = 1024
        with self.assertRaises(ValueError):
            validate(m)
        m["blocks"][0]["region"] = "prefix"
        self.assertEqual(validate(m), 16)
