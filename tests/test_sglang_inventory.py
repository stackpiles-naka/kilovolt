import unittest

from benchmarks.sglang_inventory import patch_loader, patch_runner
from benchmarks.sglang_inventory_probe import collect

try:
    import torch
except ImportError:
    torch = None


class OverlayTests(unittest.TestCase):
    def test_loader_anchor(self):
        source = "def f():\n    weight_loader_disable_mmap = get_model().weight_loader_disable_mmap\n"
        result = patch_loader(source)
        compile(result, "<loader>", "exec")
        self.assertIn("and not _role", result)
        with self.assertRaises(ValueError):
            patch_loader("pass\n")

    def test_runner_anchor(self):
        source = "class ModelRunner:\n    def load_model(self):\n        pass\n"
        result = patch_runner(source)
        compile(result, "<runner>", "exec")
        self.assertIn("@_kilovolt_inventory_scope", result)


@unittest.skipIf(torch is None, "PyTorch unavailable")
class InventoryTests(unittest.TestCase):
    def test_aliases_views_and_unregistered_tensor(self):
        module = torch.nn.Module()
        weight = torch.nn.Parameter(torch.arange(8.0), requires_grad=False)
        module.register_parameter("weight", weight)
        module.register_parameter("tied", weight)
        module.register_buffer("view", weight.detach()[2:5], persistent=False)
        module.extra = {"scale": torch.ones(2)}
        module.child = torch.nn.Module()
        module.child_alias = module.child
        result = collect(module)
        entries = {x["path"]: x for x in result["tensors"]}
        self.assertEqual(entries["weight"]["object_id"], entries["tied"]["object_id"])
        self.assertEqual(entries["weight"]["storage_id"], entries["view"]["storage_id"])
        self.assertFalse(entries["view"]["persistent"])
        self.assertEqual(entries["view"]["storage_offset"], 2)
        self.assertIn('extra["scale"]', entries)
        self.assertEqual(result["summary"]["unique_storages"], 2)
        self.assertEqual(result["summary"]["module_alias_count"], 1)
        self.assertEqual(result["summary"]["storage_bytes_by_device"]["cpu"], 40)

    def test_partial_storage_and_opaque_cycle(self):
        module = torch.nn.Module()
        module.register_buffer("partial", torch.empty(10)[2:4])
        module.loop = []
        module.loop.append(module.loop)
        result = collect(module)
        self.assertEqual(result["storages"][0]["observed_contiguous_bytes"], 8)
        self.assertEqual(result["summary"]["storage_with_uncovered_bytes"], 1)
        self.assertTrue(any("cycle" in x["reason"] for x in result["opaque_counts"]))

    def test_budget_fails_closed(self):
        with self.assertRaises(RuntimeError):
            collect(torch.nn.Module(), max_nodes=1)
