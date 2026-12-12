from pathlib import Path
import tempfile
import unittest

from benchmarks import kv_budget_contract as c


class ContractScanTests(unittest.TestCase):
    def test_split_messages_and_multiline_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"sizing.py").write_text(
                'def size_pool(limit, profiled):\n'
                '    print(f"max_total_tokens={limit} is larger than the "\n'
                '          f"profiled value {profiled}")\n'
                '    print("post-sizing " "multimodal allocations")\n'
                'def get_available_gpu_memory(\n'
                '    device,\n'
                '):\n'
                '    return 1\n',encoding="utf-8")
            r=c.inspect_sources(root,[])
            self.assertEqual(r["status"],"completed")
            self.assertEqual(r["missing_contracts"],[])
            self.assertEqual({n["name"] for n in r["files"][0]["functions"]},
                             {"size_pool","get_available_gpu_memory"})

    def test_partial_result_still_has_host_allocator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"sglang"
            root.mkdir()
            (root/"utils.py").write_text(
                "def get_available_gpu_memory():\n    return 1\n",encoding="utf-8")
            torch=Path(tmp)/"memory.py"
            torch.write_text(
                "def empty_host_cache():\n    pass\n",encoding="utf-8")
            r=c.inspect_sources(root,[torch])
            self.assertEqual(r["status"],"partial")
            self.assertEqual(set(r["missing_contracts"]),{"capacity_clamp","mm_reserve"})
            self.assertEqual(r["host_cache_release_candidates"],["empty_host_cache"])

    def test_late_marker_in_large_method(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/"sizing.py"
            path.write_text("def size_pool():\n"+"    pass\n"*900+
                            '    print("use the profiled value")\n',encoding="utf-8")
            row=c.scan(path,root)["functions"][0]
            self.assertTrue(row["truncated"])
            self.assertTrue(any("use the profiled value" in e["source"]
                                for e in row["excerpts"]))
