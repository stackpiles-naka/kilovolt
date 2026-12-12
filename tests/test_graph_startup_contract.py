import tempfile
import unittest
from pathlib import Path

from benchmarks import graph_startup_contract as g


class GraphContractTests(unittest.TestCase):
    def test_config_fields_and_split_persistence_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"server_args.py").write_text(
                'class Config:\n'
                '    cuda_graph_persistence: str | None = None\n'
                'def setup():\n'
                '    print("cuda graph " "persistence")\n'
                'def init_cuda_graphs():\n'
                '    print("Capture cuda graph begin")\n',encoding="utf-8")
            r=g.inspect_sources({"sglang":root})
            self.assertEqual(r["status"],"completed")
            self.assertTrue(r["coverage"]["graph_persistence"])
            self.assertTrue(r["coverage"]["graph_capture"])
            self.assertIn("cuda_graph_persistence",r["files"][0]["excerpts"][0]["source"])

    def test_cache_environment_and_missing_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"cache.py").write_text(
                'import os\n'
                'def get_cache_dir():\n'
                '    return os.environ.get("TILELANG_CACHE_DIR")\n',encoding="utf-8")
            r=g.inspect_sources({"tilelang":root,"sglang":None})
            self.assertEqual(r["status"],"partial")
            self.assertEqual(r["missing_packages"],["sglang"])
            self.assertEqual(len(r["coverage"]["cache_environment"]),1)
            self.assertEqual(len(r["coverage"]["cache_implementation"]),1)

    def test_excerpt_budget_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"cuda_graph_runner.py").write_text(
                'def init_cuda_graphs():\n    pass\n',encoding="utf-8")
            r=g.inspect_sources({"sglang":root},excerpt_limit=0)
            self.assertEqual(r["status"],"partial")
            self.assertTrue(r["files"][0]["excerpts_omitted_due_to_budget"])
            self.assertEqual(len(r["omitted_excerpts"]),1)

    def test_merge_ranges(self):
        self.assertEqual(g.merge_ranges([(8,10),(1,4),(4,6),(12,14)]),
                         [(1,6),(8,10),(12,14)])
