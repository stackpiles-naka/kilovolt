import unittest

from benchmarks.sglang_restore_contract import inspect_source


class RestoreContractTests(unittest.TestCase):
    def test_extract_full_definition_and_call(self):
        source = """class DefaultModelLoader:
    def load_model(self):
        self.load_weights_and_postprocess()
    @staticmethod
    def load_weights_and_postprocess():
        post_load_weights()
def post_load_weights():
    pass
"""
        defs, calls = inspect_source("fixture.py", source)
        self.assertEqual({x["name"] for x in defs}, {
            "DefaultModelLoader.load_model",
            "DefaultModelLoader.load_weights_and_postprocess",
            "post_load_weights",
        })
        self.assertIn("@staticmethod", defs[1]["source"])
        self.assertEqual({x["function"] for x in calls}, {
            "load_weights_and_postprocess", "post_load_weights",
        })

    def test_full_ple_class(self):
        defs, _ = inspect_source("fixture.py", "class Qwen4ExpPinnedHostEmbedding:\n    def forward(self):\n        pass\n")
        self.assertEqual(defs[0]["name"], "Qwen4ExpPinnedHostEmbedding")
        self.assertIn("def forward", defs[0]["source"])
