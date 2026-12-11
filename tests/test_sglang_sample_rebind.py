import unittest

from benchmarks.sglang_sample_rebind import (
    filtered_weights, source_names, patch_loader, canonical_digest,
)


class FakeTensor:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n

    def element_size(self):
        return 2


class SampleRebindTests(unittest.TestCase):
    def test_omission_plan(self):
        self.assertEqual(len(source_names()), 1543)
        self.assertTrue(all("layers.0." in name for name in source_names()))
        self.assertFalse(any("ple" in name or "mtp" in name for name in source_names()))

    def test_filter_preserves_other_weights(self):
        completed = []
        a, b = FakeTensor(4), FakeTensor(8)
        weights = [("model.language_model.layers.0.test", a), ("other", b)]
        got = list(filtered_weights(weights, expected={"model.layers.0.test"},
                                    expected_bytes=8, finished=completed.append))
        self.assertEqual(got, [("other", b)])
        self.assertEqual(completed, [{"omitted_keys": 1, "omitted_checkpoint_bytes": 8}])

    def test_filter_rejects_missing_duplicate_wrong_size(self):
        for weights, expected_bytes in (
            ([], 8), ([("x", FakeTensor(4)), ("x", FakeTensor(4))], 8),
            ([("x", FakeTensor(4))], 10),
        ):
            with self.subTest(weights=weights):
                with self.assertRaises(ValueError):
                    list(filtered_weights(weights, expected={"x"}, expected_bytes=expected_bytes,
                                          finished=lambda x: self.fail("invalid plan completed")))

    def test_patch_preserves_native_calls(self):
        source = ("class DefaultModelLoader:\n"
                  "    @staticmethod\n"
                  "    def load_weights_and_postprocess(model, weights, target_device):\n"
                  "        DefaultModelLoader.load_weights_only(model, weights, target_device)\n"
                  "        DefaultModelLoader.postprocess_weights(model, target_device)\n")
        result = patch_loader(source)
        compile(result, "<loader>", "exec")
        self.assertIn("prepare_target", result)
        self.assertEqual(result.count("DefaultModelLoader.load_weights_only("), 1)
        self.assertEqual(result.count("DefaultModelLoader.postprocess_weights("), 1)
        with self.assertRaises(ValueError):
            patch_loader("pass\n")
        self.assertEqual(canonical_digest({"b": 1, "a": 2}), canonical_digest({"a": 2, "b": 1}))
