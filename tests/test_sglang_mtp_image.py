import unittest

from benchmarks.sglang_mtp_image import SOURCE_KEYS, TOTAL_BYTES, source_names
from benchmarks.sglang_wide_fast import patch_weight_utils


class MtpPlanTests(unittest.TestCase):
    def test_exact_expert_subset(self):
        names=source_names()
        self.assertEqual(len(names),SOURCE_KEYS)
        self.assertEqual(TOTAL_BYTES,805502976)
        self.assertTrue(all(n.startswith("mtp.layers.0.mlp.experts.") for n in names))
        self.assertIn("mtp.layers.0.mlp.experts.255.up_proj.weight_scale_inv",names)
        self.assertFalse(any("embed_tokens" in n or "lm_head" in n for n in names))

    def test_role_scoped_native_patch(self):
        source='''def buffered_multi_thread_safetensors_weights_iterator(hf_weights_files, disable_mmap=False):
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
        result=patch_weight_utils(source)
        compile(result,"<fixture>","exec")
        self.assertIn("_KILOVOLT_DRAFT_LOAD.get() is True",result)
        self.assertIn("KILOVOLT_MTP_MODE",result)
        self.assertIn("['make_draft_filter']",result)
        self.assertIn("['make_filter']",result)
