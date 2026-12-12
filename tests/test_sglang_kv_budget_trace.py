"""CPU regressions for exact-source patch and native return observation."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import sglang_kv_budget_trace as v

SOURCE = """
from types import SimpleNamespace
def get_available_gpu_memory():
    free_gpu_memory=64 * (1 << 30)
    return free_gpu_memory/(1 << 30)

class KVCacheConfigurator:
    is_draft_worker=False
    def _profile_available_bytes(self, pre_model_load_memory):
        available=get_available_gpu_memory()
        return int((available-pre_model_load_memory*.125)*(1 << 30))
    def _apply_token_constraints(self, token_capacity):
        return min(token_capacity, 5799936)
    def config_from_budget(self, available_bytes):
        tokens=self._apply_token_constraints(available_bytes//4096)
        return SimpleNamespace(max_total_num_tokens=tokens)
    def _resolve_memory_pool_config(self, pre_model_load_memory):
        available_bytes=self._profile_available_bytes(pre_model_load_memory)
        return self.config_from_budget(available_bytes)
"""
FILENAME="/native/sglang/srt/mem_cache/kv_cache_configurator.py"


class TraceTests(unittest.TestCase):
    def native(self):
        scope={}
        exec(compile(SOURCE,FILENAME,"exec"),scope)
        return scope["KVCacheConfigurator"]()

    def test_patch_only_decorates_one_native_method(self):
        result=v.patch_configurator(SOURCE)
        self.assertEqual(result.count("    @_kilovolt_kv_budget_trace\n"),1)
        self.assertIn(SOURCE[ SOURCE.index("        available_bytes=self._profile"): ],result)
        self.assertTrue(v.REQUIRED <= {n["name"] for n in v.source_notes(SOURCE,v.CONFIG)})

    def test_observe_preserves_result_and_captures_native_locals(self):
        cfg=self.native()
        actual=cfg._resolve_memory_pool_config(112)
        out=io.StringIO()
        snap={"integrated":True,"cuda_allocated_bytes":123}
        with patch.dict(os.environ,{"KILOVOLT_KV_BUDGET_TRACE":"observe"}),\
             patch.object(v,"snapshot",return_value=snap),\
             patch.object(v,"reclaim_idle") as reclaim,\
             contextlib.redirect_stdout(out):
            result=v.trace_scope(type(cfg)._resolve_memory_pool_config,cfg,112)
        reclaim.assert_not_called()
        self.assertEqual(result.max_total_num_tokens,actual.max_total_num_tokens)
        self.assertIsNone(sys.gettrace())
        row,=v.collect(out.getvalue())
        profile,=[e for e in row["events"] if e["name"]=="_profile_available_bytes"]
        self.assertEqual(profile["entry"]["pre_model_load_memory"],112)
        self.assertEqual(profile["locals"]["available"],64)
        self.assertEqual(profile["result"],50*(1<<30))
        clamp,=[e for e in row["events"] if e["name"]=="_apply_token_constraints"]
        self.assertGreater(clamp["entry"]["token_capacity"],5799936)
        self.assertEqual(clamp["result"],5799936)
        self.assertEqual(row["result"]["max_total_num_tokens"],5799936)
        # Fixture defines get_available_gpu_memory in the same guarded file;
        # the real native implementation is in utils/device.py.
        v.validate([row],"observe")

    def test_reclaim_does_not_override_native_capacity(self):
        cfg=self.native()
        out=io.StringIO()
        snap={"integrated":True,"cuda_allocated_bytes":123}
        with patch.dict(os.environ,{"KILOVOLT_KV_BUDGET_TRACE":"reclaim"}),\
             patch.object(v,"snapshot",return_value=snap),\
             patch.object(v,"reclaim_idle",return_value={"malloc_trim_result":1}) as reclaim,\
             contextlib.redirect_stdout(out):
            result=v.trace_scope(type(cfg)._resolve_memory_pool_config,cfg,480)
        reclaim.assert_called_once_with()
        self.assertEqual(result.max_total_num_tokens,4*(1<<30)//4096)
        v.validate(v.collect(out.getvalue()),"reclaim")

    def test_trace_cleanup_on_native_failure(self):
        cfg=self.native()
        def fail(*args):
            raise ValueError("native failure")
        out=io.StringIO()
        with patch.dict(os.environ,{"KILOVOLT_KV_BUDGET_TRACE":"observe"}),\
             patch.object(v,"snapshot",return_value={"cuda_allocated_bytes":123}),\
             contextlib.redirect_stdout(out):
            with self.assertRaisesRegex(ValueError,"native failure"):
                v.trace_scope(fail,cfg)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(v.collect(out.getvalue())[0]["status"],"failed")
