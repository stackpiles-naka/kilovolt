import copy
import hashlib
import unittest

from benchmarks import sglang_serving_compare as c


class CompareTests(unittest.TestCase):
    def test_input_scores(self):
        self.assertEqual(c.score_rows([[None,11,None],[-.5,12,"x"]],2),
                         [[11,None],[12,-.5]])
        for rows in ([[None,11,None],[None,12,"x"]],[[None,11]],[[None,11], [float("nan"),12]]):
            with self.assertRaises(RuntimeError):
                c.score_rows(rows,2)

    def test_fixed_alignment_and_numeric_deltas(self):
        a=[{"prompt_sha256":"same","input_tokens":[[1,None],[2,-.2],[3,-1.0]],
            "greedy_next_token":4}]
        b=copy.deepcopy(a)
        b[0]["input_tokens"][2][1]=-1.5
        b[0]["greedy_next_token"]=5
        r=c.compare_probes(a,b)
        self.assertEqual(r["scored_tokens"],2)
        self.assertEqual(r["mean_abs_logprob_delta"],.25)
        self.assertEqual(r["max_abs_logprob_delta"],.5)
        self.assertEqual(r["exact_greedy_next_token_matches"],0)
        b[0]["input_tokens"][1][0]=8
        with self.assertRaisesRegex(RuntimeError,"alignment"):
            c.compare_probes(a,b)

    def test_capacity_strict(self):
        info={"max_total_num_tokens":c.CAPACITY,
              "max_running_requests":c.SLOTS,"context_length":c.CONTEXT,
              "kv_cache_dtype":"fp4_e4m3_block16"}
        c.check_info(info)
        info["max_total_num_tokens"]-=64
        with self.assertRaisesRegex(RuntimeError,"max_total_num_tokens"):
            c.check_info(info)

    def test_batch_validation(self):
        row={"concurrency":1,"trial":0,"repetitions":64,"requests":[
             {"prompt_tokens":42,"completion_tokens":256,"seconds":4.0}],
             "wall_seconds":5.0,"output_tokens_per_second":51.2}
        c.validate_batch(row,1,0,64,256)
        row["requests"][0]["completion_tokens"]=255
        with self.assertRaises(RuntimeError):
            c.validate_batch(row,1,0,64,256)
