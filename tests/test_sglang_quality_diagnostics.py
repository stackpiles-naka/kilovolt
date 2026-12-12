import unittest
from benchmarks import sglang_quality_diagnostics as q


class QualityDiagnosticsTests(unittest.TestCase):
    def test_top_candidates_and_margin(self):
        result=q.top_rows({"output_top_logprobs":[[[-2.0,10,None],[-1.5,11,None]]]},11)
        self.assertEqual(result["candidates"],[[11,-1.5],[10,-2.0]])
        self.assertEqual(result["margin"],.5)
        self.assertEqual(result["chosen_rank"],1)
        self.assertEqual(q.top_rows({},11)["status"],"unavailable")
        self.assertIsNone(q.top_rows({},11)["margin"])

    def test_numeric_metrics_and_digest(self):
        self.assertEqual(q.numeric_metrics({"spec_accept_length":3.25,"cached_tokens":0,
                        "spec_verify_ct":8,"spec_other":[1],"unrelated":1}),{
                            "spec_accept_length":3.25,"cached_tokens":0,"spec_verify_ct":8})
        self.assertNotEqual(q.digest_ids([1,2]),q.digest_ids([2,1]))
        with self.assertRaises(ValueError):
            q.digest_ids([1,"2"])

    def test_compare_inputs(self):
        a={"input_tokens":[[1,None],[2,-1.0]],"greedy_next_token":7}
        b={"input_tokens":[[1,None],[2,-1.5]],"greedy_next_token":8}
        self.assertEqual(q.compare_inputs(a,b),{"scored_tokens":1,"mean_abs_delta":.5,
                        "max_abs_delta":.5,"greedy_equal":False})
        b["input_tokens"][1][0]=3
        with self.assertRaises(ValueError):
            q.compare_inputs(a,b)
