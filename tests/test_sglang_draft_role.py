import unittest

from benchmarks.sglang_draft_role import accepts, plan_for_headers


class Mapper:
    def apply(self, weights):
        for name,t in weights:
            yield name.replace("mapped_draft","mtp"),t


class DraftRoleTests(unittest.TestCase):
    def test_native_predicate(self):
        self.assertTrue(accepts("model.embed_tokens.weight"))
        self.assertTrue(accepts("model.language_model.embed_tokens.weight"))
        self.assertTrue(accepts("mtp.fc_embedding.weight"))
        self.assertFalse(accepts("model.layers.0.mlp.experts.0.weight"))
        self.assertFalse(accepts("mtp.layers.0.rotary_emb.inv_freq"))
        self.assertFalse(accepts("lm_head.weight"))

    def test_exact_role_plan(self):
        h=[{"model.layers.0.weight":20,"model.language_model.embed_tokens.weight":5,
            "mtp.layers.0.experts.0.weight":3,"mtp.fc_hidden.weight":4,
            "mapped_draft.fc_embedding.weight":7,"mtp.rotary_emb.inv_freq":2}]
        omitted,p=plan_for_headers(h,Mapper(),{"mtp.layers.0.experts.0.weight"},3,
                                   checkpoint_keys=6,checkpoint_payload_bytes=41)
        self.assertEqual(omitted,{"model.layers.0.weight","mtp.layers.0.experts.0.weight",
                                  "mtp.rotary_emb.inv_freq"})
        self.assertEqual(p["native_ignored_bytes"],22)
        self.assertEqual(p["retained_bytes"],16)
        self.assertEqual(p["retained_keys"],3)
        self.assertTrue(p["mapper_equivalence"])

    def test_fail_closed(self):
        h=[{"model.embed_tokens.weight":1,"mtp.x":2}]
        class Bad:
            def apply(self,weights):
                for n,t in weights:
                    yield n,t+1
        with self.assertRaises(ValueError):
            plan_for_headers(h,Bad(),set(),0,checkpoint_keys=2,checkpoint_payload_bytes=3)
        with self.assertRaises(ValueError):
            plan_for_headers(h,Mapper(),{"mtp.nonexistent"},2,
                             checkpoint_keys=2,checkpoint_payload_bytes=3)
        with self.assertRaises(ValueError):
            plan_for_headers(h+h,Mapper(),set(),0,checkpoint_keys=4,checkpoint_payload_bytes=6)
