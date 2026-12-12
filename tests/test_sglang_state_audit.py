import copy
import hashlib
import unittest

import torch

from benchmarks import sglang_inventory_probe as inv
from benchmarks import sglang_state_audit as audit


class StateAuditTests(unittest.TestCase):
    def test_digest_and_aliases_no_padding(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.p=torch.nn.Parameter(torch.arange(16,dtype=torch.float32).reshape(4,4))
                self.alias=self.p
                self.register_buffer("slice",self.p.detach()[1:3],persistent=True)
                self.register_buffer("transpose",self.p.detach().t(),persistent=False)
                self.derived=self.p.detach()
        model=Model()
        r=audit.build_report(model,inv.collect,"target")
        rows={x["path"]:x for x in r["tensors"]}
        self.assertEqual(rows["p"]["sha256"],hashlib.sha256(
            memoryview(model.p.detach().numpy())).hexdigest())
        self.assertEqual(rows["alias"]["object_alias"],rows["p"]["object_alias"])
        self.assertEqual(rows["slice"]["storage_alias"],rows["p"]["storage_alias"])
        self.assertEqual(rows["slice"]["sha256"],hashlib.sha256(
            memoryview(model.slice.numpy())).hexdigest())
        self.assertEqual(rows["transpose"]["hash_status"],"unsupported")
        self.assertEqual(r["summary"]["unique_storage_bytes_covered"],64)
        self.assertEqual(r["summary"]["staging_bytes"],0)
        same=audit.compare_role(r,r)
        self.assertTrue(same["all_observed_parameter_slots_match"])
        self.assertEqual(len(same["unverified"]),1)
        with torch.no_grad():
            model.p[0,0]+=1
        changed=audit.compare_role(r,audit.build_report(model,inv.collect,"target"))
        self.assertFalse(changed["all_observed_parameter_slots_match"])
        self.assertEqual({x["path"] for x in changed["digest_differences"]},
                         {"p","alias","derived"})

    def test_raw_bytes_with_nonzero_storage_offset(self):
        x=torch.arange(8,dtype=torch.int32)
        v=x[2:5]
        self.assertEqual(audit.extent_sha256(v,None),
                         hashlib.sha256(memoryview(v.numpy())).hexdigest())

    def test_missing_and_metadata_mismatch(self):
        m=torch.nn.Linear(2,2)
        a=audit.build_report(m,inv.collect,"target")
        b=copy.deepcopy(a)
        b["tensors"][0]["storage_offset"]=99
        self.assertFalse(audit.compare_role(a,b)["all_observed_parameter_slots_match"])
        b=copy.deepcopy(a)
        b["tensors"].pop()
        self.assertFalse(audit.compare_role(a,b)["all_observed_parameter_slots_match"])
