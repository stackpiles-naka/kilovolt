import hashlib
import io
import unittest
from benchmarks import sglang_residual_image as r


class ResidualImageTests(unittest.TestCase):
    def test_source_mapping_and_candidate_partition(self):
        def row(path,alias=None):
            return {"path":path,"kind":"parameter","dtype":"torch.bfloat16",
                    "device":"cuda:0","contiguous":True,"storage_offset":0,
                    "logical_bytes":8,"storage_nbytes":8,"hash_status":"hashed",
                    "storage_alias":alias or path,"shape":[2,2],"stride":[2,1],
                    "sha256":"a"*64,"requires_grad":False}
        paths=["model.layers.3.o_proj.weight","model.layers.3.q_norm.weight",
               "visual.blocks.0.attn.qkv_proj.weight"]
        reference={"tensors":[row(p) for p in paths],
                   "modules":[{"path":p.rsplit(".",1)[0],"type":r.GEMMA_TYPE if "q_norm" in p else "test.Linear"}
                              for p in paths]}
        keys=["model.language_model.layers.3.self_attn.o_proj.weight",
              "model.language_model.layers.3.self_attn.q_norm.weight",
              "model.visual.blocks.0.attn.qkv.weight","mtp.layers.0.x",
              "model.language_model.layers.3.self_attn.q_proj.weight"]
        plan={"entries":[{"key":k,"bytes":8,"shard":"s"} for k in keys]}
        c,i,n=r.classify(plan,reference)
        self.assertEqual(set(c),{keys[0],keys[2]})
        self.assertEqual([x["key"] for x in i],[keys[3]])
        self.assertEqual({x["key"] for x in n},{keys[1],keys[4]})

    def test_source_extent_proof(self):
        src=io.BytesIO(b"prefixDATAtrailer")
        out=io.BytesIO()
        self.assertTrue(r.extent_copy(src,out,6,4,hashlib.sha256(b"DATA").hexdigest()))
        self.assertEqual(out.getvalue(),b"DATA")
        self.assertFalse(r.extent_copy(src,io.BytesIO(),6,4,"0"*64))
        with self.assertRaisesRegex(ValueError,"truncated"):
            r.extent_copy(src,io.BytesIO(),6,100,"0"*64)

    def test_duplicate_candidate_destination_fails(self):
        path="model.layers.3.o_proj.weight"
        ref={"tensors":[{"path":path,"kind":"parameter","dtype":"torch.bfloat16",
                        "device":"cuda:0","contiguous":True,"storage_offset":0,
                        "logical_bytes":2,"storage_nbytes":2,"hash_status":"hashed",
                        "storage_alias":path,"shape":[1],"stride":[1],"sha256":"a"*64,
                        "requires_grad":False}],
             "modules":[{"path":path.rsplit(".",1)[0],"type":"test.Linear"}]}
        plan={"entries":[{"key":k,"bytes":2,"shard":"s"} for k in
              (path,"model.language_model.layers.3.self_attn.o_proj.weight")]}
        with self.assertRaisesRegex(ValueError,"duplicate residual destination"):
            r.classify(plan,ref)


    def test_qualified_live_proof_rejects_wrong_pack_or_group(self):
        groups=[[{"path":f"p{i}","bytes":r.CANDIDATE_BYTES//4,"sha256":"a"*64}]
                for i in range(4)]
        m={"selected_keys":r.CANDIDATE_KEYS,"selected_bytes":r.CANDIDATE_BYTES,
           "remaining_keys":154,"remaining_bytes":545275162,"rejected":[],"groups":groups}
        sha=r.QUALIFIED_MANIFEST_SHA
        r.qualified(m,sha)
        with self.assertRaisesRegex(ValueError,"exact audited"):
            r.qualified(m,"0"*64)
        result={"status":"verified","manifest_sha256":sha,"workers":4,
                "staging_bytes":4*16777216,"verified_bytes":r.CANDIDATE_BYTES,
                "checksums":r.CANDIDATE_KEYS,"groups":[
                    {"checksums":len(g),"verified_bytes":sum(x["bytes"] for x in g),
                     "proof_sha256":r.group_proof(g)} for g in groups]}
        r.validate_selected(result,m,sha)
        result["groups"][0]["proof_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"group proof differs"):
            r.validate_selected(result,m,sha)
