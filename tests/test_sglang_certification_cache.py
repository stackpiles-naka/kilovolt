import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

from benchmarks import sglang_certification_cache as c


@unittest.skipUnless(os.name=="posix","Linux host cache contract")
class LocalCertificateTests(unittest.TestCase):
    def test_signature_detects_equal_size_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"payload"
            p.write_bytes(b"abc")
            before=c.signature(p)
            old=p.stat()
            p.write_bytes(b"def")
            os.utime(p,ns=(old.st_atime_ns,old.st_mtime_ns))
            after=c.signature(p)
            self.assertEqual(before["size"],after["size"])
            self.assertEqual(before["mtime_ns"],after["mtime_ns"])
            self.assertNotEqual(before,after)

    def test_cache_requires_identity_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cert.json"
            identity={"input":"known"}
            f={"fingerprint_seconds":1.0}
            a={"audit_seconds":2.0,"layers":[{"seconds":2.0}],
               "ple_certification":{"seconds":3.0}}
            with patch.object(c,"validate_proof"):
                self.assertIsNone(c.read(p,identity))
                c.write(p,identity,f,a,{"entries":[]})
                record=c.read(p,identity)
                got_f,got_a,_=c.reused_proof(record)
                self.assertEqual(got_f["fingerprint_seconds"],0.0)
                self.assertEqual(got_a["ple_certification"]["seconds"],0.0)
                self.assertEqual(record["audit"]["audit_seconds"],2.0)
                with self.assertRaises(ValueError):
                    c.read(p,{"input":"changed"})
                with self.assertRaises(FileExistsError):
                    c.write(p,identity,f,a,{})
                wrapper=json.loads(p.read_text())
                wrapper["record"]["fingerprint"]["fingerprint_seconds"]=100
                p.write_text(json.dumps(wrapper))
                with self.assertRaises(ValueError):
                    c.read(p,identity)

    def test_reject_public_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cert.json"
            p.write_text("{}")
            p.chmod(0o644)
            with self.assertRaises(ValueError):
                c.read(p,{})


@unittest.skipUnless(os.name=="posix","Linux bind mount stat contract")
class ImageStatTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.wide=self.root/"capture"
        self.mtp=self.root/"draft"
        self.roots={"wide":self.wide/"wide-image","mtp":self.mtp/"mtp-image"}
        for role,rel in c.image_specs():
            p=self.roots[role]/rel
            p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            p.write_bytes(b"data")
            p.chmod(0o600)
        self.calls=[]

    def docker(self,*args,**kwargs):
        self.calls.append(args)
        if args[0]=="rm":
            return ""
        self.assertIn("--read-only",args)
        self.assertIn("--cap-drop",args)
        self.assertIn("ALL",args)
        self.assertIn("NVIDIA_VISIBLE_DEVICES=void",args)
        self.assertNotIn("--gpus",args)
        self.assertNotIn("--privileged",args)
        self.assertEqual(args.count("--mount"),2)
        self.assertTrue(all(arg.endswith(",readonly") for arg in args if arg.startswith("type=bind,")))
        # Run the exact production stat helper with local mount stand-ins.
        p=subprocess.run([sys.executable,"-I","-B","-c",args[-4],args[-3],
                          str(self.roots["wide"]),str(self.roots["mtp"])],
                         capture_output=True,text=True,check=True)
        return p.stdout

    def test_root_private_tree_identity(self):
        before=c.image_signatures(self.wide,self.mtp,"pinned-image",self.docker)
        self.assertEqual(len(before),83)
        self.assertEqual(before[0],c.signature(self.roots["wide"]/"index.json"))
        self.assertEqual(before,c.image_signatures(self.wide,self.mtp,"pinned-image",self.docker))
        p=self.roots["wide"]/"layer-00/payload.bin"
        old=p.stat()
        p.write_bytes(b"diff")
        os.utime(p,ns=(old.st_atime_ns,old.st_mtime_ns))
        self.assertNotEqual(before,c.image_signatures(self.wide,self.mtp,"pinned-image",self.docker))
        self.assertEqual(p.stat().st_mode & 0o777,0o600)

    def test_reject_symlink_leaf_and_directory(self):
        p=self.roots["wide"]/"layer-00/payload.bin"
        p.unlink()
        p.symlink_to(self.roots["wide"]/"index.json")
        with self.assertRaises(subprocess.CalledProcessError):
            c.image_signatures(self.wide,self.mtp,"pinned-image",self.docker)
        p.unlink()
        p.write_bytes(b"data")
        d=p.parent
        moved=d.with_name("other")
        d.rename(moved)
        d.symlink_to(moved,target_is_directory=True)
        with self.assertRaises(subprocess.CalledProcessError):
            c.image_signatures(self.wide,self.mtp,"pinned-image",self.docker)

    def test_incomplete_report_fails_closed(self):
        with self.assertRaisesRegex(ValueError,"incomplete image stat"):
            c.image_signatures(self.wide,self.mtp,"pinned-image",
                               lambda *args,**kwargs:c.STAT_PREFIX+"[]")
