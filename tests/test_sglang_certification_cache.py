import json
import os
from pathlib import Path
import tempfile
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
