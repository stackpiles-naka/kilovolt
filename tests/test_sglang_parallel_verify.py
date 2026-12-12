import hashlib
import unittest
from benchmarks import sglang_parallel_verify as v


class VerifyRegionTests(unittest.TestCase):
    def test_exact_regions(self):
        data=[bytearray(bytes([i])*8193) for i in range(11)]
        jobs=[(memoryview(x),hashlib.sha256(x).hexdigest()) for x in data]
        result=v.verify_regions(jobs)
        self.assertEqual([r["sha256"] for r in result],[sha for _,sha in jobs])
        self.assertEqual(sum(r["verified_bytes"] for r in result),sum(map(len,data)))
        self.assertEqual([bytes(x) for x in data],[bytes([i])*8193 for i in range(11)])

    def test_changed_byte_is_rejected(self):
        data=bytearray(b"abcdef")
        sha=hashlib.sha256(data).hexdigest()
        data[4]=0
        with self.assertRaisesRegex(ValueError,"live logical bytes differ"):
            v.verify_regions([(data,sha)])

    def test_noncontiguous_rejected(self):
        with self.assertRaisesRegex(ValueError,"noncontiguous"):
            v.verify_region(memoryview(b"abcdef")[::2],"0"*64)
