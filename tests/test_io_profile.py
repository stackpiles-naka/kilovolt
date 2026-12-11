import hashlib
import os
from pathlib import Path
import tempfile
import unittest

from benchmarks.io_profile import (Extent,chunks,page_intervals,scan_file,
                                   file_signature,validate_extents)


class ExtentPlanTests(unittest.TestCase):
    def test_partition_preserves_exact_bytes(self):
        for start,size in ((0,16384),(17,16384),(17,100),(4096,12345),(8191,8193)):
            e=Extent(start,size,"0"*64)
            for direct in (False,True):
                rows=list(chunks(e,8192,4096,direct))
                self.assertEqual(sum(n for _,n,_ in rows),size)
                self.assertEqual(rows[0][0],start)
                end=start
                for offset,n,use_direct in rows:
                    self.assertEqual(offset,end)
                    self.assertGreater(n,0)
                    if use_direct:
                        self.assertEqual(offset%4096,0)
                        self.assertEqual(n%4096,0)
                    end+=n
                self.assertEqual(end,start+size)

    def test_page_intersection_dedup(self):
        es=[Extent(1,4095,"0"*64),Extent(4096,7,"0"*64),
            Extent(8190,3,"0"*64)]
        self.assertEqual(page_intervals(es,4096),[(0,3)])

    def test_reject_overlap(self):
        with self.assertRaises(ValueError):
            validate_extents([Extent(0,10,"0"*64),Extent(9,3,"0"*64)],20)


@unittest.skipUnless(hasattr(os,"preadv") and os.name=="posix","Linux preadv contract")
class ReaderTests(unittest.TestCase):
    def test_exact_selected_extents_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"payload"
            data=bytes(range(256))*512
            p.write_bytes(data)
            es=[Extent(17,2000,hashlib.sha256(data[17:2017]).hexdigest()),
                Extent(65535,65536,hashlib.sha256(data[65535:131071]).hexdigest())]
            sig=file_signature(p)
            result=scan_file(p,es,sig,"buffered")
            self.assertEqual(result["bytes"],67536)
            self.assertEqual(result["checksums"],2)
            self.assertEqual(result["direct_bytes"],0)
            with self.assertRaisesRegex(ValueError,"SHA256"):
                scan_file(p,[Extent(17,2000,"0"*64)],sig,"buffered")
            p.write_bytes(data[::-1])
            with self.assertRaisesRegex(ValueError,"changed"):
                scan_file(p,es,sig,"buffered")
