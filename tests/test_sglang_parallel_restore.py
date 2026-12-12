import hashlib
import mmap
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import sys

from benchmarks import io_profile as io, sglang_parallel_restore as p


@unittest.skipUnless(os.name=="posix" and hasattr(os,"preadv"),"Linux extent I/O")
class ParallelRestoreReaderTests(unittest.TestCase):
    def fixture(self,tmp):
        path=Path(tmp)/"payload.bin"
        data=bytes(range(256))*1024
        path.write_bytes(data)
        extents=[io.Extent(17,65536,hashlib.sha256(data[17:65553]).hexdigest()),
                 io.Extent(131072,8195,hashlib.sha256(data[131072:139267]).hexdigest())]
        return path,data,extents

    def transfer(self,path,es,mode):
        dest=[bytearray(e.size) for e in es]
        def consume(i,offset,part):
            dest[i][offset:offset+len(part)]=part
        with mmap.mmap(-1,p.CHUNK) as mm,memoryview(mm) as mv:
            rows,_=p.transfer_file(path,es,mv,consume,mode=mode)
        return dest,p.totals(rows)

    def test_exact_destination_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,data,es=self.fixture(tmp)
            dest,stats=self.transfer(path,es,"buffered")
            self.assertEqual(dest,[data[e.offset:e.offset+e.size] for e in es])
            self.assertEqual(stats["bytes"],73731)
            self.assertEqual(stats["checksums"],2)
            with self.assertRaisesRegex(ValueError,"SHA256"):
                self.transfer(path,[io.Extent(es[0].offset,es[0].size,"0"*64)],"buffered")

    def test_direct_mixed_edges(self):
        if not hasattr(os,"O_DIRECT"):
            self.skipTest("O_DIRECT unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            path,data,es=self.fixture(tmp)
            try:
                dest,stats=self.transfer(path,es,"direct")
            except io.DirectUnavailable as exc:
                self.skipTest(str(exc))
            except OSError as exc:
                if exc.errno in io.DIRECT_ERRNOS:
                    self.skipTest(str(exc))
                raise
            self.assertEqual(dest,[data[e.offset:e.offset+e.size] for e in es])
            expected=sum(n for e in es for _,n,d in io.chunks(e,p.CHUNK,p.ALIGNMENT,True) if d)
            self.assertGreater(expected,0)
            self.assertEqual(stats["direct_bytes"],expected)
            self.assertEqual(stats["buffered_bytes"],stats["bytes"]-expected)


class StageAllocationTests(unittest.TestCase):
    def test_shared_aligned_request(self):
        # Test the real factory's allocation size and alignment/slice
        # contract without importing CUDA or torch in the CPU-only CI.
        torch=MagicMock()
        backing=torch.empty.return_value
        backing.data_ptr.return_value=p.ALIGNMENT+17
        stage=backing.__getitem__.return_value
        stage.is_pinned.return_value=True
        stage.data_ptr.return_value=2*p.ALIGNMENT
        stage.numel.return_value=p.CHUNK
        with patch.dict(sys.modules,{"torch":torch}):
            self.assertIs(p.allocate_gpu_stage(),stage)
        torch.empty.assert_called_once_with(p.CHUNK+p.ALIGNMENT-1,
                                           dtype=torch.uint8,device="cpu",pin_memory=True)
        backing.__getitem__.assert_called_once_with(
            slice(p.ALIGNMENT-17,p.ALIGNMENT-17+p.CHUNK))
