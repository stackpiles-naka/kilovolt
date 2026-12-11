import hashlib
import unittest

from benchmarks.sglang_ple_direct import row_plan, byte_memory


class PleRowPlanTests(unittest.TestCase):
    def test_exact_layout(self):
        self.assertEqual(row_plan([{"index":i,"rows":4} for i in range(3)],12,3),
                         [(0,4),(4,4),(8,4)])

    def test_last_source_padding(self):
        self.assertEqual(row_plan([{"index":i,"rows":4} for i in range(3)],10,3),
                         [(0,4),(4,4),(8,2)])

    def test_reject_missing_or_overlapping_rows(self):
        for entries,n,split in (
            ([{"index":0,"rows":3},{"index":1,"rows":4}],8,2),
            ([{"index":0,"rows":5},{"index":1,"rows":4}],8,2),
            ([{"index":1,"rows":4},{"index":0,"rows":4}],8,2),
            ([{"index":0,"rows":4}],8,2),
        ):
            with self.subTest(entries=entries),self.assertRaises(ValueError):
                row_plan(entries,n,split)


try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch unavailable")
class PleNativeViewTests(unittest.TestCase):
    def test_direct_write_and_exact_native_self_copy(self):
        t=torch.zeros((4,128),dtype=torch.uint8).view(torch.float8_e4m3fn)
        p=torch.nn.Parameter(t,requires_grad=False)
        pointer=p.data_ptr()
        view=byte_memory(p,1,2)
        payload=bytes(range(256))
        view[:]=payload
        with torch.no_grad():
            # Exact same address/shape, like audited native PLE copy_.
            p.data[1:3].copy_(p.detach()[1:3].to(device=p.device,dtype=p.dtype))
        self.assertEqual(p.data_ptr(),pointer)
        self.assertEqual(hashlib.sha256(view).digest(),hashlib.sha256(payload).digest())
        self.assertEqual(bytes(byte_memory(p,0,1)),bytes(128))
        self.assertEqual(bytes(byte_memory(p,3,1)),bytes(128))
