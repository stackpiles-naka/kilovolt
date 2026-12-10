"""Experiment 003: instrumented serial and verified double-buffered restore."""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kilovolt import image


def overlapped(skeleton, load):
    """Run independent load in a worker; always join before returning/raising."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kilovolt-io") as pool:
        future = pool.submit(load)
        model = skeleton()
        return model, future.result()


def load_blocks(directory, manifest, device, chunk_size, stages, *, pipeline=False, metrics=None):
    """Same isolated storage blocks as v0; optional event-guarded pinned DMA.

    Every block is SHA-256 verified before binding. All copies are completed
    even on error, before releasing buffers or returning storage. The measured
    CPU read/hash/enqueue/wait intervals are not GPU DMA execution times.
    """
    import torch
    image.require(image.integer(chunk_size, 1, 512*1024**2), "invalid chunk size")
    device = torch.device(device)
    cuda = device.type == "cuda"
    count = 2 if pipeline else 1
    stats = {"pipeline": pipeline, "cuda_async_stream": bool(pipeline and cuda),
             "buffer_count": count, "staging_bytes": 0, "pinned_host_bytes": 0,
             "bytes_read": 0, "bytes_hashed": 0, "bytes_h2d": 0,
             "bytes_cpu_copy": 0, "chunks": 0, "block_checksums_verified": 0,
             "file_open_seek_s": 0.0, "file_read_s": 0.0, "sha256_s": 0.0,
             "copy_submit_s": 0.0, "copy_wait_s": 0.0, "read_hash_copy_wall_s": None}
    if metrics is not None:
        metrics.update(stats)
        stats = metrics

    def timed(key, fn, *args):
        start = time.perf_counter()
        try:
            return fn(*args)
        finally:
            stats[key] += time.perf_counter() - start

    with stages.stage("image_allocate_blocks"):
        blocks = [torch.empty(b["nbytes"], dtype=torch.uint8,
                              device=device if b["device_kind"] == "cuda" else "cpu")
                  for b in manifest["blocks"]]
        size = min(chunk_size, manifest["payload_bytes"])
        hosts = [torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=cuda)
                 for _ in range(count)]
        views = [memoryview(h.numpy()).cast("B") for h in hosts]
        stats["staging_bytes"] = count * size
        stats["pinned_host_bytes"] = count * size if cuda else 0
        stream = None
        events = []
        if cuda:
            torch.cuda.synchronize(device)
            if pipeline:
                stream = torch.cuda.Stream(device=device)
                events = [torch.cuda.Event() for _ in range(count)]
                # The device allocations are created before the copy stream.
                stream.wait_stream(torch.cuda.current_stream(device))
        pending = [False] * count

    def wait_slot(slot):
        if pending[slot]:
            timed("copy_wait_s", events[slot].synchronize)
            pending[slot] = False

    def copy_chunk(slot, dst, off, n):
        if stream is not None and dst.is_cuda:
            with torch.cuda.stream(stream):
                dst[off:off+n].copy_(hosts[slot][:n], non_blocking=True)
                events[slot].record(stream)
            pending[slot] = True
        else:
            dst[off:off+n].copy_(hosts[slot][:n], non_blocking=dst.is_cuda)

    started = time.perf_counter()
    with stages.stage("image_read_hash_copy"):
        try:
            f = timed("file_open_seek_s", (Path(directory)/"payload.bin").open, "rb", 0)
            with f, torch.no_grad():
                slot = 0
                for b,dst in zip(manifest["blocks"], blocks):
                    timed("file_open_seek_s", f.seek, b["offset"])
                    h = hashlib.sha256()
                    for off,n in image.chunks(b["nbytes"], size):
                        # DMA must finish before CPU overwrites this slot.
                        wait_slot(slot)
                        view = views[slot][:n]
                        timed("file_read_s", image.read_exact, f, view)
                        stats["bytes_read"] += n
                        timed("sha256_s", h.update, view)
                        stats["bytes_hashed"] += n
                        timed("copy_submit_s", copy_chunk, slot, dst, off, n)
                        stats["chunks"] += 1
                        if dst.is_cuda:
                            stats["bytes_h2d"] += n
                            if stream is None:
                                timed("copy_wait_s", torch.cuda.synchronize, device)
                        else:
                            stats["bytes_cpu_copy"] += n
                        slot = (slot + 1) % count
                    digest = timed("sha256_s", h.hexdigest)
                    image.require(digest == b["sha256"], "block checksum mismatch")
                    stats["block_checksums_verified"] += 1
        finally:
            # Also drain on exceptions: an enqueue can fail after DMA submission
            # but before recording its completion event.
            try:
                if stream is not None:
                    timed("copy_wait_s", stream.synchronize)
                elif cuda:
                    timed("copy_wait_s", torch.cuda.synchronize, device)
            finally:
                stats["read_hash_copy_wall_s"] = time.perf_counter() - started
    return blocks
