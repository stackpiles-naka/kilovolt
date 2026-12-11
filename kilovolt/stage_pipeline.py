"""Experiment 004: bounded reader -> ordered SHA-256 workers -> DMA consumer."""
from __future__ import annotations

import hashlib
import queue
import threading
import time
from pathlib import Path

from kilovolt import image


class _Cancelled(Exception):
    pass


def load_blocks(directory, manifest, device, chunk_size, stages, *,
                hash_workers=2, slots=4, metrics=None, destination_blocks=None):
    """Restore original storage blocks, with no change to the v0 format.

    The reader owns each slot until it publishes a chunk; one hash worker
    owns it until its SHA-256 update is complete; the consumer returns it
    only after the copy completes. Per-block FIFO preserves original digests.
    Earlier chunks may be copied before the final block digest is checked,
    but no tensors are bound or exposed unless all checks and copies pass.
    """
    import torch
    image.require(image.integer(chunk_size, 1, 512*1024**2), "invalid chunk size")
    image.require(type(hash_workers) is int and 1 <= hash_workers <= 8,
                  "invalid hash worker count")
    image.require(type(slots) is int and 2 <= slots <= 8, "invalid staging slot count")
    image.require(slots*chunk_size <= 512*1024**2, "staging budget exceeds 512 MiB")
    device = torch.device(device)
    cuda = device.type == "cuda"
    specs = manifest["blocks"]
    size = min(chunk_size, manifest["payload_bytes"])
    expected_chunks = sum((b["nbytes"]+size-1)//size for b in specs)
    expected_bytes = sum(b["nbytes"] for b in specs)
    stats = {
        "pipeline": True, "cuda_async_stream": cuda,
        "buffer_count": slots, "hash_workers": hash_workers,
        "staging_bytes": 0, "pinned_host_bytes": 0,
        "bytes_read": 0, "bytes_hashed": 0, "bytes_h2d": 0, "bytes_cpu_copy": 0,
        "chunks": 0, "block_checksums_verified": 0,
        "file_open_seek_s": 0.0, "file_read_s": 0.0, "sha256_s": 0.0,
        "copy_submit_s": 0.0, "copy_wait_s": 0.0,
        "reader_slot_wait_s": 0.0, "consumer_ready_wait_s": 0.0,
        "hash_queue_wait_s": 0.0, "hash_worker_max_active_s": 0.0,
        "read_hash_copy_wall_s": None,
    }
    if metrics is not None:
        metrics.update(stats)
        stats = metrics

    def timed(target, key, fn, *args):
        start = time.perf_counter()
        try:
            return fn(*args)
        finally:
            target[key] += time.perf_counter()-start

    with stages.stage("image_allocate_blocks"):
        if destination_blocks is None:
            blocks = [torch.empty(b["nbytes"], dtype=torch.uint8,
                                  device=device if b["device_kind"] == "cuda" else "cpu")
                      for b in specs]
        else:
            # Engine-native destinations are private to an unready model.
            # On any failure the caller must discard it, not serve partial data.
            blocks = list(destination_blocks)
            image.require(len(blocks) == len(specs), "destination count mismatch")
            identities = set()
            for block, spec in zip(blocks, specs, strict=True):
                expected_device = device if spec["device_kind"] == "cuda" else torch.device("cpu")
                image.require(isinstance(block, torch.Tensor) and block.dtype == torch.uint8
                              and block.device == expected_device and block.ndim == 1
                              and block.is_contiguous() and block.storage_offset() == 0
                              and block.numel() == spec["nbytes"]
                              and block.untyped_storage().nbytes() == spec["nbytes"],
                              "destination storage descriptor mismatch")
                identity = (str(block.device), block.untyped_storage()._cdata)
                image.require(identity not in identities, "aliased destination blocks")
                identities.add(identity)
        hosts = [torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=cuda)
                 for _ in range(slots)]
        views = [memoryview(h.numpy()).cast("B") for h in hosts]
        stats["staging_bytes"] = slots*size
        stats["pinned_host_bytes"] = slots*size if cuda else 0
        stream = event = None
        if cuda:
            torch.cuda.synchronize(device)
            stream = torch.cuda.Stream(device=device)
            event = torch.cuda.Event()
            stream.wait_stream(torch.cuda.current_stream(device))

    # A finite set of free slots bounds useful queued work across all queues.
    free = queue.Queue()
    jobs = [queue.Queue() for _ in range(hash_workers)]
    ready = queue.Queue()
    errors = queue.Queue()
    stop = threading.Event()
    sentinel = object()
    for slot in range(slots):
        free.put(slot)
    reader_stats = {"bytes_read": 0, "file_read_s": 0.0,
                    "file_open_seek_s": 0.0, "reader_slot_wait_s": 0.0}
    hash_stats = [{"bytes_hashed": 0, "sha256_s": 0.0,
                   "block_checksums_verified": 0, "hash_queue_wait_s": 0.0}
                  for _ in jobs]

    def take(q):
        while not stop.is_set():
            try:
                item = q.get(timeout=0.025)
            except queue.Empty:
                continue
            if stop.is_set():
                raise _Cancelled()
            return item
        raise _Cancelled()

    def fail(exc):
        errors.put(exc)
        stop.set()

    def guard(fn, *args):
        try:
            fn(*args)
        except _Cancelled:
            pass
        except BaseException as exc:
            fail(exc)

    def reader():
        try:
            f = timed(reader_stats, "file_open_seek_s",
                      (Path(directory)/"payload.bin").open, "rb", 0)
            with f:
                for i, spec in enumerate(specs):
                    timed(reader_stats, "file_open_seek_s", f.seek, spec["offset"])
                    for off,n in image.chunks(spec["nbytes"], size):
                        slot = timed(reader_stats, "reader_slot_wait_s", take, free)
                        timed(reader_stats, "file_read_s", image.read_exact, f, views[slot][:n])
                        reader_stats["bytes_read"] += n
                        jobs[i % hash_workers].put((slot,i,off,n))
        except BaseException as exc:
            if not isinstance(exc, _Cancelled):
                fail(exc)
            raise _Cancelled() from exc
        finally:
            for q in jobs:
                q.put(sentinel)

    def hasher(worker_id):
        local = hash_stats[worker_id]
        digest = active_block = None
        expected_offset = 0
        while True:
            job = timed(local, "hash_queue_wait_s", take, jobs[worker_id])
            if job is sentinel:
                image.require(digest is None, "incomplete hash context")
                return
            slot,i,off,n = job
            if off == 0:
                image.require(digest is None, "interleaved hash context")
                digest,active_block,expected_offset = hashlib.sha256(),i,0
            image.require(digest is not None and active_block == i and off == expected_offset,
                          "out-of-order hash chunk")
            timed(local,"sha256_s",digest.update,views[slot][:n])
            local["bytes_hashed"] += n
            expected_offset += n
            if expected_offset == specs[i]["nbytes"]:
                actual = timed(local,"sha256_s",digest.hexdigest)
                image.require(actual == specs[i]["sha256"], "block checksum mismatch")
                local["block_checksums_verified"] += 1
                digest = active_block = None
            ready.put(job)

    def submit(slot,i,off,n):
        dst = blocks[i]
        if dst.is_cuda:
            with torch.cuda.stream(stream):
                dst[off:off+n].copy_(hosts[slot][:n], non_blocking=True)
                event.record(stream)
        else:
            dst[off:off+n].copy_(hosts[slot][:n])

    threads = [threading.Thread(target=guard,args=(hasher,i),name=f"kilovolt-hash-{i}")
               for i in range(hash_workers)]
    threads.append(threading.Thread(target=guard,args=(reader,),name="kilovolt-read"))
    started_threads = []
    started = time.perf_counter()
    with stages.stage("image_read_hash_copy"):
        try:
            for t in threads:
                t.start()
                started_threads.append(t)
            with torch.no_grad():
                for _ in range(expected_chunks):
                    slot,i,off,n = timed(stats,"consumer_ready_wait_s",take,ready)
                    timed(stats,"copy_submit_s",submit,slot,i,off,n)
                    if blocks[i].is_cuda:
                        # The reader and hashers continue on the other slots.
                        timed(stats,"copy_wait_s",event.synchronize)
                        stats["bytes_h2d"] += n
                    else:
                        stats["bytes_cpu_copy"] += n
                    stats["chunks"] += 1
                    free.put(slot)
        except _Cancelled:
            pass
        except BaseException as exc:
            fail(exc)
        finally:
            stop.set()
            try:
                for t in started_threads:
                    t.join()
            finally:
                try:
                    # Drain even if submission failed before an event was recorded.
                    if stream is not None:
                        timed(stats,"copy_wait_s",stream.synchronize)
                finally:
                    stats.update(reader_stats)
                    for k in ("bytes_hashed","sha256_s","block_checksums_verified","hash_queue_wait_s"):
                        stats[k] = sum(row[k] for row in hash_stats)
                    stats["hash_worker_max_active_s"] = max(row["sha256_s"] for row in hash_stats)
                    stats["hash_worker_details"] = hash_stats
                    stats["read_hash_copy_wall_s"] = time.perf_counter()-started
        if not errors.empty():
            raise errors.get_nowait()
        image.require(stats["chunks"] == expected_chunks
                      and stats["bytes_read"] == stats["bytes_hashed"] == expected_bytes
                      and stats["bytes_h2d"]+stats["bytes_cpu_copy"] == expected_bytes
                      and stats["block_checksums_verified"] == len(specs),
                      "incomplete verified restore")
    return blocks
