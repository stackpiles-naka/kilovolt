"""006g: explicit local trusted-filesystem certification reuse.

Not a signature or a defense against a privileged host modifying files.
Every payload still receives its original restore-time and live-byte checks.
A changed input, code revision, command or malformed cache fails closed;
use a new cache path to perform the full certification again.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import uuid

SCHEMA = "kilovolt-local-source-certificate-2"
CHECKPOINT_SHA = "25117ac77b3a0acb253d52b23a7c394b9f6af6571580ac41048d8dc3c7c6282c"
INDEX_SHA = "581b2f89c4b1d9150e3331db0814257242c8b98817facd8c7f6ef9e7df64344d"
PLE_SHA = "24d43b82619d46600965182276a7cdefb5fa96bb2dffe9761035a85a7a681cf3"
MAX_CACHE_BYTES = 2 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()


def signature(path):
    path=Path(path).absolute()
    resolved=path.resolve(strict=True)
    s=resolved.stat()
    require(stat.S_ISREG(s.st_mode),"certification input is not a regular file")
    return {"path":str(path),"resolved":str(resolved),"dev":s.st_dev,
            "ino":s.st_ino,"size":s.st_size,"mtime_ns":s.st_mtime_ns,
            "ctime_ns":s.st_ctime_ns}


# The native capture runs as root. Its wide-image and per-layer
# directories have mode 0700, so the SSH user cannot stat their children.
# Run a stdlib-only stat helper in the same pinned image, with no writable
# mounts or GPU access. It never reads the payload bytes or changes permissions.
STAT_PREFIX = "KILOVOLT_IMAGE_STAT "
STAT_HELPER = r"""
import json
from pathlib import Path
import stat
import sys

spec = json.loads(sys.argv[1])
roots = {"wide": Path(sys.argv[2]), "mtp": Path(sys.argv[3])}
result = []
for role, rel in spec:
    root = roots[role]
    parts = Path(rel).parts
    if not parts or Path(rel).is_absolute() or any(x in (".", "..") for x in parts):
        raise ValueError("invalid image stat path")
    p = root
    for i, part in enumerate(parts):
        p = p / part
        s = p.lstat()
        if i == len(parts)-1:
            if not stat.S_ISREG(s.st_mode):
                raise ValueError("image input is not a regular file: " + rel)
        elif not stat.S_ISDIR(s.st_mode):
            raise ValueError("image input parent is not a real directory: " + rel)
    result.append({"role": role, "relative": rel, "dev": s.st_dev,
                   "ino": s.st_ino, "size": s.st_size,
                   "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns})
print("KILOVOLT_IMAGE_STAT " + json.dumps(result, separators=(",", ":")), flush=True)
"""


def image_specs():
    spec = [("wide", "index.json")]
    for i in range(40):
        spec.extend(("wide", f"layer-{i:02d}/{name}")
                    for name in ("manifest.json", "payload.bin"))
    spec.extend(("mtp", name) for name in ("manifest.json", "payload.bin"))
    return spec


def directory_signature(path):
    # The report directory itself is host-accessible; only its image
    # descendants require container access. Reject symlink mount roots.
    s = path.lstat()
    require(stat.S_ISDIR(s.st_mode), "image mount root is not a real directory")
    return (s.st_dev, s.st_ino, s.st_mode, s.st_mtime_ns, s.st_ctime_ns)


def image_signatures(wide, mtp, image, docker):
    roots = {"wide": wide/"wide-image", "mtp": mtp/"mtp-image"}
    before = {role: directory_signature(p) for role, p in roots.items()}
    spec = image_specs()
    name = "kilovolt-006g-stat-" + uuid.uuid4().hex[:12]
    try:
        log = docker(
            "run", "--rm", "--name", name, "--pull=never",
            "--network", "none", "--read-only", "--user", "0:0",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--env", "NVIDIA_VISIBLE_DEVICES=void",
            "--env", "CUDA_VISIBLE_DEVICES=",
            "--mount", f"type=bind,src={roots['wide']},dst=/kilovolt-wide,readonly",
            "--mount", f"type=bind,src={roots['mtp']},dst=/kilovolt-mtp,readonly",
            "--entrypoint", "python3", image, "-I", "-B", "-c", STAT_HELPER,
            json.dumps(spec, separators=(",", ":")), "/kilovolt-wide", "/kilovolt-mtp",
            timeout=120,
        )
    except Exception:
        docker("rm", "-f", name, check=False, timeout=30)
        raise
    require(before == {role: directory_signature(p) for role, p in roots.items()},
            "image mount root changed during stat")
    lines = [line[len(STAT_PREFIX):] for line in log.splitlines()
             if line.startswith(STAT_PREFIX)]
    require(len(lines) == 1, "missing or duplicate image stat report")
    rows = json.loads(lines[0])
    require(isinstance(rows, list) and len(rows) == len(spec),
            "incomplete image stat report")
    result = []
    fields = ("dev", "ino", "size", "mtime_ns", "ctime_ns")
    for row, (role, rel) in zip(rows, spec, strict=True):
        require(isinstance(row, dict) and
                set(row) == {"role", "relative", *fields} and
                row["role"] == role and row["relative"] == rel,
                "unexpected image stat row")
        require(all(type(row[k]) is int and row[k] >= 0 for k in fields) and
                row["size"] > 0 and row["ino"] > 0,
                "invalid image file identity")
        # A real, nonsymlink path under the exact bind mount. Persist the
        # host location, not the transient container path or container ID.
        path = str(roots[role] / rel)
        result.append({"path": path, "resolved": path, **{k: row[k] for k in fields}})
    return result


def identity(weights, wide, mtp, image, command, *, docker):
    weights,wide,mtp=(Path(p).resolve(strict=True) for p in (weights,wide,mtp))
    shards=sorted(weights.glob("*.safetensors"))
    require(len(shards)==33,"unexpected checkpoint shard count")
    files=[weights/"config.json",*shards,wide/"summary.json",mtp/"summary.json"]
    root=Path(__file__).resolve().parent.parent
    code=sorted([*root.glob("benchmarks/sglang_*.py"),root/"benchmarks/io_profile.py",
                 *root.glob("kilovolt/*.py")])
    inputs=[signature(p) for p in files]
    inputs.extend(image_signatures(wide,mtp,image,docker))
    require(len(inputs)==119 and len({x["path"] for x in inputs})==119,
            "incomplete certification input identity")
    return {"image":image,"command":list(command),"mode":"wide-fast+ple+mtp+draft-role/mmap",
            "image_stat_method":"pinned-readonly-container-v1","inputs":inputs,
            "code":[[p.relative_to(root).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest()]
                    for p in code]}


def validate_proof(fingerprint,audit,ple):
    require(fingerprint["checkpoint_sha256"]==CHECKPOINT_SHA and
            fingerprint["checkpoint_files"]==34 and
            fingerprint["fingerprinted_bytes"]==60165842456,"invalid cached checkpoint proof")
    require(audit["status"]=="certified" and audit["index_sha256"]==INDEX_SHA and
            audit["verified_bytes"]==33739904640 and audit["source_checks"]==61650,
            "invalid cached wide proof")
    layers=audit["layers"]
    require(len(layers)==40 and [x["layer"] for x in layers]==list(range(40)) and
            sum(x["bytes"] for x in layers)==33739904640 and
            sum(x["source_checks"] for x in layers)==61650,"invalid cached layer coverage")
    p=audit["ple_certification"]
    require(p["status"]=="certified" and p["sha256"]==PLE_SHA==canonical(ple) and
            p["source_keys"]==128 and p["source_bytes"]==20480458752,
            "invalid cached PLE proof")
    from benchmarks import sglang_wide_fast, sglang_ple_direct
    sglang_ple_direct.validate_certificate(ple,vars(sglang_wide_fast))


def private_parent(path):
    path=Path(path).absolute()
    parent=path.parent.resolve(strict=True)
    s=parent.stat()
    require(stat.S_ISDIR(s.st_mode) and s.st_uid==os.getuid() and
            not (stat.S_IMODE(s.st_mode)&0o077),"certificate directory must be private and user-owned")
    return parent/path.name


def read(path,current):
    path=private_parent(path)
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    with os.fdopen(fd,"rb") as f:
        s=os.fstat(f.fileno())
        require(stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and s.st_nlink==1 and
                not (stat.S_IMODE(s.st_mode)&0o077) and 0<s.st_size<=MAX_CACHE_BYTES,
                "certificate must be a private user-owned regular file")
        raw=f.read(MAX_CACHE_BYTES+1)
    require(len(raw)<=MAX_CACHE_BYTES,"certificate too large")
    wrapper=json.loads(raw)
    record=wrapper["record"]
    require(record["schema"]==SCHEMA and wrapper["sha256"]==canonical(record),
            "certificate checksum or schema mismatch")
    require(record["identity"]==current,
            "certificate inputs/code/command changed: use a new cache path for full certification")
    validate_proof(record["fingerprint"],record["audit"],record["ple"])
    return record


def write(path,current,fingerprint,audit,ple):
    path=private_parent(path)
    validate_proof(fingerprint,audit,ple)
    record={"schema":SCHEMA,"identity":current,"fingerprint":fingerprint,
            "audit":audit,"ple":ple}
    wrapper={"record":record,"sha256":canonical(record)}
    data=(json.dumps(wrapper,indent=2,ensure_ascii=True)+"\n").encode()
    require(len(data)<=MAX_CACHE_BYTES,"certificate too large")
    fd,name=tempfile.mkstemp(prefix=".certificate-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        # No replacement of existing files or symlinks, including a racing writer.
        os.link(name,path)
    finally:
        os.unlink(name)
    # Persist the directory entry as well.
    dfd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def reused_proof(record):
    fingerprint=copy.deepcopy(record["fingerprint"])
    audit=copy.deepcopy(record["audit"])
    fingerprint.update(fingerprint_seconds=0.0,reused=True)
    audit.update(audit_seconds=0.0,reused=True)
    for row in audit["layers"]:
        row["seconds"]=0.0
    audit["ple_certification"].update(seconds=0.0,reused=True)
    return fingerprint,audit,copy.deepcopy(record["ple"])
