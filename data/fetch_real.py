"""The official XYZ-IBD real data (Hugging Face), XYZ camera only, original files byte for byte.

The official val / test zips hold three cameras (xyz, photoneo, realsense). This reads each zip's index with HTTP
range requests and copies only the xyz camera's files, one stored zip per scene:

    python data/fetch_real.py --out data/real                       # val + test + base + models
    python data/fetch_real.py --out data/real --splits val --scenes 000005 --dry-run
    python data/fetch_real.py unpack data/real data/xyzibd          # plain BOP folders (test/, val/, models/, ...)

Output: real/<split>_<scene>.chunk (paths as in the official zip), real/base.chunk, real/models.chunk and
real_manifest.json (every copied file with size, crc32 and sha256). Re-running skips scenes already written.
data/prepare.py build --real-val reads the val chunks directly.
"""
import argparse
import hashlib
import json
import re
import struct
import sys
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/bop-benchmark/xyzibd/resolve/main/"
FORMAT = "xyzibd-real-raw-v1"
ZIPS = {"val": "xyzibd_val.zip", "test": "xyzibd_test_all.zip", "base": "xyzibd_base.zip",
        "models": "xyzibd_models.zip"}
WHOLE = ("base", "models")  # no scenes: one chunk each
OTHER_CAMS = re.compile(r"_(photoneo|realsense)(/|\.json$)")
SCENE_RE = re.compile(r"(?:^|/)(\d{6})/")  # the official zips nest scenes, e.g. <top>/val/<scene>/...


class Archive:
    """A zip on Hugging Face, read by byte ranges."""

    def __init__(self, url):
        self.url = url
        with self._open(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def _open(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "fetch-real"})
        return urllib.request.urlopen(req, timeout=120)

    def read(self, a, n):
        for attempt in range(5):
            try:
                with self._open(a, a + n - 1) as r:
                    if r.status != 206:
                        raise IOError(f"server ignored the range request (HTTP {r.status})")
                    data = r.read()
                if len(data) == n:
                    return data
                raise IOError(f"short read {len(data)}/{n}")
            except Exception as e:  # noqa: BLE001  network hiccups: back off and retry
                if attempt == 4:
                    raise
                print(f"  retry ({e})")
                time.sleep(2 ** attempt)


def read_central_directory(ar, cache):
    if cache.exists():
        return cache.read_bytes()
    tail_n = min(ar.size, 1 << 16)
    tail = ar.read(ar.size - tail_n, tail_n)
    e = tail.rfind(b"PK\x05\x06")
    if e < 0:
        sys.exit("no end-of-central-directory record found")
    cd_size, cd_off = struct.unpack("<II", tail[e + 12:e + 20])
    loc = tail.rfind(b"PK\x06\x07", 0, e)
    if loc >= 0:  # zip64: the real values are in the zip64 end record
        z_off, = struct.unpack("<Q", tail[loc + 8:loc + 16])
        rec = ar.read(z_off, 56)
        assert rec[:4] == b"PK\x06\x06", "bad zip64 end record"
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
    print(f"reading the archive index: {cd_size / 1e6:.0f} MB")
    buf, step = bytearray(), 64 << 20
    for a in range(0, cd_size, step):
        buf += ar.read(cd_off + a, min(step, cd_size - a))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(bytes(buf))
    return bytes(buf)


def parse_entries(cd):
    """Yield (name, global_offset_of_local_header, csize, usize, method, crc, name_len + extra_len)."""
    i, n = 0, len(cd)
    while i + 46 <= n and cd[i:i + 4] == b"PK\x01\x02":
        (_, _, _, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, off) = \
            struct.unpack("<HHHHHHIIIHHHHHII", cd[i + 4:i + 46])
        name = cd[i + 46:i + 46 + nlen].decode("utf-8", "replace")
        extra = cd[i + 46 + nlen:i + 46 + nlen + elen]
        j = 0
        while j + 4 <= len(extra):
            hid, ln = struct.unpack("<HH", extra[j:j + 4])
            if hid == 0x0001:  # zip64: only the maxed-out fields are present, in this order
                p = j + 4
                if usize == 0xFFFFFFFF:
                    usize, = struct.unpack("<Q", extra[p:p + 8]); p += 8
                if csize == 0xFFFFFFFF:
                    csize, = struct.unpack("<Q", extra[p:p + 8]); p += 8
                if off == 0xFFFFFFFF:
                    off, = struct.unpack("<Q", extra[p:p + 8])
            j += 4 + ln
        yield name, off, csize, usize, method, crc, nlen + elen
        i += 46 + nlen + elen + clen


def runs(entries, gap=256 << 10, max_run=64 << 20):
    """Group entries (sorted by offset) into contiguous byte ranges to fetch with one request each."""
    entries = sorted(entries, key=lambda e: e[1])
    cur, a, b = [], None, None
    for e in entries:
        s, end = e[1], e[1] + 30 + e[6] + e[2] + 1024  # local header + name/extra (+ slack) + data
        if cur and s - b <= gap and end - a <= max_run:
            cur.append(e)
            b = max(b, end)
        else:
            if cur:
                yield a, b, cur
            cur, a, b = [e], s, end
    if cur:
        yield a, b, cur


def extract(buf, base, e):
    name, off, csize, usize, method, crc, _ = e
    p = off - base
    assert buf[p:p + 4] == b"PK\x03\x04", f"no local header for {name}"
    nlen, elen = struct.unpack("<HH", buf[p + 26:p + 30])
    raw = buf[p + 30 + nlen + elen:p + 30 + nlen + elen + csize]
    data = zlib.decompress(raw, -15) if method == 8 else raw
    if len(data) != usize or zlib.crc32(data) != crc:
        raise IOError(f"corrupt data for {name}")
    return data


def fetch_entries(ar, entries, workers):
    """{name: bytes} for archive entries, fetched in grouped range requests and crc-checked by extract()."""
    out = {}

    def one(g):
        a, b, es = g
        buf = ar.read(a, min(b, ar.size) - a)
        return [(e[0], extract(buf, a, e)) for e in es]

    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, list(runs(entries))):
            out.update(res)
    return out


def kind_of(name):
    """The folder right under the scene id (gray_xyz, depth_xyz, ...), or None for a scene's json files."""
    m = re.search(r"(?:^|/)\d{6}/([^/]+)/", name)
    return m.group(1) if m else None


def keep(name):
    return not name.endswith("/") and not OTHER_CAMS.search(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test", "base"], choices=list(ZIPS))
    ap.add_argument("--scenes", nargs="*", help="only these scene ids")
    ap.add_argument("--index-cache", help="where to keep the zip indexes (default <out>/.index)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="only print what would be copied")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "real").mkdir(parents=True, exist_ok=True)
    mpath = out / "real_manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {"format": FORMAT, "sources": {}, "files": {}}
    cache = Path(args.index_cache or out / ".index")
    t0 = time.time()
    for split in args.splits:
        ar = Archive(BASE + ZIPS[split])
        cd = read_central_directory(ar, cache / f"{ZIPS[split]}.cd")
        entries = [e for e in parse_entries(cd) if keep(e[0])]
        groups = defaultdict(list)
        for e in entries:
            m = SCENE_RE.search(e[0])
            if split in WHOLE or not m:
                groups[split if split in WHOLE else f"{split}_misc"].append(e)
            elif not args.scenes or m.group(1) in args.scenes:
                groups[f"{split}_{m.group(1)}"].append(e)
        total = sum(e[3] for g in groups.values() for e in g)
        print(f"{ZIPS[split]}: {ar.size / 1e9:.2f} GB zip, copying {sum(map(len, groups.values()))} files "
              f"({total / 1e9:.2f} GB) in {len(groups)} groups")
        manifest["sources"][split] = {"zip": ZIPS[split], "bytes": ar.size}
        if args.dry_run:
            for g, es in sorted(groups.items()):
                kinds = sorted({k for k in map(kind_of, (e[0] for e in es)) if k})
                print(f"  {g}: {len(es)} files, {sum(e[3] for e in es) / 1e6:.0f} MB {kinds}")
            continue
        for g, es in sorted(groups.items()):
            path = out / "real" / f"{g}.chunk"
            if path.exists() and all(e[0] in manifest["files"] for e in es):
                continue
            data = fetch_entries(ar, es, args.workers)
            tmp = path.with_suffix(".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
                for name in sorted(data):
                    z.writestr(name, data[name])
            tmp.replace(path)
            for e in es:
                b = data[e[0]]
                manifest["files"][e[0]] = {"zip": path.name, "size": len(b), "crc32": e[5],
                                           "sha256": hashlib.sha256(b).hexdigest()}
            mpath.write_text(json.dumps(manifest, indent=1))  # after each scene: resumable
            print(f"  {path.name}: {len(es)} files, {path.stat().st_size / 1e6:.0f} MB "
                  f"[{(time.time() - t0) / 60:.1f} min]")
    if not args.dry_run:
        mpath.write_text(json.dumps(manifest, indent=1))
        n = len(manifest["files"])
        size = sum(p.stat().st_size for p in (out / "real").iterdir())
        print(f"done: {n} files, {size / 1e9:.2f} GB in {out / 'real'}")


def unpack(out, dest):
    """Extract the chunks into plain BOP folders: the zips' top folder (xyzibd/, xyzibd_test_all/, ...) is dropped."""
    dest = Path(dest)
    for p in sorted((Path(out) / "real").glob("*.chunk")):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                top, _, rest = n.partition("/")
                rel = n if top in ("models", "models_eval", "val", "test") else rest
                (dest / rel).parent.mkdir(parents=True, exist_ok=True)
                (dest / rel).write_bytes(z.read(n))
        print(f"  {p.name} -> {dest}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["unpack"]:
        unpack(*sys.argv[2:4])
    else:
        main()
