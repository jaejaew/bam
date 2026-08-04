#!/usr/bin/env python3
"""Convert a large SNAP undirected text edge list (com-Friendster, com-Orkut,
com-LiveJournal, ...) into the EMOGI/BaM .bel CSR format.

Unlike ogbn_to_bel.py this never holds the full COO in RAM.  com-Friendster is
3.6B directed edges (~27 GiB of .dst), so the pipeline is:

  stage 1 (one pass over the text):  emit each edge in BOTH directions into one
          of --buckets binary files, bucketed by the *original* source id, and
          record which ids were seen.
  stage 2: seen-bitmap -> dense relabel table.  The mapping is monotonic, so a
          bucket of original ids still maps to a contiguous dense id range and
          the buckets stay in CSR order.
  stage 3: per bucket (fits in RAM), relabel + sort by (src,dst) and append the
          dst column sequentially to the output .dst; accumulate degrees.

All I/O is sequential.  Scratch space needed is ~2x the .dst size (one copy in
the bucket files, one in the output), so budget ~60 GiB for com-Friendster on
top of the input.

Output layout (little-endian uint64), identical to ogbn_to_bel.py:

    <out>.col : [len(indptr)] [typeT=0] indptr[0..N]      (N+1 entries)
    <out>.dst : [nnz]         [typeT=0] indices[0..nnz-1]

Usage:
    python3 snap_to_bel.py --input com-friendster.ungraph.txt.gz \
                           --out /data/bafs/com-Friendster.bel \
                           --workdir /scratch/friendster --verify
"""

import argparse
import gzip
import json
import os
import shutil
import time

import numpy as np

HEADER_BYTES = 16          # two uint64: [count] [typeT]
BUCKET_MAGIC = np.uint32   # bucket files hold raw (src,dst) uint32 pairs


def _open_text(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")


def _chunks(path, chunk_rows):
    """Yield (src, dst) uint32 arrays from a SNAP '#'-commented TSV edge list."""
    try:
        import pandas as pd
    except ImportError:
        pd = None

    if pd is not None:
        with _open_text(path) as f:
            reader = pd.read_csv(f, sep=r"\s+", comment="#", header=None,
                                 names=["src", "dst"], dtype=np.uint32,
                                 chunksize=chunk_rows, engine="c")
            for df in reader:
                yield df["src"].to_numpy(), df["dst"].to_numpy()
        return

    # pandas-free fallback: much slower, but keeps the script self-contained.
    print("WARNING: pandas not found, falling back to a slow parser")
    with _open_text(path) as f:
        buf = []
        for line in f:
            if line[0] == "#":
                continue
            a, b = line.split()
            buf.append((int(a), int(b)))
            if len(buf) >= chunk_rows:
                arr = np.array(buf, dtype=np.uint32)
                yield arr[:, 0], arr[:, 1]
                buf = []
        if buf:
            arr = np.array(buf, dtype=np.uint32)
            yield arr[:, 0], arr[:, 1]


def stage_partition(args):
    """Text -> per-bucket binary (src,dst) uint32 pairs, plus the seen bitmap.

    The bucket index is the top bits of the *original* source id under a fixed
    shift over the full uint32 space.  It must not depend on the running max id,
    or two chunks would disagree on where a given row belongs.  Buckets that no
    id falls into simply stay empty, which is why the default count is high.
    """
    nbuckets = args.buckets
    assert nbuckets & (nbuckets - 1) == 0, "--buckets must be a power of 2"
    shift = 32 - int(np.log2(nbuckets))

    seen = np.zeros(1 << 27, dtype=np.uint8)   # grows on demand
    max_id = 0
    total = 0
    t0 = time.time()

    for src, dst in _chunks(args.input, args.chunk_rows):
        chunk_max = int(max(src.max(), dst.max()))
        if chunk_max > max_id:
            max_id = chunk_max
        while max_id >= seen.size:
            seen = np.concatenate([seen, np.zeros(seen.size, dtype=np.uint8)])
        seen[src] = 1
        seen[dst] = 1

        # symmetrize: the SNAP ungraph lists each undirected edge once
        u = np.concatenate([src, dst])
        v = np.concatenate([dst, src])
        total += u.size

        # group by bucket, then append each group to its file.  Opening per
        # chunk instead of holding nbuckets handles keeps us under RLIMIT_NOFILE.
        bidx = u >> np.uint32(shift)
        order = np.argsort(bidx, kind="stable")
        u, v, bidx = u[order], v[order], bidx[order]
        del order
        edges = np.empty(u.size * 2, dtype=np.uint32)
        edges[0::2] = u
        edges[1::2] = v
        present, starts = np.unique(bidx, return_index=True)
        ends = np.append(starts[1:], bidx.size)
        for b, lo, hi in zip(present, starts, ends):
            with open(os.path.join(args.workdir, "b%05d.bin" % b), "ab") as f:
                f.write(edges[lo * 2:hi * 2].tobytes())
        del edges, u, v, bidx

        print("  partitioned %d directed edges (%.1f s)"
              % (total, time.time() - t0), flush=True)

    np.save(os.path.join(args.workdir, "seen.npy"), seen[:max_id + 1])
    meta = dict(max_id=max_id, total=total, shift=shift, nbuckets=nbuckets)
    with open(os.path.join(args.workdir, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("stage 1 done: %d directed edges, max original id %d" % (total, max_id))
    return meta


def stage_relabel(args):
    """Seen bitmap -> dense id lookup table (monotonic, so CSR order holds)."""
    seen = np.load(os.path.join(args.workdir, "seen.npy"))
    num_nodes = int(seen.sum())
    lut = np.cumsum(seen, dtype=np.uint32)
    lut -= 1                          # dense id = rank of the original id
    lut[seen == 0] = np.iinfo(np.uint32).max   # poison unused slots
    np.save(os.path.join(args.workdir, "lut.npy"), lut)
    print("stage 2 done: %d distinct vertices (max original id %d)"
          % (num_nodes, seen.size - 1))
    return num_nodes


def stage_build(args, meta, num_nodes):
    """Per-bucket relabel + sort, appending .dst sequentially."""
    lut = np.load(os.path.join(args.workdir, "lut.npy"), mmap_mode="r")
    nnz = meta["total"]
    dst_path = args.out + ".dst"

    # preallocate: 16-byte header, then the uint64 index array
    with open(dst_path, "wb") as f:
        np.array([nnz, 0], dtype=np.uint64).tofile(f)
        f.truncate(HEADER_BYTES + nnz * 8)
    out = np.memmap(dst_path, dtype=np.uint64, mode="r+",
                    offset=HEADER_BYTES, shape=(nnz,))

    deg = np.zeros(num_nodes, dtype=np.int64)
    cursor = 0
    t0 = time.time()

    for b in range(meta["nbuckets"]):
        path = os.path.join(args.workdir, "b%05d.bin" % b)
        if not os.path.exists(path):
            continue          # no original id fell into this bucket
        raw = np.fromfile(path, dtype=np.uint32)
        if raw.size == 0:
            continue
        u = np.asarray(lut[raw[0::2]], dtype=np.int64)
        v = np.asarray(lut[raw[1::2]], dtype=np.int64)
        del raw

        order = np.lexsort((v, u))     # sort by src, then dst within the row
        u, v = u[order], v[order]
        del order

        out[cursor:cursor + v.size] = v.astype(np.uint64, copy=False)
        cursor += v.size
        deg += np.bincount(u, minlength=num_nodes)
        del u, v

        print("  bucket %d/%d, %d/%d edges placed (%.1f s)"
              % (b + 1, meta["nbuckets"], cursor, nnz, time.time() - t0),
              flush=True)

    out.flush()
    del out
    assert cursor == nnz, "placed %d edges, expected %d" % (cursor, nnz)

    indptr = np.zeros(num_nodes + 1, dtype=np.uint64)
    np.cumsum(deg, out=indptr[1:].view(np.int64))
    with open(args.out + ".col", "wb") as f:
        # header[0] is len(indptr) == N+1, NOT the vertex count: bfs/main.cu
        # reads it then does vertex_count-- before reading (N+1) entries.
        np.array([indptr.size, 0], dtype=np.uint64).tofile(f)
        indptr.tofile(f)

    print("stage 3 done: wrote %s (%d B) and %s (%d B)"
          % (args.out + ".col", os.path.getsize(args.out + ".col"),
             dst_path, os.path.getsize(dst_path)))


def verify(out_prefix):
    """Re-read the files exactly the way bfs/main.cu does."""
    with open(out_prefix + ".col", "rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=2)
        vertex_count = int(hdr[0]) - 1
        indptr = np.fromfile(f, dtype=np.uint64, count=vertex_count + 1)
    with open(out_prefix + ".dst", "rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=2)
        edge_count = int(hdr[0])
    indices = np.memmap(out_prefix + ".dst", dtype=np.uint64, mode="r",
                        offset=HEADER_BYTES, shape=(edge_count,))

    assert indptr.size == vertex_count + 1, "truncated .col"
    assert indptr[0] == 0, "indptr must start at 0"
    assert int(indptr[-1]) == edge_count, \
        "indptr[-1]=%d != edge_count=%d" % (indptr[-1], edge_count)
    assert np.all(np.diff(indptr.view(np.int64)) >= 0), "indptr not monotonic"
    # scan the (memmapped) index array in slices to keep this cheap
    step = 1 << 26
    for lo in range(0, edge_count, step):
        blk = np.asarray(indices[lo:lo + step])
        assert int(blk.max()) < vertex_count, "dst id out of range near %d" % lo

    deg = np.diff(indptr.view(np.int64))
    root = int(np.argmax(deg))
    print("OK: vertex_count=%d edge_count=%d  max-degree vertex=%d (deg=%d)"
          % (vertex_count, edge_count, root, deg[root]))
    print("suggested BFS root: --src %d" % root)
    print("NOTE: run_bfs.sh's hardcoded root for com-Friendster (28703654) "
          "assumes the authors' relabeling, not yours -- use the value above.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="com-friendster.ungraph.txt[.gz]")
    ap.add_argument("--out", required=True,
                    help="output prefix, e.g. /data/bafs/com-Friendster.bel")
    ap.add_argument("--workdir", required=True,
                    help="scratch dir, needs ~1x the .dst size (~27 GiB)")
    ap.add_argument("--buckets", type=int, default=4096,
                    help="partitions over the uint32 id space (power of 2). "
                         "Most stay empty; raise it if a bucket blows up RAM")
    ap.add_argument("--chunk-rows", type=int, default=20_000_000,
                    help="text rows parsed per step")
    ap.add_argument("--keep-workdir", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)

    meta = stage_partition(args)
    num_nodes = stage_relabel(args)
    stage_build(args, meta, num_nodes)

    if not args.keep_workdir:
        shutil.rmtree(args.workdir, ignore_errors=True)
    if args.verify:
        verify(args.out)


if __name__ == "__main__":
    main()
