#!/usr/bin/env python3
"""Convert an OGB node-property dataset (e.g. ogbn-products) into the EMOGI/BaM
.bel CSR format consumed by benchmarks/bfs, cc, sssp and pagerank.

Output layout (all little-endian uint64):

    <out>.col : [len(indptr)] [typeT=0] indptr[0..N]      (N+1 entries)
    <out>.dst : [nnz]         [typeT=0] indices[0..nnz-1]

BFS/CC only need .col and .dst; SSSP additionally needs .val (see --weights).

Usage:
    python3 ogbn_to_bel.py --raw /path/to/ogbn_products/raw --out ogbn-products.bel
    python3 ogbn_to_bel.py --raw ... --out ... --verify
"""

import argparse
import gzip
import os

import numpy as np


def read_edge_index(raw_dir):
    """Read edge.csv[.gz] -> (src, dst) int64 arrays, and the node count."""
    edge_path = None
    for name in ("edge.csv.gz", "edge.csv"):
        cand = os.path.join(raw_dir, name)
        if os.path.exists(cand):
            edge_path = cand
            break
    if edge_path is None:
        raise FileNotFoundError("edge.csv[.gz] not found in %s" % raw_dir)

    opener = gzip.open if edge_path.endswith(".gz") else open
    print("reading %s ..." % edge_path)
    with opener(edge_path, "rt") as f:
        edges = np.loadtxt(f, delimiter=",", dtype=np.int64)
    src, dst = edges[:, 0], edges[:, 1]
    del edges

    num_nodes = None
    for name in ("num-node-list.csv.gz", "num-node-list.csv"):
        cand = os.path.join(raw_dir, name)
        if os.path.exists(cand):
            opener = gzip.open if cand.endswith(".gz") else open
            with opener(cand, "rt") as f:
                num_nodes = int(f.readline().strip())
            break
    if num_nodes is None:
        # fall back to the max id seen; loses trailing isolated vertices
        num_nodes = int(max(src.max(), dst.max())) + 1
        print("WARNING: num-node-list missing, inferring N=%d" % num_nodes)

    return src, dst, num_nodes


def build_csr(src, dst, num_nodes, symmetrize=True, sort_rows=True):
    """Build a uint64 CSR (indptr, indices) from a COO edge list."""
    if symmetrize:
        # edge.csv lists each undirected edge once; BFS needs both directions.
        src, dst = (np.concatenate([src, dst]), np.concatenate([dst, src]))

    nnz = src.size
    print("N=%d  directed edges=%d" % (num_nodes, nnz))

    if sort_rows:
        # sorts by src, then by dst within each row (matches EMOGI datasets)
        order = np.lexsort((dst, src))
    else:
        order = np.argsort(src, kind="stable")
    indices = dst[order].astype(np.uint64, copy=False)
    src_sorted = src[order]
    del order

    indptr = np.zeros(num_nodes + 1, dtype=np.uint64)
    deg = np.bincount(src_sorted, minlength=num_nodes)
    np.cumsum(deg, out=indptr[1:].view(np.int64))
    return indptr, indices


def write_bel(out_prefix, indptr, indices, values=None):
    """Write the 16-byte-header .col/.dst[/.val] pair."""
    col_path = out_prefix + ".col"
    dst_path = out_prefix + ".dst"

    with open(col_path, "wb") as f:
        # header[0] is len(indptr) == N+1, NOT the vertex count: bfs/main.cu
        # reads it then does vertex_count-- before reading (N+1) entries.
        np.array([indptr.size, 0], dtype=np.uint64).tofile(f)
        indptr.astype(np.uint64, copy=False).tofile(f)
    print("wrote %s (%d entries, %d bytes)"
          % (col_path, indptr.size, os.path.getsize(col_path)))

    with open(dst_path, "wb") as f:
        np.array([indices.size, 0], dtype=np.uint64).tofile(f)
        indices.astype(np.uint64, copy=False).tofile(f)
    print("wrote %s (%d entries, %d bytes)"
          % (dst_path, indices.size, os.path.getsize(dst_path)))

    if values is not None:
        val_path = out_prefix + ".val"
        with open(val_path, "wb") as f:
            np.array([values.size, 0], dtype=np.uint64).tofile(f)
            values.astype(np.float32, copy=False).tofile(f)
        print("wrote %s" % val_path)


def verify(out_prefix):
    """Re-read the files exactly the way bfs/main.cu does."""
    with open(out_prefix + ".col", "rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=2)
        vertex_count = int(hdr[0]) - 1
        indptr = np.fromfile(f, dtype=np.uint64, count=vertex_count + 1)
    with open(out_prefix + ".dst", "rb") as f:
        hdr = np.fromfile(f, dtype=np.uint64, count=2)
        edge_count = int(hdr[0])
        indices = np.fromfile(f, dtype=np.uint64, count=edge_count)

    assert indptr.size == vertex_count + 1, "truncated .col"
    assert indices.size == edge_count, "truncated .dst"
    assert indptr[0] == 0, "indptr must start at 0"
    assert int(indptr[-1]) == edge_count, \
        "indptr[-1]=%d != edge_count=%d" % (indptr[-1], edge_count)
    assert np.all(np.diff(indptr.view(np.int64)) >= 0), "indptr not monotonic"
    assert int(indices.max()) < vertex_count, "dst id out of range"

    deg = np.diff(indptr.view(np.int64))
    root = int(np.argmax(deg))
    print("OK: vertex_count=%d edge_count=%d  max-degree vertex=%d (deg=%d)"
          % (vertex_count, edge_count, root, deg[root]))
    print("suggested BFS root: --src %d" % root)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True,
                    help="ogbn_products/raw directory (holds edge.csv.gz)")
    ap.add_argument("--out", required=True,
                    help="output prefix, e.g. ogbn-products.bel")
    ap.add_argument("--no-symmetrize", action="store_true",
                    help="keep the edge list directed as-is")
    ap.add_argument("--no-sort-rows", action="store_true",
                    help="skip sorting dst within each row (less memory)")
    ap.add_argument("--weights", action="store_true",
                    help="also emit a .val file of all-1.0 float32 weights")
    ap.add_argument("--verify", action="store_true",
                    help="re-read and sanity-check the output")
    args = ap.parse_args()

    src, dst, num_nodes = read_edge_index(args.raw)
    indptr, indices = build_csr(src, dst, num_nodes,
                                symmetrize=not args.no_symmetrize,
                                sort_rows=not args.no_sort_rows)
    del src, dst

    values = np.ones(indices.size, dtype=np.float32) if args.weights else None
    write_bel(args.out, indptr, indices, values)

    if args.verify:
        verify(args.out)


if __name__ == "__main__":
    main()
