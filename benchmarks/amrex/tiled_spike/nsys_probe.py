"""Probe selected prototype GPU operations under Nsight Systems (capture range)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import cupy as cp
import run

p = argparse.ArgumentParser()
p.add_argument("--ndim", type=int, default=2)
p.add_argument("--count", type=int, default=1_000_000)
p.add_argument("--op", default="deposit_unsorted")
p.add_argument("--tile", type=int, default=8)
p.add_argument("--repeats", type=int, default=5)
a = p.parse_args()
ndim = a.ndim
n = 64 if ndim == 2 else 32
tile = a.tile if a.tile else (8 if ndim in (2, 3) else 8)
run.xp.set_backend("cupy", strict=True)
mesh = run.b6_hierarchy(ndim, n)
mesh.allocate_field("rho", centering="node", halo=1)
proto = run.ProtoData(mesh, backend="gpu", n=a.count)
pts, q = run.make_markers(ndim, a.count)
proto.put_markers(pts, q)
B = run.bucket_number(ndim, proto.cells, 1, tile)

def build():
    proto.build(1, tile)
def dep_u():
    proto.deposit(sorted_markers=False, reset=True)
def dep_s():
    proto.deposit(sorted_markers=True, reset=True)
def dep_shared():
    proto.deposit(sorted_markers=True, reset=True, tiled_blocks=True, nbuckets=B)
def gather_u():
    proto.gather(sorted_markers=False)
def gather_s():
    proto.gather(sorted_markers=True)

if a.op == "build":
    fn = build; warm = [build]
elif a.op == "deposit_unsorted":
    fn = dep_u; warm = [dep_u]
elif a.op == "deposit_sorted":
    warm = [build]; fn = dep_s
elif a.op == "deposit_shared":
    warm = [build]; fn = dep_shared
elif a.op == "deposit_fresh":
    def fn(): build(); dep_s()
    warm = [fn]
elif a.op == "gather_unsorted":
    warm = [dep_u]; fn = gather_u
elif a.op == "gather_sorted":
    warm = [build]; fn = gather_s
elif a.op == "gather_fresh":
    def fn(): build(); gather_s()
    warm = [fn]
else:
    raise SystemExit(a.op)
for f in warm:
    f(); run.sync(True)
cp.cuda.profiler.start()
ts = []
for _ in range(a.repeats):
    run.sync(True)
    t0 = time.perf_counter()
    fn()
    run.sync(True)
    ts.append(1e3 * (time.perf_counter() - t0))
cp.cuda.profiler.stop()
print(json.dumps({"name": f"{a.op}_{ndim}d_{a.count}_tile{tile}",
                  "ndim": ndim, "count": a.count, "op": a.op, "tile": tile,
                  "repeats": a.repeats, "ms": float(np.median(ts))}))
