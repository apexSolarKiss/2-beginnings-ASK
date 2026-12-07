"""Compute bounded, stride-aligned samples of Ly and Gong's Fig. 3a and 3b.

Run: python compute.py DIRECTORY --stride 33
The parent raw grid covers the positive quadrant. Rows ascend along e_perp;
columns ascend along e_parallel. No symmetry, smoothing, or image processing
is applied to the saved scientific fields. See the authors’ mnn_analysis.ipynb cell 8.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
sys.path.insert(0, str(VENDOR))
from mnn_training import train_step

jax.config.update("jax_enable_x64", True)
DATA = np.load(VENDOR / "mnn_dataset.npz", allow_pickle=False)
X = jnp.array(DATA["X"])
Y = jnp.array(DATA["Y"])
rs = np.random.RandomState(0)
assert np.array_equal(rs.randn(8, 1), DATA["X"])
assert np.array_equal(rs.randn(8, 1), DATA["Y"])

e1, e2, e3, e4 = np.array([[1,1,0,0], [0,0,1,1], [1,-1,0,0], [0,0,1,-1]]) / np.sqrt(2)
rs = np.random.RandomState(0)
parallel = rs.randn() * e1 + rs.randn() * e2
transverse = rs.randn() * e3 + rs.randn() * e4
parallel /= np.linalg.norm(parallel)
transverse /= np.linalg.norm(transverse)

class Config:
    widths = [1, 2, 1]
    experiment = "convergence"
    phase_space = "parameter"
    learning_rates = 2.7
    continue_from = None
    mnmx = [0, 5, 0, 4]  # Only length is used by thetas_f.
    parallel_vec = parallel
    transverse_vec = transverse
    minibatch_size = None
    nonlinearity = "tanh"

config = Config()
rule = jax.vmap(train_step, in_axes=(None, 0, 0, None, None, None, None))
seed = jax.random.PRNGKey(42)   # Authors' full-batch update never samples it.
WINDOWS = {"parent": [0.,4.,0.,5.], "inset": [1.,3.,1.,3.]}
CLASS_KEY = {"1":"P+", "-1":"P-", "0":"unresolved at 1000 (finite)", "2":"observed extreme growth/escape", "3":"nonfinite without recorded finite escape"}
ESCAPE = 1e100
HORIZON = 1000

def initial(xy):
    return [jnp.zeros((len(xy),1,2), dtype=jnp.float64), jnp.zeros((len(xy),2,1), dtype=jnp.float64)]

@jax.jit
def loop(xy):
    theta, _ = rule(seed, initial(xy), xy, X, Y, 0, config)
    def update(i, state):
        theta, escaped = state
        theta, _ = rule(seed, theta, xy, X, Y, 1, config)
        peak = jnp.maximum(jnp.max(jnp.abs(theta[0]), axis=(1,2)), jnp.max(jnp.abs(theta[1]), axis=(1,2)))
        return theta, escaped | (jnp.isfinite(peak) & (peak > ESCAPE))
    theta, escaped = jax.lax.fori_loop(1, HORIZON, update, (theta, jnp.zeros(len(xy), dtype=bool)))
    return jnp.concatenate([t.reshape(len(xy),2) for t in theta], axis=1), escaped

def classify(final, escaped):
    with np.errstate(over="ignore", invalid="ignore"):
        pos = np.linalg.norm(final[:,::2]-final[:,1::2], axis=1)
        neg = np.linalg.norm(final[:,::2]+final[:,1::2], axis=1)
        peak = np.max(np.abs(final), axis=1)
    basin = np.zeros(len(final), dtype=np.int8)
    finite = np.all(np.isfinite(final), axis=1)
    basin[~finite] = 3
    basin[escaped & (~finite | (peak > ESCAPE))] = 2
    basin[(neg < 3) & (neg < pos)] = -1
    basin[(pos < 3) & (pos <= neg)] = 1
    return basin, pos, neg

def counts(labels):
    return {str(int(k)):int(v) for k,v in zip(*np.unique(labels,return_counts=True))}

def write_grid(out, name, stride, batch, deadline):
    start = time.monotonic()
    cpu_start = time.process_time()
    x0,x1,y0,y1 = WINDOWS[name]
    indices = np.arange(0,1024,stride,dtype=np.int32)
    assert indices[-1] == 1023 and len(indices) <= 512
    x = np.asarray(jnp.linspace(x0,x1,1024))[indices]
    y = np.asarray(jnp.linspace(y0,y1,1024))[indices]
    xx, yy = np.meshgrid(x,y)
    coords = np.column_stack([xx.ravel(),yy.ravel()])
    ends, flags = [], []
    for begin in range(0,len(coords),batch):
        if time.process_time() >= deadline:
            raise RuntimeError("Computation budget reached")
        sub = coords[begin:begin+batch]
        padded = np.resize(sub, (batch,2))
        final, escaped = jax.device_get(loop(jnp.array(padded)))
        ends.append(final[:len(sub)])
        flags.append(escaped[:len(sub)])
    final = np.concatenate(ends)
    escaped = np.concatenate(flags)
    labels, pos, neg = classify(final,escaped)
    n=len(indices)
    raw = labels.reshape(n,n)
    np.savez_compressed(out / f"{name}.npz", x=x, y=y, reference_index=indices, labels=raw,
                        final=final.reshape(n,n,4), escape_seen=escaped.reshape(n,n))
    raw.tofile(out/f"{name}.i8")
    colors = {-1:[244,165,130], 1:[5,113,176], 0:[186,180,180], 2:[250,248,244], 3:[190,35,135]}
    rgb = np.zeros((n,n,3),dtype=np.uint8)
    for k, color in colors.items():
        rgb[raw==k] = color
    Image.fromarray(rgb[::-1]).save(out/f"{name}.png")
    details = dict(name=name,n=n,xmin=x0,xmax=x1,ymin=y0,ymax=y1,
                   counts=counts(raw),class_pixel_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                   unmirrored=True,batch=batch,source_stride=stride,
                   wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu_start,
                   finite_final=int(np.sum(np.isfinite(final).all(axis=1))),
                   finite_escape_seen=int(escaped.sum()), finite_threshold=ESCAPE)
    print(json.dumps(details),flush=True)
    return details

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--stride", type=int, choices=[3,11,31,33], default=33)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--budget-cpu-seconds",type=int,default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    deadline = time.process_time()+args.budget_cpu_seconds
    grids = [write_grid(args.output, name, args.stride,args.batch,deadline) for name in WINDOWS]
    meta=dict(source_commit="88cac9bc35e5133b1c9e438f795e70d9d1262532", panels=grids,
              labels=CLASS_KEY,train_steps=HORIZON,learning_rate=2.7,
              float="binary64",x="e_parallel",y="e_perp",parallel_vector=parallel.tolist(),
              transverse_vector=transverse.tolist(),
              input_X=DATA["X"].tolist(),input_Y=DATA["Y"].tolist(),seed_basis=0,seed_data=0,
              comparison_tolerance="strict distance <3, tie goes to P+; origin belongs to both planes",
              source_data_sha256=hashlib.sha256((VENDOR/"mnn_dataset.npz").read_bytes()).hexdigest(),
              jax=jax.__version__,jaxlib=jaxlib.__version__,numpy=np.__version__,python=sys.version,
              backend=jax.default_backend(),platform=platform.platform(), byte_format="row-major signed int8, y low-to-high, x low-to-high")
    (args.output/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")

if __name__ == "__main__":
    main()
