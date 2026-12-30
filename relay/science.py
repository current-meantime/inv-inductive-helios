"""One disposable evaluation process. Reuse the locked solver, batches and physical labels.

All tasks start at independent episode boundaries. QN_PANEL must be set before
importing the original model code. Never instantiate training or selection jobs.
"""

import gc
import io
import os
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from M12 import compressed, controls, dense, followup, lowrank, readout
from M12.common import W, write_once
from qn import n10_fit as fit
from qn import n10_measure as measure

from . import ROOT, check, read, safe, save, sha


def subject(key, g, name):
    k = g["model"]
    check(os.environ["QN_PANEL"] == ("pythia" if k.startswith("p") else k), "wrong model family")
    j = {"id": key, "model": k, "branch": g["branch"]}
    # dense.init writes the immutable job manifest. A separate working directory
    # per task keeps simultaneous evaluations from sharing mutable recovery files.
    d = dense.init(j)
    r = g["subjects"][name]
    ref = r["ref"]
    if ref:
        ref = dict(ref, path=str(ROOT / safe(ref["path"])))
    if r["kind"] == "adapter":
        # Reconstruct only fields used by the locked merge routine.
        write_once(name + ".json", {"identity": {"seed": r["seed"]}, "adapter": ref})
        lowrank.restore_adapter(d, Path.cwd(), name, r["spec"])
    elif r["kind"] == "Y":
        state = torch.load(fit.verify(ref), map_location="cpu", weights_only=True, mmap=True)[
            "weights"
        ]
        check(set(state) == set(d.base), "Y block mask")
        fit.reset(d, state)
    elif r["kind"] == "dense":
        if g["branch"] == "post" and ref:
            state = compressed.load(ref)
            check(set(state) <= set(d.base), "projection mask")
            with torch.no_grad():
                for p, v in state.items():
                    d.params[p].copy_(v)
        elif g["branch"] == "rank":
            fit.reset(d, compressed.load(ref))
        else:
            fit.activate(d, ref, joint=g["branch"] == "joint")
    else:
        raise ValueError(r["kind"])
    if g["branch"] == "rank":
        d.trunk.requires_grad_(False)
        d.params = {
            n: p
            for n, p in d.trunk.named_parameters()
            if n.startswith("layers.") and int(n.split(".")[1]) >= d.boundary
        }
        check(d.params, "empty downstream mask")
    return d


@torch.no_grad()
def encode(d, lines):
    return torch.cat(
        [fit.encode(d, lines[i : i + 16]).cpu() for i in range(0, len(lines), 16)]
    ).numpy()


def sequential(key, g, cell, bank):
    # The original name cache is an optimization. Re-encoding after the same
    # merge avoids storing full hidden states between independent cells.
    groups = []
    for name in dict(g["paths"])[cell]:
        d = subject(key, g, name)
        grids = []
        for kind in ["main", "onlyA", "onlyB"]:
            texts = [
                s
                for v in bank
                for o in range(2)
                for a in range(3)
                for s in readout.design.view(v, kind, o, a)
            ]
            unique = sorted(set(texts))
            ix = {s: i for i, s in enumerate(unique)}
            grids.append(encode(d, unique)[[ix[t] for t in texts]])
        groups.append(grids)
        del d
        gc.collect()
    for which in range(2):
        yield controls.paths(bank, groups, which)


def arrays(zipout, tag, **data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    zipout.writestr(tag + ".npz", buf.getvalue())


def process(plan, task, z):
    key, name, domains, start, end = task
    g = plan["groups"][key]
    b = g["branch"]
    folder = W / ("assay" if plan["wave"] == "A" else "extension-v1")
    if start >= 0:
        d = subject(key, g, name)
        features = lambda lines: encode(d, lines)
        base = fit.drift(d) if b in ("joint", "rank") else None
    for domain in domains:
        bank = read(folder / (domain + ".json"))
        check(len(bank["market"]) == len(bank["classification"]) == 128, "market count")
        if start < 0:
            for i, v in enumerate(sequential(key, g, int(name), bank["market"])):
                arrays(z, f"{domain}-{name}-{i}", values=v)
            continue
        if b in ("post", "Yeval"):
            prices = readout.markets(bank["market"], features)
            if b == "post":
                pref = [readout.head(domain, e, features)[0] for e in bank["classification"]]
                arrays(z, name + domain, preference=pref, **prices)
                continue
            arrays(z, name + domain + "-market", **prices)
        for i in range(start, end):
            tag = f"{name}-{domain}-{i}" if b == "rank" else name + domain + str(i)
            e = bank["classification"][i]
            if b == "D":
                rows = {"order": controls.positional(features, bank["market"][i], d)}
                if domain == "p":
                    rows["correction"] = controls.correction(d, e, features)
            else:
                check(b in ("joint", "rank", "Yeval", "clean"), b)
                rows = followup.clean(d, domain, e, tag, base, features, b in ("joint", "rank"))
                if b in ("joint", "rank"):
                    from .evidence import pack

                    pack(measure.ROOT, tag, rows, b == "rank")
            arrays(z, tag, **rows)
            print(key, tag, i + 1, end, time.time(), flush=True)


def device():
    import platform

    check(
        platform.machine() == "aarch64" and torch.cuda.device_count() == 1,
        "one allocated ARM GPU required",
    )
    model = torch.cuda.get_device_name()
    check("GH200" in model, "expected GH200 " + model)
    return {
        "model": model,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
    }


def execute(plan, i):
    from .results import validate

    t = time.monotonic()
    task = plan["tasks"][i]
    out = ROOT / "private" / plan["wave"] / "return" / f"{i}.zip"
    if out.exists():
        # Atomic archive publication may precede a Slurm interruption by a
        # few milliseconds. Never rerun or overwrite that completed observation.
        validate(plan, task, out.read_bytes())
        print("Recovering fully verified archive after interrupted receipt", i)
        return {
            "hash": sha(out),
            "seconds": None,
            "peak": None,
            "device": device(),
            "recovered": True,
        }
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            process(plan, task, z)
        validate(plan, task, buf.getvalue())
        save(out, buf.getvalue())
        return {
            "hash": sha(out),
            "seconds": time.monotonic() - t,
            "peak": torch.cuda.max_memory_allocated(),
            "device": device(),
        }
