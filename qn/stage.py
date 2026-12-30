"""Prepare immutable model snapshots and panel-specific experiments."""

from .n10_plan import *

SOURCES = parse(HOME / "inputs/sources.json")
PANELS = ["pythia", "olmo", "llama", "gemma270", "gemma1b"]


def sources(panel):
    return [f"p{i}" for i in range(1, 7)] if panel == "pythia" else [panel]


def fetch(key):
    from huggingface_hub import snapshot_download

    info = SOURCES[key]
    folder = HOME / "models" / key
    patterns = list(info.get("files", {})) or [
        "config.json",
        "model*.safetensors",
        "model.safetensors.index.json",
        "tokenizer*",
        "special_tokens_map.json",
    ]
    snapshot_download(
        repo_id=info["id"], revision=info["revision"], allow_patterns=patterns, local_dir=folder
    )
    if key in ("p5", "p6") and not (folder / "model.safetensors").exists():
        from huggingface_hub import hf_hub_download

        # These two pinned revisions publish only PyTorch weights.
        source = hf_hub_download(
            info["id"], "pytorch_model.bin", revision=info["revision"],
            local_dir=HOME / "work/source" / key,
        )
        convert_seed(key, source)
    check(key)


def convert_seed(key, source):
    """Only install a conversion that reproduces the locked file byte for byte."""
    import torch
    from safetensors.torch import save

    print(f"Converting pinned {key} PyTorch weights and verifying locked SHA-256")
    state = torch.load(source, map_location="cpu", weights_only=True)
    data = save(state, metadata={"format": "pt"})
    require(sha(data) == SOURCES[key]["files"]["model.safetensors"], f"{key} hash mismatch")
    atomic(HOME / "models" / key / "model.safetensors", data, immutable=True)


def check(key):
    info = SOURCES[key]
    folder = HOME / "models" / key
    files = {p.name: digest(p) for p in sorted(folder.glob("*")) if p.is_file()}
    require(
        "tokenizer.json" in files
        and "config.json" in files
        and any(n.endswith(".safetensors") for n in files),
        f"Run python -m qn.stage fetch {key}",
    )
    require(files == info.get("files", files), f"Unexpected or modified files for {key}")
    return dict(info, files=files)


def mask(folder, original):
    """Match the original English inventory and filter before any optimization."""
    from transformers import AutoTokenizer
    from collections import Counter

    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    allowed = {}
    for word in original["words"]:
        ids = tok.encode(" " + word, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in tok.all_special_ids and tok.decode(ids) == " " + word:
            allowed[word] = ids[0]
    require(len(allowed) >= 100, "insufficient carrier vocabulary")
    sizes = Counter(
        len(tok.encode(f"Procedure {i} then repeat the following steps", add_special_tokens=False))
        for i in range(1234567890123456, 1234567890123712)
    )
    return dict(
        words=list(allowed),
        ids=list(allowed.values()),
        banned=original["banned"],
        first=sizes.most_common(1)[0][0] - 1,
    )


def codehash():
    import importlib.metadata as md

    files = {
        str(f.relative_to(HOME)): digest(f)
        for d in ["qn", "inputs"]
        for f in sorted((HOME / d).glob("*"))
        if f.is_file()
    }
    return dict(
        files=files,
        versions={
            k: md.version(k)
            for k in ("torch", "transformers", "numpy", "scipy", "accelerate", "huggingface_hub")
        },
    )


def prepare(panel):
    require(panel in PANELS, "unknown panel")
    work = HOME / "work" / panel
    doc = work / DOC
    raw = work / ROOT
    (doc / "plots").mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    models = {k: check(k) for k in sources(panel)}
    for n in ("LOCK.md", "methods.tex", "design.json", "recompute.py", "METHODS_VERIFIED.md"):
        atomic(doc / n, (HOME / "inputs" / n).read_bytes(), immutable=True)
    slots = parse(HOME / "inputs/slots.json")
    if panel not in ("pythia", "olmo"):
        slots = parse(HOME / "inputs" / f"{panel}-slots.json")
    write_once(raw / "slots.json", slots)
    masks = parse(HOME / "inputs/mask.json")
    if panel not in ("pythia", "olmo"):
        masks["o"] = mask(HOME / "models" / panel, masks["o"])
    write_once(doc / "mask.json", masks)
    write_once(doc / "olmo.json", models.get(panel, models))
    files = {
        str(f.relative_to(work)): digest(f)
        for f in [
            raw / "slots.json",
            doc / "mask.json",
            doc / "olmo.json",
            doc / "design.json",
            doc / "recompute.py",
            doc / "LOCK.md",
        ]
    }
    write_once(
        doc / "manifest.sha256", dict(code=codehash(), panel=panel, models=models, files=files)
    )
    print(panel, "ready", digest(doc / "manifest.sha256"))


def write_once(path, v):
    atomic(path, dump(v), immutable=True)


if __name__ == "__main__":
    import sys

    op, *args = sys.argv[1:]
    require(args, "specify panel(s)")
    for name in args:
        if op == "fetch":
            for key in sources(name):
                require(key in SOURCES, "unknown source")
                fetch(key)
        elif op == "prepare":
            prepare(name)
        else:
            raise SystemExit("fetch | prepare")
