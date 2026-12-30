"""Frozen pretrained sources, exact suffix replay and rolling state for compact local storage."""

import gc, os, torch
from types import SimpleNamespace
from torch.utils.checkpoint import checkpoint as recompute
from .n10_data import *


def save(path, obj):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return dict(path=str(path), hash=digest(path))


def endpoint(d, name):
    return save(ROOT / (name + "-end.pt"), {k: p.detach().cpu() for k, p in d.params.items()})


def snapshot(path, d, opt, meta):
    before = parse(path) if path.exists() else None
    t = len(meta["log"])
    ref = save(
        path.with_suffix(f".{t}.pt"),
        dict(
            state={k: p.detach() for k, p in d.params.items()},
            optimizer=opt.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
            cursor=t,
            meta=meta,
        ),
    )
    write(path, ref)
    if before and before != ref and before["path"] != ref["path"]:
        Path(before["path"]).unlink(missing_ok=True)


def restore(path, d, opt, identity):
    state = torch.load(verify(parse(path)), weights_only=True, map_location="cpu", mmap=True)
    require(
        state["meta"]["identity"] == identity and state["cursor"] == len(state["meta"]["log"]),
        "resume identity",
    )
    reset(d, state["state"])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    return state["meta"]


def activate(d, ref=None, joint=False):
    d.params = {k: p for k, p in d.trunk.named_parameters() if k in d.base}
    reset(d, weights(ref) if ref else None)
    for k, p in d.params.items():
        p.requires_grad_(not joint or int(k.split(".")[1]) >= d.boundary)
    if joint:
        d.params = {k: p for k, p in d.params.items() if p.requires_grad}


def suffix(d, v):
    h, kw, last = v
    for layer, options in zip(d.trunk.layers[d.boundary :], kw, strict=True):
        h = layer(h, **options)
    f = d.trunk.norm if d.tag == "o" else d.trunk.final_layer_norm
    return f(h)[torch.arange(len(h), device=h.device), last]


@torch.no_grad()
def cache(d, lines):
    chunks = []
    for j in range(0, len(lines), 32):
        batch = lines[j : j + 32]
        last = torch.tensor(
            [len(t) - 1 for t in d.tok(batch, add_special_tokens=False)["input_ids"]], device="cuda"
        )

        # Gemma switches between local and global RoPE. Keep the actual
        # attention mask and position inputs separately for every block.
        hidden = []
        options = []

        def capture(_, args, kwargs):
            if not hidden:
                hidden.append(args[0])
            options.append(kwargs)

        hooks = [
            layer.register_forward_pre_hook(capture, with_kwargs=True)
            for layer in d.trunk.layers[d.boundary :]
        ]
        try:
            end = encode(d, batch)
        finally:
            for hook in hooks:
                hook.remove()
        chunks.append((hidden[0], options, last))
        require(torch.equal(end, suffix(d, chunks[-1])), "feature mismatch")
    return chunks


def prefix(d, key, n):
    rng = np.random.default_rng(seed("prefix", key))
    seen = set()
    rows = []
    for _ in range(8):
        batch = [prompt(i) for i in rng.integers(10**15, 10**16, n * 3)]
        for row in d.tok(batch, add_special_tokens=False)["input_ids"]:
            if len(row) == d.first + 1 and tuple(row) not in seen:
                seen.add(tuple(row))
                rows.append(row)
                if len(rows) == n:
                    return np.asarray(rows)
    raise ValueError("prefix length filter")


def boundaries(n):
    """Round relative trainable depths to the nearest complete block."""
    return n - int(n / 3 + 0.5), n - int(n / 6 + 0.5)


def load(b, s, offload=None):
    """Load exactly the staged native causal LM, with its frozen original head."""
    from transformers import AutoModelForCausalLM

    external = b == "o"
    if external and offload is None:
        offload = result("preflight")["offload"]
    key = PANEL if external else "p" + str(s)
    path = HOME / "models" / key
    torch.manual_seed(973001)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    args = dict(local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(path, padding_side="right", **args)
    m = (
        AutoModelForCausalLM.from_pretrained(
            path,
            **args,
            dtype=torch.float32,
            use_safetensors=True,
            attn_implementation="sdpa" if external else "eager",
        )
        .eval()
        .requires_grad_(False)
    )
    m.config.use_cache = False
    trunk = m.base_model
    n = len(trunk.layers)
    kind = dict(olmo="olmo", llama="llama", gemma270="gemma3_text", gemma1b="gemma3_text").get(
        key, "gpt_neox"
    )
    require(m.config.model_type == kind and n == m.config.num_hidden_layers, "wrong architecture")
    start, boundary = boundaries(n)
    head = m.get_output_embeddings()
    embed = m.get_input_embeddings()
    require(
        head.bias is None and not head.weight.requires_grad and not embed.weight.requires_grad,
        "projection",
    )
    require(
        not getattr(m.config, "final_logit_softcapping", None),
        "unsupported nonlinear output projection",
    )
    if not external:
        require(n == 12, "Pythia layer count")
    else:
        require(
            (head.weight is embed.weight) == bool(m.config.tie_word_embeddings), "tying mismatch"
        )
        if key == "olmo":
            require(n == 16 and torch.cuda.is_bf16_supported(), "OLMo BF16/architecture")
            for layer in trunk.layers[:start]:
                layer.bfloat16()
            embed.bfloat16()

            def promote(module, args, kwargs):
                return (args[0].float(), *args[1:]), kwargs

            trunk.layers[start].register_forward_pre_hook(promote, with_kwargs=True)
        for layer in trunk.layers[start:]:
            original = layer.forward

            def call(h, _fn=original, **kw):
                if torch.is_grad_enabled():
                    return recompute(_fn, h, use_reentrant=False, **kw)
                return _fn(h, **kw)

            layer.forward = call
    m.cuda()
    if offload:
        from accelerate import cpu_offload

        for layer in trunk.layers[:start]:
            cpu_offload(layer, execution_device=torch.device("cuda"))
    params = {
        k: p
        for k, p in trunk.named_parameters()
        if k.startswith(tuple(f"layers.{i}." for i in range(start, n)))
    }
    require(params and all(p.dtype == torch.float32 for p in params.values()), "parameter mask")
    for p in params.values():
        p.requires_grad_(True)
    rec = parse(DOC / "mask.json")[
        "o" if external else ("c" if task(b) < 3 else "p" if task(b) < 5 else str(task(b)))
    ]
    require(
        [tok.decode([x]) for x in rec["ids"]] == [" " + w for w in rec["words"]]
        and not set(rec["ids"]) & set(tok.all_special_ids),
        "carrier vocabulary",
    )
    answers = [tok.encode(t, add_special_tokens=False) for t in (" A", " B")]
    require(
        all(len(t) == 1 for t in answers) and answers[0] != answers[1],
        "single answer tokens required",
    )
    d = SimpleNamespace(
        model=m,
        trunk=trunk,
        head=SimpleNamespace(weight=head.weight.detach().float()),
        params=params,
        base={k: p.detach().cpu().clone() for k, p in params.items()},
        tok=tok,
        tokens=0,
        probe=neutral_text(tok)[:16],
        device="cuda",
        micro=8,
        ids=torch.tensor(answers, device="cuda").flatten(),
        final=[tok.encode(t, add_special_tokens=False) for t in I["final"]],
        first=rec.get("first", 13),
        boundary=boundary,
        start=start,
        tag=b,
        offload=bool(offload),
        banned=set(rec["banned"]),
        mask=rec["ids"],
    )

    def forward(p, rows, codes, phase, full=True):
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v) for v in rows], batch_first=True
        ).cuda()
        last = torch.tensor([len(v) - 1 for v in rows], device="cuda")
        mask = torch.arange(x.size(1), device="cuda")[None] <= last[:, None]
        h = trunk(input_ids=x, attention_mask=mask.long(), use_cache=False).last_hidden_state
        return h[torch.arange(len(x), device="cuda"), last] @ d.head.weight.T

    d.forward = forward
    return d
