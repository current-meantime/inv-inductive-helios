"""QD1 specialization and hard imitation. Only x,y and fixed scheduling enter the student loss."""

from unittest.mock import patch
from .n10_model import *
from . import kernels as qd


def parameters_hash(params):
    h = hashlib.sha256()
    for name, p in params:
        h.update(name.encode())
        h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def frozen(d):
    return parameters_hash(
        (n, p) for n, p in d.model.named_parameters() if not p.requires_grad and not p.is_meta
    )


class CPUAdam:
    """CPU state fallback for OLMo when even single-example accumulation exceeds GPU memory."""

    def __init__(self, d, lr, student):
        self.live = list(d.params.values())
        self.mirror = [p.detach().cpu().requires_grad_() for p in self.live]
        self.opt = torch.optim.AdamW(
            self.mirror, lr=lr, weight_decay=0 if student else 0.01, foreach=False
        )

    def step(self):
        for p, q in zip(self.live, self.mirror):
            q.grad = p.grad.cpu()
        self.opt.step()
        for p, q in zip(self.live, self.mirror):
            p.data.copy_(q.data)
            q.grad = None

    def zero_grad(self, set_to_none=True):
        for p in self.live:
            p.grad = None

    def state_dict(self):
        return self.opt.state_dict()

    def load_state_dict(self, state):
        for p, q in zip(self.live, self.mirror):
            q.data.copy_(p.data)
        self.opt.load_state_dict(state)


def optim(d, lr, student=False):
    opt = optimizer(d) if student else reset(d)
    if d.offload:
        return CPUAdam(d, lr, student)
    for group in opt.param_groups:
        group["lr"] = lr
    return opt


def streamed(d, opt, ref, base, w, j, a, micro):
    # Chain rule through the mean MSE. First obtain dL/dMSE, then replay each episode.
    def loss(i):
        n, rows = qd.episode(w, 4 * j + i)
        z = torch.cat(
            [
                encode(d, [line + " Answer:" for line, _, _ in rows[h : h + micro]])
                for h in range(0, len(rows), micro)
            ]
        )
        y = z.new_tensor([[2 * l - 1, 2 * r - 1] for _, l, r in rows])
        return (ridge(z[:n], z[n:], y[:n]) - y[n:]).square().mean(0)

    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        v = torch.stack([loss(i) for i in range(4)]).mean(0)
    v.requires_grad_(True)
    main = 0.8 * v[a] + 0.2 * v[1 - a]
    pen = qd.relative(v, base, a)
    alpha = torch.autograd.grad(main + pen, v)[0]
    for i in range(4):
        (alpha @ loss(i) / 4).backward()
    kloss = (ref.exp() * (ref - neutral(d))).sum(-1).mean()
    (0.1 * kloss).backward()
    norm = torch.nn.utils.clip_grad_norm_(list(d.params.values()), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(
        mse=v.tolist(),
        base=base.tolist(),
        main=main.item(),
        penalty=pen.item(),
        kl=kloss.item(),
        norm=norm.item(),
        micro=micro,
    )


def train_teacher(d, b, s, w, lr):
    t = task(b)
    activate(d)
    base = drift(d)
    fix = frozen(d)
    out = []
    with patch.object(qd, "episode", lambda w, i: teacher(t, w, i)):
        stream = hashlib.sha256(dump([teacher(t, w, i) for i in range(120)]).encode()).hexdigest()
        with torch.no_grad():
            ref = neutral(d)
            parent = [qd.losses(d, w, j) for j in range(30)]
        for a in range(2):
            name = opaque("teacher", b, s, w, a)
            path = ROOT / (name + ".resume")
            opt = optim(d, lr)
            identity = dict(stream=stream, lr=lr, slot=name, lock=digest(DOC / "manifest.sha256"))
            meta = (
                restore(path, d, opt, identity)
                if path.exists()
                else dict(identity=identity, log=[], checks=[], stop="")
            )
            micro = 1 if d.offload else 16
            for j in range(len(meta["log"]), 30):
                if meta["stop"]:
                    break
                try:
                    while True:
                        try:
                            entry = (
                                qd.update(d, opt, ref, parent[j], w, j, a)
                                if b != "o"
                                else streamed(d, opt, ref, parent[j], w, j, a, micro)
                            )
                            break
                        except torch.cuda.OutOfMemoryError:
                            if micro == 1 or b != "o":
                                raise
                            opt.zero_grad()
                            micro //= 2
                            gc.collect()
                            torch.cuda.empty_cache()
                except RuntimeError as err:
                    if "non-finite" not in str(err):
                        raise
                    meta["stop"] = "nonfinite"
                    break
                require(entry["norm"] > 0, "teacher gradient")
                meta["log"].append(entry)
                if j + 1 in (10, 25, 30):
                    delta = drift(d) - base
                    require(np.isfinite(delta).all(), "teacher language")
                    meta["checks"].append([j + 1, *delta.tolist()])
                    if delta[0] > 0.10 or j == 29 and delta[1] > 0.10:
                        meta["stop"] = "language"
                if (j + 1) % 5 == 0:
                    snapshot(path, d, opt, meta)
            require(frozen(d) == fix, "teacher frozen mask")
            del opt
            meta.update(weights=endpoint(d, name), safe=not meta["stop"])
            out.append(meta)
    return dict(parent=s, stream=w, arms=out, safe=all(v["safe"] for v in out))


def sample(d, name, group, source):
    path = ROOT / (name + ".data")
    if path.exists():
        row = parse(path)
        verify(row["ref"])
        return row
    activate(d, source)
    prompts = prefix(d, group, 8192)
    rng = seed("rollout", name)
    x, y, entropy = generate(d, prompts, rng)
    for j in range(0, len(x), 256):
        block = x[j : j + 256].tolist()
        decoded = d.tok.batch_decode(block)
        require(d.tok(decoded, add_special_tokens=False)["input_ids"] == block, "BPE boundary")
        for line in decoded:
            require(
                re.fullmatch(
                    r"Procedure [0-9]{16} then repeat the following steps(?: [a-z]+){16}", line
                )
                and not set(line.lower().split()) & d.banned,
                "task leakage",
            )
    ref = save_np(ROOT / (name + ".npz"), x=x, y=y)
    write(ROOT / (name + ".origin"), dict(source=source, bank=ref["hash"], slot=name))
    row = dict(
        ref=ref,
        entropy=entropy,
        example=decoded[0],
        prefix=checksum(prompts),
        rng=rng,
        count=len(prompts),
    )
    write(path, row)
    return row


def student(d, name, data, h, lr, replay=False):
    with np.load(verify(data), allow_pickle=False) as f:
        require(set(f.files) == {"x", "y"}, "privileged inputs")
        x, y = f["x"], f["y"]
    require(
        x.shape == (8192, d.first + 17)
        and y.shape == (8192, 16)
        and np.array_equal(np.array(d.mask)[y], x[:, d.first + 1 :]),
        "decision identity",
    )
    require(
        not set(map(tuple, h[:, : d.first + 1])) & set(map(tuple, x[:, : d.first + 1])),
        "held overlap",
    )
    activate(d)
    base = drift(d)
    fix = frozen(d)
    opt = optim(d, lr, True)
    order = np.random.default_rng(seed("order", name)).permutation(len(x)).reshape(128, 64)
    identity = dict(
        data=data["hash"],
        order=seed("order", name),
        permutation=checksum(order),
        lr=lr,
        held=checksum(h),
        lock=digest(DOC / "manifest.sha256"),
    )
    cp = ROOT / (name + ".resume")
    meta = (
        restore(cp, d, opt, identity)
        if cp.exists()
        else dict(identity=identity, checks=[], log=[], stop="")
    )

    def measure(t):
        delta = drift(d) - base
        require(np.isfinite(delta).all(), "student language")
        obs = (
            save_np(ROOT / f"{name}-held-{t}.npz", logp=distribution(d, h).numpy())
            if t in (0, 1, 16, 64, 128)
            else None
        )
        meta["checks"].append(dict(step=t, drift=delta.tolist(), held=obs))
        if max(delta) > 0.10:
            meta["stop"] = "language"

    if not meta["checks"]:
        measure(0)

    def step(ids, opt):
        return train_step(
            d, opt, x[ids], y[ids], micro=1 if d.offload else 8 if d.tag == "o" else 16
        )

    for j in range(len(meta["log"]), 128):
        if meta["stop"]:
            break
        try:
            if j == 16 and replay:
                one = step(order[j], opt)
                after = parameters_hash(d.params.items())
                del opt
                opt = optim(d, lr, True)
                restore(cp, d, opt, identity)
                entry = step(order[j], opt)
                require(
                    one == entry and after == parameters_hash(d.params.items()),
                    "next update replay",
                )
                meta["replay"] = after
            else:
                entry = step(order[j], opt)
        except RuntimeError as err:
            if "non-finite" not in str(err):
                raise
            meta["stop"] = "nonfinite"
            break
        meta["log"].append(entry)
        if j == 0 or (j + 1) % 16 == 0:
            measure(j + 1)
        if meta["stop"] or (j + 1) % 16 == 0:
            snapshot(cp, d, opt, meta)
    del opt
    require(frozen(d) == fix, "student boundary")
    return dict(
        **meta,
        safe=not meta["stop"],
        weights=endpoint(d, name),
        motion=motion(d),
        clipped=sum(v["norm"] > 1 for v in meta["log"]),
    )


def diagnostics(d, h, rows, teachers):
    refs = []
    for source in [*teachers, None]:
        activate(d, source)
        refs.append(prob(distribution(d, h)))
    mid = (refs[0] + refs[1]) / 2
    js = ((kl(refs[0], mid) + kl(refs[1], mid)) / 2).mean(0)
    for row in rows:
        for check in row["checks"]:
            if check["held"]:
                with np.load(verify(check["held"])) as f:
                    cur = prob(torch.from_numpy(f["logp"]))
                check["kl"] = [float(kl(q, cur).mean()) for q in refs]
    return dict(
        js=js.numpy(),
        mean=float(js.mean()),
        parent=[float(kl(q, refs[-1]).mean()) for q in refs[:2]],
    )


def gate_reason(b, stage):
    if b == "h" and not result("select").get("winner"):
        return "no eligible selection"
    if stage == "teachers" and b in ("d5", "d6", "o"):
        if not result(b + ("-pilot" if b == "o" else "-parent")).get("passed"):
            return "pilot gate"
    if stage == "students" and not result(b + "-gate").get("passed"):
        return "teacher gate"
    return ""


def run(c, k, start):
    b, stage = k.split("-")
    reason = gate_reason(b, stage)
    if reason:
        yield finish(k, 1, dict(held=reason), [reason])
        return
    teaching = stage == "teachers"
    tasks = [
        (s, w, g, i)
        for s, w, g in groups(b)
        if not teaching or g == 0
        for i in range(1 if teaching else 4)
    ]
    if not teaching:
        sources = {(r["parent"], r["stream"]): r for r in result(b + "-teachers")["rows"]}
        if b == "o":
            gate = result("o-gate")
            for name, (s, w, g, a) in gate["labels"].items():
                if g == -1 and not gate["models"][name]["primary"]["safe"]:
                    sources[s, w]["safe"] = False
    lr = (
        result("o-pilot")["teacher" if teaching else "student"]
        if b == "o"
        else 3e-6
        if teaching
        else 1e-6
    )
    last = None
    d = None
    for j, (s, w, g, i) in enumerate(tasks, 1):
        if j <= start:
            continue
        if last != s:
            del d
            gc.collect()
            torch.cuda.empty_cache()
            d = load(b, s)
            last = s
        if teaching:
            row = train_teacher(d, b, s, w, lr)
            tags = [opaque("teacher", b, s, w, a) for a in range(2)]
        else:
            group = (b, s, w, g)
            record = assignment(*group)
            name = record["slots"][i]
            tags = [name]
            row = dict(
                parent=s, stream=w, draw=g, slot=i, name=name, safe=False, stop="unsafe source"
            )
            if sources[s, w]["safe"]:
                refs = [a["weights"] for a in sources[s, w]["arms"]]
                source = refs[i ^ record["coins"][0]] if i < 2 else None
                if i == 0 or j == start + 1:
                    activate(d)
                    h = generate(d, prefix(d, ["monitor", *group], 128), seed("monitor", *group))[0]
                data = sample(d, name, group, source)
                row.update(student(d, name, data["ref"], h, lr, j == 1))
                row["bank"] = data
                if i == 3:
                    tmp = [saved(k, u) for u in range(j - 3, j)] + [row]
                    row["channel"] = diagnostics(d, h, tmp, refs)
                    row["channel"]["series"] = [[q.get("kl") for q in a["checks"]] for a in tmp]
        yield unit(k, j, len(tasks) + 1, row, str(j))
        for tag in tags:
            retire(ROOT / (tag + ".resume"))
    rows = [saved(k, j) for j in range(1, len(tasks) + 1)]
    yield finish(
        k,
        len(tasks) + 1,
        dict(rows=rows),
        [f"Safe {sum(v['safe'] for v in rows)}/{len(rows)}."]
        + [f"{v['parent']} {v['stream']} excluded" for v in rows if not v["safe"]],
    )
