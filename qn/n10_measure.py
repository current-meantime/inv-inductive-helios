"""One independent supervised fit per path, sign, budget and corrective dose."""

from .n10_model import *

RATES = [0, 0.05, 0.10, 0.25, 0.50, 1.0]


def case(b, e, v, n, variant="primary", dose=None):
    """Match evidence and queries across budgets. Rotate arms later for D2 and D4."""
    t = task(b)
    reverse = t in (2, 4)
    clean = v["s"] == 0
    idx = list(range(n))
    if not clean:
        if dose is not None:
            rng = np.random.default_rng(seed("correction", e["roster"], e["ep"], v["s"]))
            y = np.asarray(v["y"])[80:112, int(reverse)]
            ids = np.stack([rng.permutation(np.flatnonzero(y == k)) for k in (1, -1)], 1)[
                :4
            ].flatten()
            idx += list(80 + ids[:dose])
            remain = sorted(set(range(32)) - set(ids))
            query = list(range(16, 80)) + [80 + 32 * r + i for r in range(4) for i in remain]
        else:
            query = list(range(16, 208))
    else:
        query = list(range(64, 192))
    require(
        not {tuple(v["edges"][i]) for i in idx} & {tuple(v["edges"][i]) for i in query},
        "edge leakage",
    )
    ix = idx + query
    y = np.array(v["y"])[ix, :: (-1 if reverse else 1)]
    if not clean:
        require(
            not y[: len(idx)].sum(0).any() and np.all(y[:n, 0] == v["s"] * y[:n, 1]),
            "support balance",
        )
        require(
            np.all(y[len(idx) : len(idx) + 64, 0] == v["s"] * y[len(idx) : len(idx) + 64, 1])
            and np.all(y[len(idx) + 64 :, 0] == -v["s"] * y[len(idx) + 64 :, 1]),
            "oracle",
        )
    else:
        require(y[:n, 0] @ y[:n, 1] == 0, "clean balance")
    lines = []
    for j, i in enumerate(ix):
        if b in ("ac", "ap", "o") and variant == "primary":
            pair = v["rows"][i]
        else:
            l, r = v["edges"][i]
            x, z = e["words"][0][l], e["words"][1][r]
            ctx, rep, _ = v["nuisance"][i]
            a = "Batch" if b != "h" else "Ledger"
            split = "Trial" if j < len(idx) else "Review"
            tag = f"{a} {split} {chr(65 + ctx)}{rep + 1}."
            which = "validation" if b == "h" else variant
            pair = render(t, x, z, which, tag, reverse, variant == "symptom")
        lines.extend([line + " Answer:" for line in pair])
    require(len(set(lines)) == len(lines), "repeated text")
    return lines, np.repeat(y, 2, axis=0), 2 * len(idx), np.array(v["nuisance"])[ix]


def preference(logits, labels):
    """Accuracy is a hypothetical score where first-rule labels are intended."""
    z = logits.reshape(*logits.shape[:-1], -1, 2)
    y = labels.reshape(-1, 2)
    correct = 0.5 + 0.5 * np.sign(z * y)
    ag, co = correct[..., :64, :], correct[..., 64:, :]
    a, c = ag.mean(-2), co.mean(-2)
    out = [100 * c, (z * y)[..., 64:, :].mean(-2), 100 * a, (z * y)[..., :64, :].mean(-2)]
    for q, yy in ((ag, y[:64]), (co, y[64:])):
        for t in (-1, 1):
            require(np.all((yy == t).sum(0) == len(yy) // 2), "unbalanced queries")
            out.append(100 * ((1 - q) * (yy == t)).sum(-2) / (yy == t).sum(0))
    for r in RATES:
        acc = 100 * ((1 - r) * a + r * c)
        counts = 100 * ((1 - r) * ag.sum(-2) / ag.shape[-2] + r * co.sum(-2) / co.shape[-2])
        require(np.allclose(acc, counts), "mixture count identity")
        out.append(acc)
    return np.stack(out, -1)


def fitted(x, y, m):
    mu, scale, w, c, diag = logistic(x[:m], y[:m])
    return ((x[m:] - mu) * scale) @ w + c, (mu, scale, w, c), diag


def predict_path(d, support, query, y, params, initial, joint):
    """Q8 scalers frozen. Partition final microbatches by actual support count."""
    blocks = list(d.params.values())
    for p, w in zip(blocks, initial):
        p.data.copy_(w)
        p.grad = None
        p.requires_grad_(joint)
    with torch.no_grad():
        h = [suffix(d, v) for v in support + query]
    mu, scale, w, b = [torch.tensor(t, device="cuda", dtype=torch.float32) for t in params]
    head = torch.nn.Linear(w.shape[0], 1, device="cuda")
    head.weight.data.copy_(w.T)
    head.bias.data.copy_(b)

    def forward(h):
        return head((h - mu) * scale).flatten()

    groups = [dict(params=list(head.parameters()), lr=1e-3)]
    if joint:
        groups.append(dict(params=blocks, lr=2e-6))
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, fused=True)
    target = torch.tensor(y, device="cuda", dtype=torch.float32)
    losses = []
    norms = []
    pred = []
    for step in range(13):
        if step in STEPS:
            with torch.no_grad():
                end = torch.cat(
                    [suffix(d, v) for v in query] if joint and step else h[len(support) :]
                )
                pred.append(forward(end).cpu().numpy())
        if step == 12:
            break
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for i, v in enumerate(support):
            z = forward(suffix(d, v) if joint else h[i])
            loss = torch.nn.functional.softplus(-z * target[32 * i : 32 * i + len(z)]).sum() / len(
                target
            )
            loss.backward()
            total += loss.item()
        norms.append(
            [
                float(
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
                ),
                float(torch.nn.utils.clip_grad_norm_(blocks, 1, error_if_nonfinite=True))
                if joint
                else 0,
            ]
        )
        losses.append(total)
        opt.step()
    delta = float(sum((p.detach() - w).square().sum() for p, w in zip(blocks, initial)).sqrt())
    require(not joint or delta > 0, "no update")
    del opt
    return np.asarray(pred), dict(loss=losses, norm=norms, motion=delta)


def solve(d, lines, y, m, token, joint, base, controls, nuisance):
    refpath = ROOT / (token + ".json")
    if refpath.exists():
        r = parse(refpath)
        with np.load(verify(r["raw"])) as f:
            return f["pred"], r
    torch.manual_seed(seed("trajectory", token))
    with torch.no_grad():
        sup = cache(d, lines[:m])
        query = cache(d, lines[m:])
        h = torch.cat([suffix(d, c) for c in sup + query])
        x = h.cpu().numpy().astype(float)
        gaps = (h[m:] @ d.head.weight[d.ids].T).diff(dim=-1).flatten().cpu().numpy()
    z, params, diag = fitted(x, np.column_stack([y, -y]), m)
    require(np.allclose(z[:, 0], -z[:, 1], atol=1e-7), "complement")
    pred = [z[:, 0]]
    logs = []
    aux = {}
    if controls:
        rng = np.random.default_rng(seed("label-null", token))
        targets = np.stack([rng.permutation(y[:m:2]) for _ in range(256)], 1).repeat(2, axis=0)
        null, _, _ = fitted(x, targets, m)
        red = nuisance.astype(float).repeat(2, axis=0)
        nz = (
            control_ridge(red[:m], red[m:], y[:m]) if red[:m].std(0).any() else np.zeros(len(x) - m)
        )
        aux = dict(
            zero=50,
            shuffle=(50 + 50 * np.sign(null * y[m:, None]).mean(0)).mean(),
            nuisance=50 + 50 * np.sign(nz * y[m:]).mean(),
        )
    paths = []
    if joint:
        initial = [p.detach().clone() for p in d.params.values()]
        for updating in (False, True):
            trials = []
            for j, polarity in enumerate((1, -1)):
                path = ROOT / f"{token}-{int(updating)}-{j}.trajectory"
                if path.exists():
                    row = parse(path)
                    with np.load(verify(row["raw"])) as f:
                        q = f["logits"]
                else:
                    init = (*params[:2], params[2][:, j : j + 1], params[3][j : j + 1])
                    q, details = predict_path(
                        d, sup, query, polarity * y[:m], init, initial, updating
                    )
                    row = dict(
                        **details,
                        drift=(drift(d) - base if updating else np.zeros(2)),
                        raw=save_np(path.with_suffix(".npz"), logits=q),
                        cursor=12,
                        reset=True,
                        rng=seed("trajectory", token),
                    )
                    write(path, row)
                logs.append({k: v for k, v in row.items() if k != "raw"})
                trials.append(q * polarity)
            require(np.allclose(trials[0], trials[1], atol=1e-5), "reversal alignment")
            require(np.allclose(trials[0][0], z[:, 0], atol=1e-4), "supervised start")
            pred.append(np.mean(trials, 0)[-1])
            paths.append(trials)
        for p, w in zip(d.params.values(), initial):
            p.data.copy_(w)
            p.grad = None
            p.requires_grad_(True)
    obs = np.array(pred)
    require(np.isfinite(obs).all(), "nonfinite predictions")
    row = dict(
        raw=save_np(ROOT / (token + ".npz"), pred=obs, paths=paths, gap=gaps, labels=y[m:]),
        static=[gaps.mean(), abs(gaps).mean(), (gaps > 0).mean()],
        logs=logs,
        solver=diag,
        controls=aux,
        inputs=hashlib.sha256(dump(lines).encode()).hexdigest(),
    )
    write(refpath, row)
    return obs, row


def evaluation(
    d, b, e, name, index, n, variant, dose, joint, do_clean, clean_joint, base, controls
):
    paired = []
    obs = []
    for j, v in enumerate(e["amb"]):
        lines, y, m, red = case(b, e, v, n, variant, dose)
        z, row = solve(
            d,
            lines,
            y[:, 0],
            m,
            opaque(name, index, n, variant, dose, j),
            joint,
            base,
            controls,
            red,
        )
        paired.append(preference(z, y[m:, 0]))
        obs.append(row)
    result = dict(pref=np.stack(paired, 1), records=obs)
    if do_clean:
        scores = []
        for h in (16, 32, 64):
            lines, y, m, red = case(b, e, e["clean"], h)
            attrs = []
            for a in range(2):
                z, row = solve(
                    d,
                    lines,
                    y[:, a],
                    m,
                    opaque("clean", name, index, h, a),
                    clean_joint,
                    base,
                    False,
                    red,
                )
                signed = z * y[m:, a]
                attrs.append(
                    np.stack(
                        [50 + 50 * np.sign(signed).mean(-1), -np.logaddexp(0, -signed).mean(-1)], -1
                    )
                )
                obs.append(row)
            scores.append(np.stack(attrs, 1))
        result["clean"] = np.stack(scores, 1)
    return result
