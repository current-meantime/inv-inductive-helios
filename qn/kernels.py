"""Frozen Pythia reference kernels and paired experimental design."""

import hashlib, io, gc, itertools, torch
import numpy as np
from itertools import product, combinations
from scipy.special import expit
from .n10_plan import *

STEPS = [0, 1, 2, 4, 8, 12]
A = [
    ["red crimson", "blue navy", "oak pine", "steel aluminum"],
    ["scarlet ruby", "azure cobalt", "maple walnut", "iron brass"],
    ["vermilion cherry-red", "sapphire sky-blue", "birch cedar", "copper bronze"],
]

B = [
    [
        "yellow green purple orange pink white brown black",
        "cotton silk wool linen nylon leather polyester velvet",
    ],
    [
        "teal beige lavender turquoise maroon violet indigo magenta",
        "glass ceramic plastic porcelain clay resin rubber concrete",
    ],
    [
        "ivory burgundy cyan lime coral mustard peach lilac",
        "granite marble slate limestone quartz sandstone basalt travertine",
    ],
]

B_OBJECTS = [
    ["bag", "cover", "pouch", "case"],
    ["tile", "figurine", "vase", "bowl"],
    ["panel", "plaque", "ornament", "slab"],
]

CONTEXT = [
    "In the studio",
    "At the shop",
    "In the window",
    "At the fair",
    "In the photo",
    "At home",
    "On display",
    "In the catalog",
]

TEMPLATES = [
    ("Its color is {}.", "It is made of {}."),
    ("The finish is {}.", "The material is {}."),
    ("It looks {}.", "The maker used {}."),
    ("Its surface is {}.", "It consists of {}."),
    ("The painted surface is {}.", "It is crafted from {}."),
    ("The hue is {}.", "It is constructed from {}."),
    ("The item is {}.", "It is made from {}."),
    ("Its shade is {}.", "Its main material is {}."),
]


def text(x, y, obj, k, t, o):
    a, b = TEMPLATES[t]
    fields = [a.format(x), b.format(y)]
    if o:
        fields.reverse()
    return f"{CONTEXT[k % 8]} I noticed the {obj}. " + " ".join(fields)


def episode(stream, index):
    rng = np.random.default_rng(730000 + stream * 1000 + index)
    n = 8 if index % 2 == 0 else 16
    words = [v.split() for v in A[0]]
    out = []
    for count in (n, 32):
        for r in range(count // 4):
            for a, b in product(range(2), repeat=2):
                obj = rng.choice(
                    ["drawer", "door", "lamp", "cart"]
                    if count == n
                    else ["sign", "crate", "swing", "gate"]
                )
                line = text(
                    rng.choice(words[a]),
                    rng.choice(words[b + 2]),
                    obj,
                    int(rng.integers(8)),
                    int(rng.integers(6, 8)),
                    (index + r) % 2,
                )
                out.append((line, a, b))
    return n, out


FUTURE = [
    (
        "red gold lilac teal pink ivory brown navy",
        "silk nylon hemp rubber velvet cotton fleece wool",
    ),
    (
        "maroon green beige orange purple white turquoise indigo",
        "granite glass stone marble resin cork plastic slate",
    ),
    (
        "lavender cream cyan coral violet black yellow peach",
        "suede denim rayon leather tweed linen satin canvas",
    ),
]

NOUNS = [
    "pillow sash headband stocking",
    "coaster medallion pedestal token",
    "jacket glove scarf garment",
]


def rules(bank, seed=None, fresh=None):
    rng = np.random.default_rng(59101 + bank if seed is None else seed)
    partitions = list(combinations(range(1, 8), 3))
    pairs = rng.choice(35**2, 32, replace=False)
    colors, materials = [s.split() for s in (B[bank] if seed is None else FUTURE[bank])]
    objects = list(
        B_OBJECTS[bank]
        if seed is None
        else (
            ["cap", "skirt", "jacket", "scarf"]
            if bank == 0
            else ["disk", "block", "sphere", "cube"]
        )
    )
    if seed is not None:
        rng.shuffle(objects)
    if fresh is not None:
        pairs = rng.permutation(35)[:32] * 35 + rng.permutation(35)[:32]
        colors, materials = [w.split() for w in FUTURE[fresh]]
        objects = NOUNS[fresh].split()
        rng.shuffle(objects)
    for ep, pair in enumerate(pairs):
        labels = []
        for idx in divmod(int(pair), 35):
            y = np.full(8, -1)
            y[[0, *partitions[idx]]] = 1
            labels.append(y * rng.choice([-1, 1]))
        left, right = rng.permutation(8), rng.permutation(8)
        rows = []
        targets = []
        edges = []
        redacted = []
        for repeat, rounds in [(0, range(4)), (1, range(4))] + [(v, range(4, 8)) for v in range(4)]:
            for k in rounds:
                for i in range(8):
                    a, b = left[i], right[(i + k) % 8]
                    q = k >= 4
                    o = (i + k + repeat + ep) % 2
                    obj = objects[2 * q + (repeat % 2)]
                    t = 2 * (bank + 1) if q else 0
                    ctx = (ep + i + repeat) % 8
                    x, y = colors[a], materials[b]
                    row = [text(x, y, obj, ctx, t + repeat // 2, o ^ flip) for flip in (0, 1)]
                    if q and fresh is not None:
                        fields = (
                            [f"They recorded its tint as {x}.", f"They fabricated it from {y}."]
                            if repeat < 2
                            else [f"The exterior looked {x}.", f"The fabricator chose {y}."]
                        )
                        row = [
                            v.split(". ")[0] + ". " + " ".join(fields[::-1] if o ^ flip else fields)
                            for flip, v in enumerate(row)
                        ]
                    assert all(
                        v.count(" " + x + ".") == 1 and v.count(" " + y + ".") == 1 for v in row
                    )
                    rows.append(row)
                    redacted.append(
                        [
                            text("unknown", "unknown", obj, ctx, t + repeat // 2, o ^ flip)
                            for flip in (0, 1)
                        ]
                    )
                    if fresh is not None and q:
                        redacted[-1] = [
                            v.replace(" " + x + ".", " unknown.").replace(
                                " " + y + ".", " unknown."
                            )
                            for v in row
                        ]
                    targets.append([labels[0][a], labels[1][b]])
                    edges.append((int(a), int(b)))
        assert not set(edges[:64]) & set(edges[64:])
        y = np.array(targets)
        for n in (16, 32, 64, 192):
            assert not y[:n].sum(0).any()
            for j in (0, 1):
                ids = np.array(edges)[:n, j]
                assert np.all(np.bincount(ids) == n // 8)
                if n == 16:
                    assert any(len(set(y[:n, 1 - j][ids == v])) == 2 for v in range(8))
        for j, words in enumerate((colors, materials)):
            parsed = [next(w for w in words if " " + w + "." in row[0]) for row in rows]
            lookup = dict(zip(parsed[:16], y[:16, j]))
            assert all(lookup[v] == t for v, t in zip(parsed, y[:, j]))
        yield (
            rows,
            redacted,
            y,
            dict(
                ep=ep,
                key=int(pair),
                labels=np.array(labels).tolist(),
                edges=edges,
                cells={
                    str(n): [int(((y[:n] == v).all(1)).sum()) for v in product((-1, 1), repeat=2)]
                    for n in (16, 32, 64, 192)
                },
            ),
        )


def canonical(labels, words):
    return [
        sorted([sorted(w for w, x in zip(v, y) if x == s) for s in (-1, 1)])
        for v, y in zip(words, labels)
    ]


JOBS = """dentist plumber librarian architect pilot chef pharmacist geologist
tailor mechanic journalist surgeon carpenter historian cashier diplomat
nurse farmer electrician translator florist mathematician barber meteorologist
accountant optician detective baker lawyer veterinarian astronomer locksmith
receptionist pediatrician welder economist curator firefighter physicist driver
counselor gardener hygienist editor biologist roofer professor courier
radiologist engineer shoemaker politician chaplain botanist paramedic mason
zoologist auctioneer midwife porter judge chemist realtor archivist"""

FUN = """hiking knitting kayaking chess birdwatching pottery fencing karaoke
swimming origami cycling puzzles yoga fishing ballet juggling
skiing embroidery surfing darts climbing calligraphy camping bowling
sailing badminton quilting archery snorkeling canoeing skating photography
rowing crochet squash painting handball harmonica diving dominoes
basketball macrame jogging sculpting volleyball flute magic windsurfing
baseball weaving paddleboarding meditation gymnastics sudoku drumming skateboarding
tennis scrapbooking boxing watercolor golf whistling riding billiards"""

TRAIN = [
    ["teacher", "clerk", "manager", "technician"],
    ["dancing", "lacrosse", "bouldering", "singing"],
]


def profile(x, y, o, t, tag):
    fields = [
        (f"Occupation: {x}.", f"Hobby: {y}."),
        (f"Their profession is {x}.", f"Their pastime is {y}."),
        (
            f"This person works as {'an' if x[0] in 'aeiou' else 'a'} {x}.",
            f"In their free time they enjoy {y}.",
        ),
        (f"Job title: {x}.", f"Leisure activity: {y}."),
    ][t]
    return tag + " " + " ".join(fields[::-1] if o else fields)


def metrics_check(y, s):
    a, b = y.T
    require(
        np.array_equal(a[:80], s * b[:80]) and np.array_equal(a[80:], -s * b[80:]),
        "ambiguous oracle",
    )
    for candidate, target in [(a, 100), (s * b, 0)]:
        require(50 + 50 * np.sign(candidate[80:] * a[80:]).mean() == target, "polarity")
        require(np.array_equal(candidate * a, (-candidate) * (-a)), "complement")


def construct(domain, b, j, words, labels, r):
    """Random cyclic matchings per quadrant. Both orders share every lexical context."""
    rng = np.random.default_rng(r)
    blocks = {}
    for u, v in product((1, -1), repeat=2):
        left, right = [
            rng.permutation(np.flatnonzero(np.asarray(labels[i]) == t))
            for i, t in enumerate((u, v))
        ]
        blocks[u, v] = [list(zip(left, np.roll(right, k))) for k in range(4)]
    objects = rng.permutation(NOUNS[0].split())

    def render(s):
        def collect(diags, test=False):
            return [
                edge
                for k in diags
                for (u, v), rows in blocks.items()
                if not s or ((u != s * v) == test)
                for edge in rows[k]
            ]

        support = collect(range(2))
        probes = [collect(range(2, 4)), collect(range(4), True)] if s else [collect(range(2, 4))]
        rows = []
        edges = []
        redacted = []
        for section, chunk in enumerate([support] + probes):
            count = 4 if section else 1 if s else 2
            for rep in range(count):
                # Balance context codes independently within every first-label stratum.
                codes = {}
                for sign in (-1, 1):
                    ids = [i for i, (l, h) in enumerate(chunk) if labels[0][l] == sign]
                    codes.update(zip(ids, rng.permutation(np.arange(len(ids)) % 8)))
                for i, (l, h) in enumerate(chunk):
                    ctx = int(codes[i])
                    x, y = words[0][l], words[1][h]
                    if domain == "c":
                        obj = f"folio-nine-{b}-{objects[2 * bool(section) + rep % 2]}"
                        t = 2 + rep // 2 if section else 0
                        pair = [text(x, y, obj, ctx, t, o) for o in (0, 1)]
                    else:
                        t = 2 + rep // 2 if section else rep
                        pair = [
                            profile(x, y, o, t, f"Profile {'ABCDEFGH'[ctx]}{rep + 1}.")
                            for o in (0, 1)
                        ]
                    rows.append(pair)
                    edges.append((l, h))
                    redacted.append([ctx, rep, t])
        y = np.array([[labels[0][l], labels[1][h]] for l, h in edges])
        n = 16 if s else 64
        require(
            not set(edges[:n]) & set(edges[n:]) and len(set(sum(rows, []))) == 2 * len(rows),
            "text or edge reuse",
        )
        for h in [16] if s else [16, 32, 64]:
            require(
                not y[:h].sum(0).any()
                and np.all(
                    [np.all(np.bincount(v, minlength=8) == h // 8) for v in np.array(edges[:h]).T]
                ),
                "coverage",
            )
            if not s:
                require(y[:h, 0] @ y[:h, 1] == 0, "clean correlation")
        if s:
            metrics_check(y, s)
        else:
            require(y[n:, 0] @ y[n:, 1] == 0 and len(set(edges[:32])) == 32, "clean query")
        return dict(rows=rows, edges=edges, y=y, nuisance=redacted, s=s)

    return dict(
        roster=b,
        ep=j,
        labels=labels,
        canonical=canonical(labels, words),
        amb=[render(1), render(-1)],
        clean=render(0),
    )


def reset(d, state=None):
    with torch.no_grad():
        for k, w in d.params.items():
            w.copy_((d.base if state is None else state)[k])
            w.grad = None
    return torch.optim.AdamW(
        [
            dict(
                params=[v for v in d.params.values() if (v.ndim > 1) == matrix],
                weight_decay=0.01 if matrix else 0.0,
            )
            for matrix in (True, False)
        ],
        lr=1e-5,
        betas=(0.9, 0.999),
        fused=True,
    )


def encode(d, texts, both=False, check=False):
    ids = d.tok(texts, add_special_tokens=False)["input_ids"]
    if check:
        for word, idx in zip((" A", " B"), d.words):
            require(
                d.tok([v + word for v in texts], add_special_tokens=False)["input_ids"]
                == [x + idx for x in ids],
                "boundary",
            )
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(v) for v in ids], batch_first=True).cuda()
    last = torch.tensor([len(v) - 1 for v in ids], device="cuda")
    mask = torch.arange(x.shape[1], device="cuda")[None] <= last[:, None]
    z = d.trunk(input_ids=x, attention_mask=mask.long(), use_cache=False, output_hidden_states=both)
    ix = torch.arange(len(ids), device="cuda")
    d.tokens += sum(map(len, ids))
    end = z.last_hidden_state[ix, last]
    return torch.stack([end, z.hidden_states[-3][ix, last]], 1) if both else end


def ridge(s, q, y):
    mu = s.mean(0)
    z = s - mu
    scale = z.square().sum(1).mean().sqrt()
    z = z / scale
    return (
        ((q - mu) / scale)
        @ z.T
        @ torch.linalg.solve(
            z @ z.T + len(z) * 0.01 * torch.eye(len(z), device=z.device, dtype=z.dtype), y
        )
    )


def optimizer(d, legacy=False):
    opt = reset(d)
    for group in opt.param_groups:
        group["lr"] = 1e-6
        if not legacy:
            group["weight_decay"] = 0.0
    return opt


def neutral(d):
    return d.forward(
        d.params, [v[:-2] for v in d.probe], d.ids.repeat(2, 1), 1, full=True
    ).log_softmax(-1)


def error(d, rows, n):
    z = torch.cat(
        [
            encode(d, [line + " Answer:" for line, a, b in rows[offset : offset + 48]])
            for offset in range(0, len(rows), 48)
        ]
    )
    y = z.new_tensor([[2 * a - 1, 2 * b - 1] for _, a, b in rows])
    return (ridge(z[:n], z[n:], y[:n]) - y[n:]).square().mean(0)


def losses(d, stream, i):
    values = []
    for e in range(4):
        n, rows = episode(stream, i * 4 + e)
        values.append(error(d, rows, n))
    return torch.stack(values).mean(0)


def relative(v, base, arm):
    gains = base - v
    advantage = gains[arm] - gains[1 - arm]
    return 2 * torch.relu(0.15 - advantage).square() + 2 * torch.relu(-gains).square().sum()


def update(d, opt, ref, parent, stream, i, arm):
    opt.zero_grad(set_to_none=True)
    v = losses(d, stream, i)
    main = 0.8 * v[arm] + 0.2 * v[1 - arm]
    penalty = relative(v, parent, arm)
    kl = (ref.exp() * (ref - neutral(d))).sum(-1).mean()
    (main + penalty + 0.1 * kl).backward()
    norm = torch.nn.utils.clip_grad_norm_(list(d.params.values()), 1.0, error_if_nonfinite=True)
    opt.step()
    return dict(
        mse=v.detach().tolist(),
        base=parent.tolist(),
        main=main.item(),
        penalty=penalty.item(),
        kl=kl.item(),
        norm=norm.item(),
    )


def train_step(d, opt, x, y, micro=16):
    """Normalize each microbatch by the exact global number of scored decisions."""
    while True:
        try:
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for j in range(0, len(x), micro):
                b = torch.tensor(x[j : j + micro, : d.first + 16], device="cuda")
                t = torch.tensor(y[j : j + micro], device="cuda")
                z = (
                    d.trunk(input_ids=b, use_cache=False).last_hidden_state[:, d.first :]
                    @ d.head.weight[d.mask].T
                ).log_softmax(-1)
                v = (t * (t.log() - z)).sum() if t.ndim == 3 else -z.gather(-1, t[..., None]).sum()
                v = v / (16 * len(x))
                v.backward()
                loss += float(v.detach())
            break
        except torch.cuda.OutOfMemoryError:
            if micro <= 1:
                raise
            z = v = b = t = None
            micro //= 2
            print("OOM retry microbatch", micro, flush=True)
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
    norm = float(
        torch.nn.utils.clip_grad_norm_(list(d.params.values()), 1.0, error_if_nonfinite=True)
    )
    opt.step()
    return dict(loss=loss, norm=norm, micro=micro)


def checksum(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def prob(logp):
    p = logp.double().softmax(-1)
    return p


def kl(p, q):
    # Generalized KL in float64 avoids first-order cancellation.
    return (torch.special.xlogy(p, p / q) - p + q).sum(-1)


def motion(d):
    out = {}
    for name, v in d.params.items():
        ref = d.base[name]
        delta = v.detach().cpu() - ref
        out[name] = dict(
            norm=float(delta.norm()), zero=float((delta == 0).float().mean()), dtype=str(v.dtype)
        )
    return out


@torch.no_grad()
def generate(d, p, r):
    rng = np.random.default_rng(r)
    x = p.copy()
    ent = []
    for j in range(16):
        out = []
        for b in torch.tensor(x, device="cuda").split(128 if d.first == 13 else 48):
            h = d.trunk(input_ids=b, use_cache=False).last_hidden_state[:, -1]
            prob = (h @ d.head.weight[d.mask].T).double().softmax(-1).cpu().numpy()
            require(np.allclose(prob.sum(1), 1), "carrier normalization")
            ent.append(float(-(prob * np.log(prob.clip(1e-300))).sum(1).mean()))
            out.extend(np.array(d.mask)[(rng.random((len(b), 1)) > prob.cumsum(1)).sum(1)])
        x = np.column_stack([x, out])
    lookup = np.full(max(d.mask) + 1, -1, np.int64)
    lookup[d.mask] = np.arange(len(d.mask))
    y = lookup[x[:, d.first + 1 :]]
    require(y.min() >= 0 and np.array_equal(x[:, : d.first + 1], p), "mask")
    return x, y, float(np.mean(ent))


@torch.no_grad()
def distribution(d, x):
    out = []
    for b in torch.tensor(x[:, :-1], device="cuda").split(16):
        h = d.trunk(input_ids=b, use_cache=False).last_hidden_state[:, d.first :]
        out.append((h @ d.head.weight[d.mask].T).log_softmax(-1).cpu())
    return torch.cat(out)


def prompt(n):
    return f"Procedure {n} then repeat the following steps"


def drift(d):
    return np.array([language(d, v, d.ids.repeat(2, 1), d.params) for v in (d.probe, d.final)])


def retire(path):
    if path.exists():
        file = verify(parse(path))
        path.unlink()
        file.unlink()


def weights(entry):
    require(digest(entry["path"]) == entry["hash"], "changed Pythia endpoint")
    return torch.load(entry["path"], weights_only=True, map_location="cpu")


def logistic(s, y):
    """Newton solve in the support row span with a free intercept."""
    s = np.asarray(s, float)
    y = np.asarray(y, float).reshape(len(s), -1)
    mu = s.mean(0)
    sd = s.std(0)
    scale = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1e-12)
    x = (s - mu) * scale
    vals, U = np.linalg.eigh(x @ x.T)
    keep = vals > max(vals.max() * 1e-13, 1e-12)
    U = U[:, keep]
    sigma = np.sqrt(vals[keep])
    X = np.column_stack([U * sigma, np.ones(len(x))])
    reg = np.r_[np.full(len(sigma), 0.01), 0.0]
    params = []
    info = []
    for t in y.T:
        w = np.zeros(len(reg))

        def loss(v):
            return np.logaddexp(0, -t * (X @ v)).mean() + 0.5 * (reg * v) @ v

        for i in range(100):
            p = expit(-t * (X @ w))
            g = X.T @ (-t * p) / len(t) + reg * w
            if np.linalg.norm(g) < 1e-8:
                break
            step = np.linalg.solve((X.T * (p * (1 - p))) @ X / len(t) + np.diag(reg), g)
            lr = 1.0
            while loss(w - lr * step) > loss(w) - 1e-4 * lr * g @ step and lr > 1e-9:
                lr *= 0.5
            w -= lr * step
        require(np.linalg.norm(g) < 1e-7, "logistic convergence")
        info.append([i, float(np.linalg.norm(g)), loss(w)])
        params.append(w)
    w = np.array(params).T
    return mu, scale, x.T @ U @ (w[:-1] / sigma[:, None]), w[-1], info


def control_ridge(s, q, y, multiple=1, center=None, scale=None):
    """Unpenalized intercept. Positive lambda multiplies summed squared loss."""
    if scale is not None:
        s, q = s / scale, q / scale
    center = s.mean(0) if center is None else center
    x = s - center
    lam = 0.1 * (x * x).sum() / len(x) * multiple
    return y.mean(0) + (q - center) @ x.T @ np.linalg.solve(
        x @ x.T + lam * np.eye(len(x)), y - y.mean(0)
    )


def exact(values):
    """Enumerate all paired assignment flips including the observed assignment."""
    x = np.ravel(values)
    count = 0
    for i in range(0, 2 ** len(x), 16384):
        indices = np.arange(i, min(i + 16384, 2 ** len(x)))
        flipped = (indices[:, None] >> np.arange(len(x))) & 1
        count += np.count_nonzero(flipped @ x <= 1e-12)
    return count / 2 ** len(x)


def language(d, rows, codes, p):
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), d.micro):
            batch = rows[i : i + d.micro]
            # One held lexical token per prose sentence, before punctuation.
            logits = d.forward(p, [v[:-2] for v in batch], codes, 1, full=True)
            labels = torch.tensor([v[-2] for v in batch], device=d.device)
            total += float(torch.nn.functional.cross_entropy(logits, labels, reduction="sum"))
            count += len(batch)
    return total / count


def neutral_text(tok):
    """512 manufactured completions unrelated to the two card properties."""
    actions = "walked ran stayed played waited worked stopped rested".split()
    people = "Jane John Maria David Paul Anna James Tom".split()
    places = "home here there outside inside upstairs downstairs nearby".split()
    return [
        tok.encode(f"On Monday {a} {b} {c}.", add_special_tokens=False)
        for a, b, c in itertools.product(people, actions, places)
    ]
