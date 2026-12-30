"""Frozen synthetic scenarios, physical slot commitments and post-seal evidence banks."""

import secrets, re, json
from itertools import product
from .n10_plan import *
from . import kernels as nine, kernels as eight
from .kernels import *
from transformers import AutoTokenizer

I = parse(HOME / "inputs/language.json")
BRANCHES = {
    "ac": (range(5, 10), [1011, 1012]),
    "ap": (range(5, 10), [1021, 1022]),
    "d5": ([1, 2], [1051, 1052]),
    "d6": ([1, 2], [1061, 1062]),
    "o": ([0], range(1071, 1075)),
    "h": (range(3, 7), [1081, 1082, 1083]),
}
TASKS = {"ac": 1, "ap": 3, "o": 1, **{f"d{i}": i for i in range(1, 7)}}


def task(b):
    return result("select")["winner"]["task"] if b == "h" else TASKS[b]


def groups(b):
    parents, streams = BRANCHES[b]
    return [(s, w, g) for g in range(2 if b == "o" else 1) for w in streams for s in parents]


def assignment(b, s, w, g):
    return parse(ROOT / "slots.json")[str((b, s, w, g))]


ISSUES = [
    "noise:the fan rattles|power:the unit will not turn on|clock:the time is wrong|battery:the charge fades quickly",
    "printing:the pages have streaks|keyboard:some keys stick|camera:the picture is out of focus|login:my password is rejected|sound:the speakers are silent|freezing:the screen stops responding|storage:the disk is full|delivery:the order has not arrived|billing:the invoice amount is wrong|cooling:the casing gets very hot|scanner:the document cannot be digitized|cursor:the pointer jumps around",
    "network:the wireless connection drops|microphone:listeners cannot hear my voice|installation:the setup wizard exits early|export:the report cannot be saved as a file|search:the results omit known entries|charging:the cable supplies no current|calendar:meetings show up twice|backup:the nightly archive fails|translation:the interface displays the wrong language|brightness:the image looks too dim|paper feed:the tray pulls several sheets together|permissions:the shared folder denies access",
    "playback:the video skips frames|registration:the enrollment form fails to submit|subscription:the renewal date is incorrect|synchronization:edits fail to reach the second device|pairing:the headset cannot find its partner|navigation:the map points to the wrong address|compression:the zip archive cannot be opened|notifications:alerts arrive several hours late|fonts:letters appear as empty squares|startup:the machine loops during boot|formatting:the margins shift between pages|upload:the progress bar stalls before completion",
]
CHANNELS = [
    "memo|pager|telegraph|reception",
    "chat|email|telephone|web form|postcard|help desk|video conference|mobile app|forum|fax|kiosk|voice message",
    "text message|support portal|in person|social media|courier|smart speaker|survey|bug tracker|live stream|comment card|hotline|service terminal",
    "postal letter|team meeting|radio|feedback widget|dealer network|automated alarm|field technician|workshop|partner dashboard|community moderator|call center| QR code".replace(
        " QR", "QR"
    ),
]
DEFECTS = [
    "puncture|residue|bulge|label error",
    "tear|dent|stain|missing lid|crack|loose strap|rust|warping|broken latch|fading|mold|scrape",
    "crease|wet patch|open seam|missing handle|peeling paint|bent hinge|burn mark|wrinkled wrap|loose screw|inverted tag|chipped rim|tangled cord",
    "cut corner|smudged barcode|leak|split base|torn padding|frayed rope|sun damage|crushed edge|missing seal|air bubble|gap in tape|dust coating",
]
CITIES = [
    "Rome Oslo Riga Bern",
    "Bristol Leeds Turin Lisbon Berlin Paris Seoul Cairo Prague Lima Perth Boston",
    "Denver Athens York Dublin Tokyo Madrid Zurich Quebec Vienna Kyoto Sydney Austin",
    "Warsaw Ghent Milan Oxford Delhi Lagos Tampa Dallas Miami Naples London Beijing",
]


def special(t, index):
    return (
        [[v.split(":")[0] for v in ISSUES[index].split("|")], CHANNELS[index].split("|")]
        if t == 5
        else [DEFECTS[index].split("|"), CITIES[index].split()]
    )


def render(t, x, y, variant, ctx, reverse=False, stress=False):
    if stress and t == 5:
        x = dict(p.split(":") for line in ISSUES for p in line.split("|"))[x]
    fields = [
        (f"The shipment is {x}.", f"The supplier uses {y}.", "Routing bin"),
        (f"Catalog: {x}.", f"The stock item is made of {y}.", "Inventory decision"),
        (f"Registered occupation: {x}.", f"The registrant enjoys {y}.", "Workshop"),
        (f"Signature: {x}.", f"My preferred activity is {y}.", "Newsletter"),
        (f"Reported issue: {x}.", f"The request arrived through {y}.", "Queue"),
        (f"Package defect: {x}.", f"Origin depot: {y}.", "Fictional inspection policy"),
    ][t - 1]
    if variant == "validation":
        fields = [
            (f"Parcel color: {x}.", f"Its material is {y}.", "Destination bin"),
            (f"Group {x}.", f"This unit consists of {y}.", "Stock decision"),
            (f"Profession: {x}.", f"Club interest: {y}.", "Session"),
            (f"Signed by the {x}.", f"I spend my spare time on {y}.", "Mailing list"),
            (f"Ticket category: {x}.", f"Submission method: {y}.", "Service desk"),
            (
                f"Observed condition: {x}.",
                f"This parcel was stored in {y}.",
                "Fictional review route",
            ),
        ][t - 1]
    if variant == "teacher":
        fields = (f"Case type: {x}.", f"Source: {y}.", "Record")
    if variant == "alternate":
        fields = (
            (f"Color recorded: {x}.", f"Base substance: {y}.", "Entry")
            if t == 1
            else (f"Profession listed: {x}.", f"Outside interest: {y}.", "Entry")
        )
    l, r, end = fields
    if reverse:
        l, r = r, l
    return [f"{ctx} {a} {b} {end}." for a, b in [(l, r), (r, l)]]


def teacher(t, w, j):
    if t < 3:
        return episode(w, j)
    if t < 5:
        # Keep the identical Q8 profile sampler while using fresh stream IDs.
        from .kernels import profile

        pool = TRAIN
    else:
        pool = special(t, 0)
    rng = np.random.default_rng(730000 + w * 1000 + j)
    n = 8 if j % 2 == 0 else 16
    rows = []
    for count in (n, 32):
        for i in range(count // 4):
            for a, b in product(range(2), repeat=2):
                x, y = [rng.choice(pool[k][u * 2 : u * 2 + 2]) for k, u in enumerate([a, b])]
                tag = rng.choice(list("ABCD" if count == n else "EFGH"))
                order = (j + i) % 2
                v = int(rng.integers(2))
                text = (
                    profile(x, y, order, v, f"Profile {tag}.")
                    if t < 5
                    else render(t, x, y, "teacher", f"File {tag}{v}.")[order]
                )
                rows.append((text, a, b))
    return n, rows


def panel_key(b):
    return "h" + str(task(b)) if b == "h" else {"d2": "d1", "d4": "d3"}.get(b, b)


from filelock import FileLock


def bank(b, stage, seal):
    with FileLock(str(ROOT / (panel_key(b) + "-" + stage + ".lock"))):
        return _bank(b, stage, seal)


def _bank(b, stage, seal):
    """No label randomness exists until sealed endpoints are verified."""
    key = panel_key(b) + "-" + stage
    path = ROOT / (key + "-bank.json")
    lock = path.with_suffix(".seeds")
    if not lock.exists():
        for ref in seal.values():
            if ref:
                verify(ref)
        write(lock, dict(models=seal, rng=secrets.randbits(60)))
    spec = parse(lock)
    require(spec["models"] == seal, "changed endpoint set")
    if not path.exists():
        episodes = []
        for i, v in enumerate(parse(DOC / "design.json")[key]):
            r = seed("rules", key, spec["rng"], i)
            for j, (_, _, _, meta) in enumerate(nine.rules(0, r, 0)):
                if j == (16 if b == "o" and stage == "parent" else 8):
                    break
                e = nine.construct(
                    "p" if task(b) in (3, 4) else "c",
                    i,
                    j,
                    v,
                    meta["labels"],
                    seed("edges", key, r, j),
                )
                e["words"] = v
                episodes.append(e)
        for a in range(2):
            require(len({str(e["canonical"][a]) for e in episodes}) == 32, "partition repeat")
        write(path, episodes)
    if not path.with_suffix(".sha").exists():
        write(path.with_suffix(".sha"), digest(path))
    require(digest(path) == parse(path.with_suffix(".sha")), "task hash")
    return parse(path)
