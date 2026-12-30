"""Portable CPU fixtures for identity, execution, evidence, gating and budget boundaries."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from relay import M, local, lock, plan, pool, read, results, safe, save, sha

NAME = "a" * 24


class Bridge(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.enterContext(patch.object(local, "SRC", self.root))
        self.job = {
            "id": "test",
            "branch": "joint",
            "model": "p1",
            "revision": "rev",
            "fits": 0,
            "cpu": False,
            "refs": {NAME: None},
        }
        save(self.root / plan.BASES, {"p1": {"revision": "rev", "files": {}}})
        self.folder = self.root / M / "test"
        for sub, seal in [("assay", "sealed.json"), ("extension-v1", "bank.json")]:
            p = self.root / M / sub
            for d in "cp":
                save(p / (d + ".json"), {"fixture": 1})
            save(p / seal, {d + ".json": sha(p / (d + ".json")) for d in "cp"})

    def test_strict_files(self):
        path = self.root / "once"
        save(path, b"abc")
        save(path, b"abc")
        with self.assertRaises(ValueError):
            save(path, b"123")
        for s in ("/run", "../run", "a/../run"):
            with self.assertRaises(ValueError):
                safe(s)
        with lock(path), self.assertRaises(BlockingIOError), lock(path, False):
            pass

    def test_partition(self):
        r = plan.build(self.root, [self.job], "A")
        self.assertEqual(len(r["tasks"]), 16)
        self.assertEqual(
            [(t[2], i) for t in r["tasks"] for i in range(t[3], t[4]) if t[2] == "p"],
            [("p", i) for i in range(128)],
        )
        with self.assertRaises(ValueError):
            plan.build(self.root, [self.job, self.job], "A")

    def test_resume(self):
        save(self.folder / "ledger.json", {"status": "paused", "detail": "administrative pause"})
        save(self.folder / "progress.json", {"i": 1, "n": 256})
        with self.assertRaises(ValueError):
            plan.build(self.root, [self.job], "A")
        p = self.folder / (NAME + "c0.npz")
        save(p, b"prefix")
        save(p.with_suffix(".json"), {"path": p.name, "hash": sha(p)})
        r = plan.build(self.root, [self.job], "A")
        self.assertEqual(sum(b - a for _, _, _, a, b in r["tasks"]), 255)
        self.assertFalse(any(t[2] == "c" and t[3] == 0 for t in r["tasks"]))

    def test_ineligible(self):
        with self.assertRaises(ValueError):
            plan.build(self.root, [dict(self.job, fits=1)], "A")
        save(self.folder / "ledger.json", {"status": "running"})
        with self.assertRaises(ValueError):
            plan.build(self.root, [self.job], "A")
        with self.assertRaises(ValueError):
            plan.build(self.root, [self.job], "B")

    def test_pairs(self):
        job = {"names": list(range(10)), "coins": [1, 0]}
        self.assertEqual(
            plan.rank_cells(job, {"rows": [{"name": i} for i in range(10, 14)]}),
            [[1, 0, 2, 3], [9, 8, 2, 3], [7, 6, 12, 13]],
        )

    def test_rank_post(self):
        job = dict(
            self.job,
            branch="rank",
            source="s",
            parent="o",
            coins=[1, 1],
            names=[str(i) * 24 for i in range(10)],
        )
        post = dict(self.job, branch="post", source="s", old=False, id="post")
        with self.assertRaises(ValueError):
            plan.build(self.root, [job], "B")
        save(self.root / M / "e1-post-seal-all/ledger.json", {"status": "succeeded"})
        slots = {}
        for n in (0, 1, 2, 3, 6, 7, 8, 9):
            name = job["names"][n]
            ref = {"path": str(self.root / M / "s" / (name + ".pt")), "hash": "fixture"}
            slots[name] = {"kind": "dense", "ref": ref}
            if n == 0:
                meta = self.root / M / "s" / (name + ".json")
                save(meta, {"identity": {"seed": 42}, "adapter": ref, "safe": True})
                slots[name].update(kind="adapter", spec="16", metadata=sha(meta))
        save(self.root / plan.E / "roster.json", {"s": slots})
        rows = []
        for i in range(4):
            row = {
                "name": "x" * 23 + str(i),
                "safe": True,
                "weights": {"path": "data.pt", "hash": "fixture"},
            }
            save(self.root / M / "o" / (row["name"] + ".json"), row)
            rows.append(row)
        save(self.root / M / "o/seal.json", {"rows": rows})
        seal = self.root / plan.E / "bank.json"
        save(seal, {**read(seal), "roster.json": sha(seal.parent / "roster.json")}, replace=True)
        r = plan.build(self.root, [job, post], "B")
        self.assertEqual(len(r["tasks"]), 8 + 10 * 16 + 6)
        self.assertEqual(r["groups"]["test"]["subjects"][job["names"][0]]["seed"], 42)
        self.assertTrue(all(x[0] == "post" for x in r["tasks"][:8]))
        self.assertTrue(all(x[0] == "test" for x in r["tasks"][8:]))

    def test_hold(self):
        save(self.root / M / "e1-post-seal-all/ledger.json", {"status": "succeeded"})
        save(self.root / plan.E / "roster.json", {})
        seal = self.root / plan.E / "bank.json"
        save(seal, {**read(seal), "roster.json": sha(seal.parent / "roster.json")}, replace=True)
        row = plan.build(self.root, [dict(self.job, branch="rank", source="missing")], "B")
        self.assertEqual(row["groups"]["test"]["status"], "held")
        self.assertEqual(row["tasks"], [])

    def test_failed_not_closed(self):
        job = dict(self.job, dep="dep")
        index = {"dep": {"id": "dep"}}
        save(self.root / M / "dep/ledger.json", {"status": "failed"})
        self.assertFalse(local.closed(job, index))
        save(self.root / M / "dep/ledger.json", {"status": "held"}, replace=True)
        self.assertTrue(local.closed(job, index))

    def test_archive(self):
        from relay.science import arrays

        task = ["test", NAME, "c", 0, 1]
        r = {"groups": {"test": {"branch": "clean"}}}

        def make(extra=False):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                arrays(
                    z,
                    NAME + "c0",
                    **{k: np.ones((2, 256 if k.startswith("0_") else 384)) for k in results.KEYS},
                )
                if extra:
                    z.writestr("../forbidden", "wrong")
            return buf.getvalue()

        results.validate(r, task, make(), self.folder)
        results.validate(r, task, make(), self.folder)
        self.assertEqual(
            read(self.folder / (NAME + "c0.json"))["hash"], sha(self.folder / (NAME + "c0.npz"))
        )
        with self.assertRaises(ValueError):
            results.validate(r, task, make(True))
        with self.assertRaises(KeyError):
            results.validate(r, task[:-1] + [2], make())
        with self.assertRaises((ValueError, zipfile.BadZipFile)):
            results.validate(r, task, make()[:-25])

    def test_two_returns(self):
        plan = {
            "groups": {
                "score": {"branch": "post"},
                "adapt": {"branch": "rank"},
                "held": {"branch": "rank"},
            },
            "tasks": [["score"], ["adapt"]],
        }
        self.assertEqual(results.selection(plan, "B", True), (["score"], {0: ["score"]}))
        self.assertEqual(results.selection(plan, "B", False), (["adapt", "held"], {1: ["adapt"]}))
        with self.assertRaises(ValueError):
            results.selection(plan, "A", True)

    def test_commission_entry(self):
        from relay import bench, science

        with (
            patch.object(science, "device", side_effect=ValueError("test device gate")),
            self.assertRaisesRegex(ValueError, "test device gate"),
        ):
            bench.main("olmo")

    def test_slurm(self):
        r = {"max_hours": 2, "max_workers": 4}
        with (
            patch.object(pool, "P", self.root),
            patch.object(pool, "authority", return_value=(r, "hash")),
            patch.object(pool, "control", return_value={"cap": 4, "dispatch": "run"}),
            patch.object(pool.subprocess, "check_output", return_value="1234"),
        ):
            with self.assertRaises(ValueError):
                pool.submit("A", 2, 45)
            pool.submit("A", 1, 60)
            with self.assertRaises(ValueError):
                pool.submit("A", 2, 45)
            with (
                patch.object(
                    pool.subprocess, "check_output", return_value="1234|1234_0|RUNNING|900|0"
                ),
                self.assertRaises(ValueError),
            ):
                pool.close("A", "1234")
            with patch.object(
                pool.subprocess, "check_output", return_value="1234|1234_0|COMPLETED|900|0"
            ):
                pool.close("A", "1234")
            self.assertEqual(next(iter(read(self.root / "A/budget.json").values()))["reserved"], 15)

    def test_import(self):
        from relay.science import arrays

        priv = self.root / "private"
        save(self.root / "control.json", {"m12_hold": ["test", "unrelated"], "dispatch": "run"})
        save(priv / "allocation.json", {"jobs": {"A": ["test"]}})
        r = {
            "commit": "fixture",
            "allocation": sha(priv / "allocation.json"),
            "groups": {"test": {"branch": "D", "skip": 0, "status": "succeeded"}},
            "tasks": [["test", NAME, "c", 0, 1]],
        }
        save(priv / "A.json", r)
        release = sha(priv / "A.json")
        folder = priv / "A/return"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            arrays(z, NAME + "c0", order=np.zeros((8, 3)))
        save(folder / "0.zip", buf.getvalue())
        save(
            folder / "index.json",
            {
                "release": release,
                "records": {"0": {"release": release, "hash": sha(folder / "0.zip"), "task": 0}},
            },
        )
        with (
            patch.object(results, "P", priv),
            patch.object(results, "commit", return_value="fixture"),
            patch.object(plan, "registered", return_value=[self.job]),
            patch.object(local, "CONTROL", self.root / "control.json"),
        ):
            with self.assertRaises(ValueError):
                results.accept(self.root, "A", "wrong", local.holds)
            for _ in range(2):
                results.accept(self.root, "A", sha(folder / "index.json"), local.holds)
        self.assertEqual(read(self.root / "control.json")["m12_hold"], ["unrelated"])
        self.assertEqual(read(self.folder / "ledger.json")["remote"], release)


if __name__ == "__main__":
    unittest.main()
