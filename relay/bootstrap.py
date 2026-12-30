"""Verify the independently conveyed private bootstrap index before model use."""

import sys

from . import ROOT, P, check, read, safe, sha
from .plan import BASES, common


def main(expected):
    p = P / "bootstrap.json"
    check(sha(p) == expected, "wrong bootstrap index")
    files = read(p)
    for name, h in files.items():
        check(sha(ROOT / safe(name)) == h, name)
    check(common(ROOT, read(ROOT / BASES)) == files, "bootstrap incomplete")
    print("Verified", len(files), "inputs")


if __name__ == "__main__":
    main(sys.argv[1])
