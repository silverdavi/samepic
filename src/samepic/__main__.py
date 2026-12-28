from __future__ import annotations

import argparse
import json
import sys

from . import Library, Unreadable, __version__, compare, dedupe
from ._api import MODES
from ._print import NO_HEIC


def _tell_skipped(skipped: dict) -> None:
    heic = [k for k, v in skipped.items() if v == NO_HEIC]
    for k, v in skipped.items():
        if v != NO_HEIC:
            print(f"skipped {k}: {v}", file=sys.stderr)
    if heic:
        print(f"skipped {len(heic)} HEIC photo{'s' * (len(heic) > 1)}. {NO_HEIC}", file=sys.stderr)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="samepic", description="Find copies of a picture, even after crops, screenshots, filters and re-saves. Never deletes or changes anything.")
    p.add_argument("--version", action="version", version=f"samepic {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="score two pictures from 0 to 100")
    c.add_argument("a")
    c.add_argument("b")
    f = sub.add_parser("find", help="find copies of one picture in a folder")
    f.add_argument("picture")
    f.add_argument("folder")
    f.add_argument("--limit", type=int, default=5)
    d = sub.add_parser("dedupe", help="group the copies in a folder")
    d.add_argument("folder")
    for s in (c, f, d):
        s.add_argument("--mode", choices=MODES, default="auto")
        s.add_argument("--json", action="store_true", help="print JSON")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # so any file name can be printed, also into a pipe on Windows
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(encoding="utf-8", errors="surrogateescape")
    try:
        if a.cmd == "compare":
            score = compare(a.a, a.b, a.mode)
            print(json.dumps({"score": score, "copy": score >= 50}) if a.json else f"{score:g}  {'copy' if score >= 50 else 'not a copy'}")
        elif a.cmd == "find":
            library = Library(a.folder, a.mode)
            hits = library.find(a.picture, a.limit)
            print(json.dumps([{"path": str(h.image), "score": h.score} for h in hits]) if a.json else "\n".join(f"{h.score:5g}  {h.image}" for h in hits) or "no copies found")
            _tell_skipped(library.skipped)
        else:
            r = dedupe(a.folder, a.mode)
            if a.json:
                print(json.dumps({"groups": [[str(x) for x in g] for g in r], "skipped": {str(k): v for k, v in r.skipped.items()}, "checked": r.checked}))
            else:
                for i, g in enumerate(r, 1):
                    print(f"Group {i}\n" + "\n".join(f"  {x}" for x in g))
                print(f"{len(r)} groups, {r.extras} extra copies in {r.checked} pictures")
                _tell_skipped(r.skipped)
    except (Unreadable, OSError) as e:
        print(f"samepic: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
