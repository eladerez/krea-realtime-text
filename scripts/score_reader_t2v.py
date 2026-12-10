"""Score the blind reader's answers (runner/read_frames.py) on the no-memory videos.
right = the row's target (normalized as contains_rate.norm) inside one transcribed text or inside all of them joined.
Per config and scene: mean over videos of the right rate; for the airport gate also letter right and number right
(the first "GATE<letter><digits>" found in any one transcribed text).
Usage: python3 scripts/score_reader_t2v.py results/reader/answers_read_t2v.jsonl [--out results/scores/reader_t2v.json]
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def norm(t: str) -> str:  # as contains_rate.norm
    return re.sub(r"[^0-9A-Z$%]", "", (t or "").upper())


def texts(answer: str) -> list[str] | None:
    """The reader's {"texts": [...]} answer, or None if it does not parse."""
    m = re.search(r"\{.*\}", answer or "", re.S)
    try:
        return [str(x) for x in json.loads(m.group(0))["texts"]] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results/scores/reader_t2v.json")
    a = ap.parse_args()
    rows = {r["id"]: r for r in map(json.loads, (ROOT / "prompts/t2v_codes.jsonl").read_text().splitlines())}
    vid = collections.defaultdict(collections.Counter)  # (config, video) -> counts
    bad = 0
    for line in a.answers.read_text().splitlines():
        if not line.strip():
            continue
        j = json.loads(line)
        ts = texts(j["answer"])
        if ts is None:
            bad += 1
            continue
        r = rows[j["video"].rsplit("-s", 1)[0]]
        w, ns = norm(r["target"]), [norm(t) for t in ts]
        c = vid[(j["config"], j["video"])]
        c["n"] += 1
        c["right"] += bool(w) and (any(w in t for t in ns) or w in "".join(ns))
        m = re.match(r"GATE([A-Z])(\d+)$", w)
        if m:
            # each text on its own: joined, the next text's digits would run into the code
            g = next((x for x in (re.search(r"GATE([A-Z0-9]?)(\d*)", t) for t in ns) if x), None)
            c["letter"] += bool(g) and g.group(1) == m.group(1)
            c["number"] += bool(g) and g.group(2) == m.group(2)
    out: dict = {"unparsable": bad, "arms": {}}
    for cfg in sorted({k[0] for k in vid}):
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        for (c2, v), c in vid.items():
            if c2 != cfg or not c["n"]:
                continue
            sc = rows[v.rsplit("-s", 1)[0]]["scene"]
            for k in ("right", "letter", "number"):
                per[sc][k].append(c[k] / c["n"])
            per[sc]["videos_any_right"].append(c["right"] > 0)
        arm = {}
        for sc, d in per.items():
            arm[sc] = {"videos": len(d["right"]), "right": round(100 * sum(d["right"]) / len(d["right"]), 1),
                       "videos_any_right": sum(d["videos_any_right"])}
            if sc == "airport_gate":
                arm[sc] |= {k: round(100 * sum(d[k]) / len(d[k]), 1) for k in ("letter", "number")}
        arm["mean"] = round(sum(x["right"] for x in arm.values()) / len(arm), 1)
        out["arms"][cfg] = arm
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
