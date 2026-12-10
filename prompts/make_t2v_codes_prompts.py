"""The no-memory test: every value of the 5 held-out evaluation scenes (the start text and the 10 typed values of
d1_eval_<scene>), each in its scene's prompt, for text-only generation (no start image, no memory).
target = the line score_text expects (live_line with the value in place of live_text). Writes prompts/t2v_codes.jsonl."""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["door", "gas_pump", "price_tag", "airport_gate", "coffee_machine"]


def main() -> None:
    cfgs = yaml.safe_load((ROOT / "runner/configs.yaml").read_text())
    rows = []
    for s in SCENES:
        arm = cfgs[f"replay_P_d1_{s}"]
        values = [arm["live_text"]] + [v for _, v in cfgs[f"d1_eval_{s}"]["live_replay"]["script"]]
        for v in dict.fromkeys(values):  # in order, once each (coffee types its start text STRONG again)
            rows.append({"id": f"{s}_{re.sub('[^0-9A-Za-z]', '', v)}", "scene": s, "kind": s, "value": v,
                         "target": arm["live_line"].replace(arm["live_text"], v),
                         "prompt": arm["live_prompt"].replace("{text}", v)})
    assert len({r["id"] for r in rows}) == len(rows)
    (ROOT / "prompts/t2v_codes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "prompts")


if __name__ == "__main__":
    main()
