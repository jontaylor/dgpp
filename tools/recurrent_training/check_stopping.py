"""Audit closing-token supervision using the installed trainer and saved run configuration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.upstream.resolve() / "src"))
    from exl3_mlx.loop_sft import SFTConfig, row_objective

    run = json.loads(a.run.read_text())
    cfg = SFTConfig(**run["cfg"])
    if cfg.lam_stop != 0 or cfg.stop_ce_mask_below != 0 or cfg.guard_eos:
        raise ValueError("This experiment requires supervised reasoning exits with the stopping guard disabled")
    closes, short, thinking_rows = Counter(), Counter(), Counter()
    masked, missing, outside = 0, 0, 0
    inputs = [Path(f) for f in run["args"]["rows"]]
    digests = [hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs]
    if digests != run["rows_sha256"]:
        raise ValueError("Training rows changed after the run started")
    dev = run["args"]["val_rows"]
    for f in inputs:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("kind", "sup") != "sup":
                continue
            if dev:
                dev -= 1
                continue
            objective = row_objective(r, cfg)
            start = objective["ls"]
            close_id = run["args"]["stop_id"]
            ends = {end for _, end, _ in objective["spans"]}
            if ends:
                thinking_rows[r["source"]] += 1
            if r["mode"] == "think" and len(ends) != r["turns_supervised"]:
                raise ValueError(f'Missing reasoning end on {r["id"]}')
            for _, end, length in objective["spans"]:
                closes[r["source"]] += 1
                short[r["source"]] += int(length < 8192)
                missing += int(r["input_ids"][end] != close_id)
                masked += int(objective["ce_w"][end-start] <= 0)
                if objective["stop_mask"][end-start]:
                    raise ValueError(f'Guard includes the annotated end on {r["id"]}')
            outside += sum(tok == close_id and j not in ends and w > 0
                           for j, (tok, w) in enumerate(zip(r["input_ids"][start:], objective["ce_w"], strict=True), start))
    report = dict(control=cfg.control, lam_stop=cfg.lam_stop, guard_eos=cfg.guard_eos,
                  stop_ce_mask_below=cfg.stop_ce_mask_below, rows_sha256=digests,
                  short_threshold_for_count=8192, training_thinking_rows=thinking_rows,
                  closes_by_family=closes, below_8192_by_family=short, incorrect_close_id=missing,
                  zero_ce_closes=masked, supervised_closes_outside_spans=outside)
    if missing or masked or outside or not sum(closes.values()):
        raise ValueError(f"Invalid reasoning supervision: {report}")
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))

if __name__ == "__main__":
    main()
