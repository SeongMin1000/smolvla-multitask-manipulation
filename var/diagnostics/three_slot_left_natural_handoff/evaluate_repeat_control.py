"""Evaluate a trained left-repeat control on the original single/joint handoff pairs."""
import argparse
import csv
import json
import torch

from report import paired_difference, write_table
from run import HERE, MODELS, RUNS, TRACE, layouts, load, pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--worker", type=int, choices=(0,1), help="Process one partition without aggregating.")
    args = parser.parse_args()
    run_dir = RUNS / args.run_name
    spec = json.loads((run_dir / "run.json").read_text())
    assert spec["tasks"] == ["left"] and spec["effective_batch"] == 24 and spec["microbatch_repeats"] == 3
    assert json.loads((run_dir / "complete.json").read_text())["steps"] == 30000
    output = run_dir / "natural_handoff"
    output.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with (TRACE / "phase_events.csv").open() as stream:
        refs = {(int(r["layout_id"]),r["model"]):r for r in csv.DictReader(stream)}
    rows = []
    policies = None
    for prefix in MODELS:
        for lid, layout in layouts("eval",25,5):
            if args.worker is not None and lid % 2 != args.worker:
                continue
            name = f"{lid:02d}_{prefix}.json"
            original = json.loads((HERE/"pairs"/name).read_text())
            dest = output/name
            row = json.loads(dest.read_text()) if dest.is_file() else None
            retry_archive = row is not None and args.worker is None and not row.get("archive_match", True)
            if row is None or retry_archive:
                if policies is None:
                    policies = {label:load(folder) for label,folder in MODELS.items()}
                    policies["control"] = load(args.run_name)
                run = pair(policies,layout,lid,prefix,refs[lid,prefix])
                assert run["seed"] == original["seed"]
                assert set(run["lane_sha256"].values()) == {run["start_sha256"]}
                candidate = dict(layout_id=lid, prefix=prefix, start_sha256=run["start_sha256"], seed=run["seed"],
                           lane_sha256=run["lane_sha256"], archive_match=run["start_sha256"] == original["start_sha256"])
                for label, outcome in run["outcomes"].items():
                    candidate[f"{label}_placed"] = outcome["placed"]
                    candidate[f"{label}_success"] = outcome["success"]
                    release = outcome["release"]
                    candidate[f"{label}_release_mm"] = None if release is None else release["inward_mm"]
                if row is None or candidate["archive_match"]:
                    row = candidate
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                    tmp.replace(dest)
            assert row["seed"] == original["seed"]
            row.setdefault("archive_match", True)
            if row["archive_match"]:
                assert row["start_sha256"] == original["start_sha256"]
            else:
                assert row["start_sha256"] != original["start_sha256"]
                assert row["lane_sha256"] == {label:row["start_sha256"] for label in ("control",*MODELS)}
            row.pop("lane_sha256", None)
            rows.append(row)
            print("checked",lid,prefix,row["control_placed"],flush=True)
    if args.worker is not None:
        return
    assert len(rows) == 50
    write_table(output/"paired_results.csv", rows)
    counts = {label:sum(r[f"{label}_placed"] for r in rows) for label in ("control","single","joint")}
    # Match the original diagnostic's convention: joint minus the single-task control.
    matched = [dict(r,single_release_mm=r["control_release_mm"]) for r in rows]
    summary = dict(states=len(rows), archive_matches=sum(r["archive_match"] for r in rows),
                   placed=counts,joint_minus_control_first_release=paired_difference(matched,"release"))
    exact = [r for r in rows if r["archive_match"]]
    summary["archive_only_placed"] = {label:sum(r[f"{label}_placed"] for r in exact) for label in counts}
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
