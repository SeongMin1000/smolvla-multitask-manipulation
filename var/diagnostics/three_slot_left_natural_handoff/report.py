"""Compare signed first-release offsets within state, resampling whole layouts."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ("single","joint")


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def paired_difference(rows, event):
    data = [r for r in rows if all(r[f"{m}_{event}_mm"] is not None for m in MODELS)]
    if not data:
        return {"pairs":0}
    offsets = {m:np.array([r[f"{m}_{event}_mm"] for r in data]) for m in MODELS}
    diff = offsets["joint"] - offsets["single"]
    # Two start states from each layout are correlated. Missing releases stay
    # missing rather than being interpreted as zero lateral error.
    ids = np.array([r["layout_id"] for r in data])
    clusters = np.array(sorted(set(r["layout_id"] for r in rows)))
    sample = np.random.default_rng(271828).integers(len(clusters),size=(20000,len(clusters)))
    sums = np.array([diff[ids==i].sum() for i in clusters])
    counts = np.array([sum(ids==i) for i in clusters])
    ns = counts[sample].sum(axis=1)
    bootstrap = sums[sample].sum(axis=1)[ns>0] / ns[ns>0]
    return dict(pairs=len(data), layout_count=len(set(ids)),
                single_mean=float(offsets["single"].mean()), joint_mean=float(offsets["joint"].mean()),
                single_ge10=int((offsets["single"]>=10).sum()), joint_ge10=int((offsets["joint"]>=10).sum()),
                joint_only_ge10=int(((offsets["single"]<10)&(offsets["joint"]>=10)).sum()),
                single_only_ge10=int(((offsets["joint"]<10)&(offsets["single"]>=10)).sum()),
                single_mean_absolute=float(np.abs(offsets["single"]).mean()),
                joint_mean_absolute=float(np.abs(offsets["joint"]).mean()),
                mean_difference=float(diff.mean()), median_difference=float(np.median(diff)),
                greater=int((diff>0).sum()), less=int((diff<0).sum()), equal=int((diff==0).sum()),
                delta_ge10=int((diff>=10).sum()), delta_le_minus10=int((diff<=-10).sum()),
                cluster_bootstrap_ci95=np.quantile(bootstrap,[.025,.975]).tolist())


def main():
    pairs = [json.loads(f.read_text()) for f in sorted((HERE/"pairs").glob("*.json"))]
    assert {(p["layout_id"],p["prefix"]) for p in pairs} == {(i,m) for i in range(5,30) for m in MODELS}
    assert len(pairs)==50 and all(p["start_sha256"]==p["twin_sha256"] for p in pairs)
    rows = []
    for p in pairs:
        row = {k:p[k] for k in ["layout_id","prefix","cut_step","previous_trace_cut","height_mm","reference_height_mm","seed","start_sha256","twin_sha256"]}
        for m in MODELS:
            trial = p["outcomes"][m]
            for name in ["touchdown","release"]:
                event = trial[name]
                row[f"{m}_{name}_mm"] = event["inward_mm"] if event else None
                for field in ["dx_mm","xy_mm","step","cell"]:
                    row[f"{m}_{name}_{field}"] = event[field] if event else None
            for key in ["placed","success","failure","steps","final_inward_mm"]:
                row[f"{m}_{key}"] = trial[key]
        if all(row[f"{m}_release_mm"] is not None for m in MODELS):
            row["release_difference_mm"] = row["joint_release_mm"] - row["single_release_mm"]
        else:
            row["release_difference_mm"] = None
        rows.append(row)
    write_table(HERE/"paired_results.csv", rows)
    summary = {}
    for source in ["all",*MODELS]:
        group = [r for r in rows if source=="all" or r["prefix"]==source]
        rates = {}
        for m in MODELS:
            rates[m] = dict(touched_down=sum(r[f"{m}_touchdown_mm"] is not None for r in group),
                            released=sum(r[f"{m}_release_mm"] is not None for r in group),
                            first_release_inside=sum(r[f"{m}_release_cell"]=="left" for r in group),
                            placed=sum(r[f"{m}_placed"] for r in group), success=sum(r[f"{m}_success"] for r in group))
        summary[source] = dict(n=len(group), rates=rates, release=paired_difference(group,"release"),
                               touchdown=paired_difference(group,"touchdown"),
                               placed_only_single=sum(r["single_placed"] and not r["joint_placed"] for r in group),
                               placed_only_joint=sum(r["joint_placed"] and not r["single_placed"] for r in group))
    summary["trace_agreement"] = sum(r["cut_step"]==r["previous_trace_cut"] for r in rows)
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary["all"],indent=2))


if __name__ == "__main__":
    main()
