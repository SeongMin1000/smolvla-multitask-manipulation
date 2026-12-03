"""Summarize matched tower-visible and invisible closed-loop slot trials."""
import csv
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def before_contact(branch):
    trace = branch["trace"]
    return trace if branch["first_contact"] is None else trace[:max(0, branch["first_contact"] - 1)]


def crossing(trace, height):
    # First downward crossing near the slot, with the block still in the fingers.
    for a, b in zip(trace, trace[1:]):
        if (a["held"] and b["held"] and a["dz_mm"] > height >= b["dz_mm"]
                and max(a["xy_mm"], b["xy_mm"]) <= 50):
            frac = (a["dz_mm"] - height) / (a["dz_mm"] - b["dz_mm"])
            return a["inward_mm"] + frac * (b["inward_mm"] - a["inward_mm"])
    return None


def offsets(branch):
    trace = before_contact(branch)
    out = {f"descent_{h}mm": crossing(trace, h) for h in (50, 30, 20)}
    out["change_50_to_20mm"] = None
    if out["descent_50mm"] is not None and out["descent_20mm"] is not None:
        out["change_50_to_20mm"] = out["descent_20mm"] - out["descent_50mm"]
    out["at_1s"] = trace[19]["inward_mm"] if len(trace) >= 20 else None
    return out


def paired_offsets(rows, key):
    selected = [r for r in rows if all(r[f"{arm}_{key}"] is not None for arm in ("visible","hidden"))]
    if not selected:
        return {"pairs": 0}
    a, b = (np.array([r[f"{arm}_{key}"] for r in selected]) for arm in ("visible", "hidden"))
    delta = a - b
    layouts = sorted({r["ep"] for r in selected})
    groups = [delta[[r["ep"] == ep for r in selected]] for ep in layouts]
    rng = np.random.default_rng(20261127)
    draws = rng.integers(len(groups), size=(10000, len(groups)))
    means = (np.array([g.sum() for g in groups])[draws].sum(1)
             / np.array([len(g) for g in groups])[draws].sum(1))
    return dict(pairs=len(selected), layouts=len(groups), visible_mean_mm=a.mean(), hidden_mean_mm=b.mean(),
                visible_minus_hidden_mean_mm=delta.mean(), median_mm=np.median(delta),
                min_mm=delta.min(), max_mm=delta.max(), visible_more_inward=int((delta>0).sum()),
                visible_more_inward_ge10=int((delta>=10).sum()), hidden_more_inward_ge10=int((delta<=-10).sum()),
                layout_bootstrap_95_mm=np.quantile(means,[.025,.975]).tolist())


def events(rows):
    out = {}
    for name in ("near","opened_at_goal","correct","tower_contact","contact_by_first_open"):
        a, b = (np.array([r[f"{arm}_{name}"] for r in rows], dtype=bool) for arm in ("visible","hidden"))
        out[name] = dict(visible=int(a.sum()), hidden=int(b.sum()), both=int((a & b).sum()),
                         only_visible=int((a & ~b).sum()), only_hidden=int((~a & b).sum()))
    return out


def main():
    results = [json.loads(p.read_text()) for p in sorted(OUT.glob("[0-9][0-9][0-9]_*.json"))]
    assert len(results) == 16 and len({r["ep"] for r in results}) == 10
    rows = []
    for r in results:
        row = {k:r[k] for k in ("ep","color")}
        shared_count = min(len(before_contact(r[a])) for a in ("visible", "hidden"))
        row["last_common_precontact_step"] = shared_count
        for arm in ("visible","hidden"):
            b = r[arm]
            entry = {k:b[k] for k in ("near","opened_at_goal","correct","first_contact","n_steps")}
            entry["tower_contact"] = b["first_contact"] is not None
            open_step = next((n for n, step in enumerate(b["trace"], 1)
                              if step["xy_mm"] <= 20 and step["width_mm"] >= b["initial_width_mm"]+4), None)
            entry["first_open_step"] = open_step
            entry["contact_by_first_open"] = (b["first_contact"] is not None and
                                              (open_step is None or b["first_contact"] <= open_step))
            entry["height_at_tower_contact_mm"] = (b["trace"][b["first_contact"]-1]["dz_mm"]
                                                    if b["first_contact"] else None)
            entry.update(offsets(b))
            entry["last_common_precontact"] = b["trace"][shared_count-1]["inward_mm"] if shared_count else None
            row.update({f"{arm}_{k}":v for k,v in entry.items()})
        rows.append(row)
    with (OUT/"pairs.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "pairs": len(rows), "layouts": len({r["ep"] for r in rows}),
        "events": events(rows),
        "by_color": {color:events([r for r in rows if r["color"]==color]) for color in ("wood","green")},
        "before_tower_contact": {k:paired_offsets(rows,k) for k in [*offsets(results[0]["visible"]),
                                                                    "last_common_precontact"]},
        "archive_correct_matches": sum(r["visible"]["archive_correct_matches"] for r in results),
        "archive_length_matches": sum(r["visible"]["archive_length_matches"] for r in results),
        "largest_archive_trace_delta_mm": max(r["visible"]["archive_trace_max_xyz_mm"] for r in results),
        "initial_changed_pixels_per_camera": [list(map(int, (min(c), max(c)))) for c in
                                              zip(*(r["hidden"]["changed_pixels"] for r in results))],
    }
    early_pairs = [r for r in rows if all(r[f"{a}_tower_contact"] and not r[f"{a}_opened_at_goal"]
                                          for a in ("visible","hidden"))]
    summary["contact_without_opening_in_both"] = {
        "count": len(early_pairs),
        "cases": [[r["ep"], r["color"]] for r in early_pairs],
        "heights_mm": {a: [r[f"{a}_height_at_tower_contact_mm"] for r in early_pairs]
                       for a in ("visible","hidden")},
    }
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
