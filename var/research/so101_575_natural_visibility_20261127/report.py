"""Analyze preselected, episode-disjoint native observations from the original 575 run."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def area(corners):
    points = np.array([p.split(",") for p in corners.split()], dtype=float)
    x, y = points.T
    return abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 200


def read_audit(pairs):
    records = []
    lines = (OUT / "blind_polygons.txt").read_text().splitlines() + (OUT / "remaining_polygons.txt").read_text().splitlines()
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        side, block, tape = line.split("|")
        records.append((int(side[:-1]), side[-1], area(block), sum(area(p) for p in tape.split(";"))))
    df = pd.DataFrame(records, columns=["pair", "side", "block", "border"])
    wide = df.pivot(index="pair", columns="side", values=["block", "border"])
    sign = np.where(pairs.set_index("pair").loc[wide.index, "a_is_hi"], 1, -1)
    assert len(df) == 106 and len(wide) == len(pairs) and wide.notna().all().all()
    audit = pd.DataFrame({
        "manual_block_gap_pp": sign * (wide.block.A - wide.block.B),
        "manual_border_reduction_pp": sign * (wide.border.B - wide.border.A),
    })
    return audit


def describe(frame, key="delta_mm"):
    if frame.empty:
        return {"n": 0}
    x = frame[key].to_numpy()
    rng = np.random.default_rng(11671)
    groups = [g[key].to_numpy() for _, g in frame.groupby("color")]
    resampled = np.column_stack([rng.choice(g, (20000, len(g))).mean(axis=1) for g in groups])
    ci = np.quantile(np.average(resampled, axis=1, weights=[len(g) for g in groups]), [.025, .975])
    return {"n": len(x), "mean_mm": float(x.mean()), "ci95_mm": ci.tolist(),
            "median_mm": float(np.median(x)), "n_weaker": int((x < 0).sum()),
            "n_stronger": int((x > 0).sum()), "equal_color_mean_mm": float(np.mean([g.mean() for g in groups]))}


def main():
    pairs = pd.read_csv(OUT / "candidate_pairs.csv")
    audit = read_audit(pairs)
    audit.to_csv(OUT / "manual_audit.csv")
    pred = pd.read_csv(OUT / "prompt_responses.csv")
    scenes = pd.read_csv(OUT / "scenes.csv")
    assert len(pred) == 1695 and set(pred["index"]) == set(scenes["index"]) and pred["index"].is_unique
    assert set(zip(pred.ep, pred.color, pred.frame)) == set(zip(scenes.ep, scenes.color, scenes.frame))
    assert len(set(pairs.hi) | set(pairs.lo)) == 2 * len(pairs)
    measures = ["frame", "seed0_mm", "seed1_mm", "seed2_mm", "response_mm"]
    for side in ("hi", "lo"):
        values = pred[["ep", "color", *measures]].rename(columns={"ep": side, **{k: f"{side}_{k}" for k in measures}})
        pairs = pairs.merge(values, on=[side, "color"], validate="one_to_one")
    pairs["delta_mm"] = pairs.hi_response_mm - pairs.lo_response_mm
    pairs = pairs.join(audit, on="pair")
    audited = pairs.dropna(subset=["manual_block_gap_pp"]).copy()
    b, t = audited.manual_block_gap_pp, audited.manual_border_reduction_pp
    agree = (b > 0) & (t > 0)
    reverse = (b < 0) & (t < 0)
    # Sensitivity check with hand outlined areas, including reversed rankings.
    consistent = (agree | reverse) & (b.abs() >= 2) & (t.abs() >= 2)
    audited["manual_oriented_delta_mm"] = np.sign(b) * audited.delta_mm
    pairs["manual_agree_both"] = agree
    pairs["manual_both_gaps_at_least_2pp"] = consistent
    pairs["manual_oriented_delta_mm"] = audited.manual_oriented_delta_mm
    report = {
        "checkpoint_step": 285000, "n_episodes": int(scenes.ep.nunique()), "n_frames": len(scenes),
        "auto": describe(pairs), "low_response_mm": float(pairs.lo_response_mm.mean()),
        "high_response_mm": float(pairs.hi_response_mm.mean()),
        "mean_auto_block_and_border_gaps_pp": pairs[["block_gap_pp", "tape_gap_pp"]].mean().tolist(),
        "median_pose_differences_fk_mm_and_joint_rms_native_units": pairs[["tip", "rms"]].median().tolist(),
        "by_color": {k: describe(g) for k, g in pairs.groupby("color")},
        "means_by_inference_draw_mm": [(pairs[f"hi_seed{i}_mm"] - pairs[f"lo_seed{i}_mm"]).mean() for i in range(3)],
        "manual_audit": {"n": len(audited), "n_agree_both": int(agree.sum()), "n_reversed_both": int(reverse.sum()),
                         "n_mixed_or_tie": int((~(agree | reverse)).sum()),
                         "agree_block": int((b > 0).sum()), "agree_border": int((t > 0).sum()),
                         "gaps_both_at_least_2pp": describe(audited[consistent], "manual_oriented_delta_mm"),
                         "n_2pp_by_color": {k: len(g) for k,g in audited[consistent].groupby("color")},
                         "all_consistent_signs": describe(audited[agree | reverse], "manual_oriented_delta_mm")},
    }
    pairs.sort_values("pair").to_csv(OUT / "paired_results.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
