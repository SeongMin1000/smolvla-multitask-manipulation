"""Summarize event-aligned trajectories. All coordinates and distances are millimetres."""
import csv
import gzip
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "custom_goal_pair"
MODELS = {"single": "three_slot_single_left_30k_seed42", "joint": "three_slot_off_30000"}


def read_trace(label, layout):
    with gzip.open(HERE / "frames" / f"{label}_{layout:02d}.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    return {k: np.array([r[k] for r in rows]) if k in {"cell", "next_phase"} else
            np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in rows[0]}


def read_results(path):
    with path.open() as stream:
        return {int(r["layout_id"]): r for r in csv.DictReader(stream) if r["task"] == "left"}


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def xyz(data, body):
    return np.column_stack([data[f"{body}_{axis}"] for axis in "xyz"])


def magnitude(delta):
    return float(np.linalg.norm(delta))


def descent_profile(data, heights):
    block, hand = xyz(data, "block"), xyz(data, "hand")
    z = block[:,2]
    release = first((data["lifted"] == 1) & (data["touch"] == 0) & (data["table"] == 1))
    limit = len(z)-1 if release is None else release
    after = 0
    profile = []
    for h in heights:
        crossed = np.r_[False, (z[:-1] > h) & (z[1:] <= h)]
        mask = crossed & (np.maximum.accumulate(z) >= h+5) & (data["grasp"] == 1)
        step = first(mask & (data["step"] > after) & (data["step"] <= limit))
        if step is None:
            profile.append(None)
            continue
        w = (h - z[step-1]) / (z[step]-z[step-1])
        profile.append((step, (1-w)*block[step-1]+w*block[step], (1-w)*hand[step-1]+w*hand[step]))
        after = step
    return profile


def summarize(label, lid, data, expert, original, replay):
    branch = first(expert["next_phase"] == "branch")
    block, hand = xyz(data, "block"), xyz(data, "hand")
    ref_block, ref_hand = xyz(expert, "block")[branch], xyz(expert, "hand")[branch]
    goal = np.array([data["goal_x"][0], data["goal_y"][0]])
    t = data["step"]
    release = first((data["lifted"] == 1) & (data["touch"] == 0) & (data["table"] == 1))
    correct = first((data["lifted"] == 1) & (data["stable"] >= 10) & (data["cell"] == "left"))
    landing = first((data["lifted"] == 1) & (data["table"] == 1))
    # Use the first downward crossing of the expert's actual branch altitude while
    # grasping, once the block rose 5 mm above that height. No wall-clock alignment.
    z = block[:, 2]
    past_peak = np.maximum.accumulate(z) >= ref_block[2] + 5
    downward = np.r_[False, (z[:-1] > ref_block[2]) & (z[1:] <= ref_block[2])]
    hover = first(downward & past_peak & (data["grasp"] == 1) & (t <= (release if release is not None else t[-1])))
    eligible = np.flatnonzero((data["grasp"] == 1) & (data["lifted"] == 1) &
                              (t <= (release if release is not None else t[-1])))
    closest = int(eligible[np.argmin(np.linalg.norm(block[eligible] - ref_block, axis=1))]) if len(eligible) else None
    row = dict(model=label, layout_id=lid, final_placed=int(replay["placed"] == "True"),
               final_success=int(replay["success"] == "True"), final_failure=replay["failure"],
               identical_initial_seed=(original["initial_sha256"], original["seed"]) == (replay["initial_sha256"], replay["seed"]),
               identical_outcome=all(original[k] == replay[k] for k in ["steps","placed","returned","success","actual_slot","failure","lifted"]),
               original_xy_difference_mm=abs(float(original["xy_error_mm"]) - float(replay["xy_error_mm"])),
               expert_hover_step=branch, expert_hover_height_mm=ref_block[2], hover_step=hover,
               hover_block_xy_mm=None, hover_hand_xy_mm=None, hover_hand_z_delta_mm=None,
               hover_block_dx_mm=None, hover_block_dy_mm=None, hover_grip_offset_xy_mm=None,
               closest_hover_3d_mm=magnitude(block[closest]-ref_block) if closest is not None else None,
               first_table_step=landing, first_table_xy_mm=magnitude(block[landing,:2]-goal) if landing is not None else None,
               release_step=release, release_cell=data["cell"][release] if release is not None else "",
               release_xy_mm=None, release_dx_mm=None, release_dy_mm=None,
               first_stable_left_step=correct, recontact_after_release=None, regrasp_after_release=None,
               hand_rise_before_recontact_mm=None, recontact_after_stable_left=None,
               max_xy_move_after_release_mm=None, end_xy_move_after_release_mm=None,
               max_xy_move_after_stable_left_mm=None, end_xy_mm=float(replay["xy_error_mm"]),
               end_dx_mm=block[-1,0]-goal[0], end_dy_mm=block[-1,1]-goal[1], end_touch=int(data["touch"][-1]),
               end_table=int(data["table"][-1]), end_grasp=int(data["grasp"][-1]))
    if hover is not None:
        # Interpolate both positions to the same physical height between control steps.
        w = (ref_block[2] - z[hover-1]) / (z[hover] - z[hover-1])
        bp = block[hover-1] + w*(block[hover]-block[hover-1])
        hp = hand[hover-1] + w*(hand[hover]-hand[hover-1])
        bd, hd = bp - ref_block, hp - ref_hand
        row.update(hover_block_xy_mm=magnitude(bd[:2]), hover_hand_xy_mm=magnitude(hd[:2]),
                   hover_block_dx_mm=bd[0], hover_block_dy_mm=bd[1], hover_hand_z_delta_mm=hd[2],
                   hover_grip_offset_xy_mm=magnitude((hd-bd)[:2]))
    if release is not None:
        delta = block[release,:2] - goal
        movement = np.linalg.norm(block[release:,:2] - block[release,:2], axis=1)
        touch_again = first((t > release) & (data["touch"] == 1))
        row.update(release_xy_mm=magnitude(delta), release_dx_mm=delta[0], release_dy_mm=delta[1],
                   recontact_after_release=touch_again,
                   regrasp_after_release=first((t > release) & (data["grasp"] == 1)),
                   hand_rise_before_recontact_mm=None if touch_again is None else hand[release:touch_again+1,2].max()-hand[release,2],
                   max_xy_move_after_release_mm=movement.max(), end_xy_move_after_release_mm=movement[-1])
    if correct is not None:
        row.update(recontact_after_stable_left=first((t > correct) & (data["touch"] == 1)),
                   max_xy_move_after_stable_left_mm=np.linalg.norm(block[correct:,:2] - block[correct,:2], axis=1).max())
    return row


def main():
    rows = []
    tracks = []
    for label, folder in MODELS.items():
        originals = read_results(RUNS / folder / "final_test/episodes.csv")
        replays = read_results(HERE / label / "episodes.csv")
        assert set(replays) == set(originals) == set(range(5, 30))
        for lid, replay in replays.items():
            data, ref = read_trace(label, lid), read_trace("expert", lid)
            row = summarize(label, lid, data, ref, originals[lid], replay)
            rows.append(row)
            heights = [row["expert_hover_height_mm"], 90., 60., 30., 15.]
            for h, pred, script in zip(heights, descent_profile(data, heights), descent_profile(ref, heights), strict=True):
                assert script is not None
                track = dict(model=label,layout_id=lid,height_mm=h,step=None,block_dx_mm=None,
                             block_dy_mm=None,block_xy_mm=None,hand_xy_mm=None)
                if pred is not None:
                    step, bp, hp = pred
                    bd = bp-script[1]
                    track.update(step=step,block_dx_mm=bd[0],block_dy_mm=bd[1],block_xy_mm=magnitude(bd[:2]),
                                 hand_xy_mm=magnitude((hp-script[2])[:2]))
                tracks.append(track)
    with (HERE / "phase_events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / "descent_by_height.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tracks[0])
        writer.writeheader()
        writer.writerows(tracks)
    print("matching initial states and seeds:", sum(r["identical_initial_seed"] for r in rows))
    print("matching final outcomes and steps:", sum(r["identical_outcome"] for r in rows))
    print("maximum change in endpoint XY error (mm):", max(r["original_xy_difference_mm"] for r in rows))


if __name__ == "__main__":
    main()
