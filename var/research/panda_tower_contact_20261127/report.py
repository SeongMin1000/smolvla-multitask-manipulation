"""Report by state and aggregate paired diagnostic outcomes."""
import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent


def summarize():
    cases = [json.loads(p.read_text()) for p in sorted(OUT.glob("[0-9][0-9][0-9]_*.json"))]
    assert len(cases) == 7
    rows = []
    for case in cases:
        on, off = case["on"], case["off"]
        r = {k:case[k] for k in ("ep","color","precontact_max_mm","archive_max_mm")}
        r["first_contact_pair"] = " / ".join(on["first_contact_geoms"])
        assert off["first_contact"] is None and on["first_contact"] is not None
        for name,b in (("on",on),("off",off)):
            for key in ("near","reached_5mm_while_held","block_table_near_goal","opened_at_goal","negative_at_goal",
                        "stable","correct","final_held","final_xy_mm","min_abs_dz_near_mm","last_pile_ok"):
                r[f"{name}_{key}"] = b[key]
            r[f"{name}_near_table_released"] = any(s["xy_mm"]<=20 and s["on_table"] and not s["held"] for s in b["trace"])
            r[f"{name}_open_commands"] = sum(s["open_cmd"] < 0 for s in b["trace"])
            r[f"{name}_final_strict"] = b["trace"][-1]["strict"]
            r[f"{name}_steps"] = b["n_steps"]
        r["contact_on_height_mm"] = on["trace"][on["first_contact"]-1]["dz_mm"]
        r["archive_contact_step_delta"] = on["first_contact"] - case["archive_first_contact"]
        rows.append(r)
    with (OUT/"paired.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = ("near","reached_5mm_while_held","block_table_near_goal","near_table_released","opened_at_goal",
               "negative_at_goal","correct","final_held","last_pile_ok","final_strict")
    def counts(rows):
        return {metric:{arm:sum(r[f"{arm}_{metric}"] for r in rows) for arm in ("on","off")} for metric in metrics}
    info = dict(states=len(cases),layouts=len({r["ep"] for r in rows}),counts=counts(rows),
                by_color={c:counts([r for r in rows if r["color"]==c]) for c in ("green","wood")},
                no_forbidden_contact_off=all(c["off"]["first_contact"] is None for c in cases),
                max_precontact_delta_mm=max(r["precontact_max_mm"] for r in rows),
                max_archive_trace_difference_mm=max(r["archive_max_mm"] for r in rows),
                max_archive_first_contact_step_difference=max(abs(r["archive_contact_step_delta"]) for r in rows))
    (OUT/"summary.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    summarize()
