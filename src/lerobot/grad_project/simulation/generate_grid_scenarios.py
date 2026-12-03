"""Generate and independently audit balanced 46-zone, five-block shooting scripts.

Run with ``python -m lerobot.grad_project.simulation.generate_grid_scenarios``.
Requires NumPy/SciPy, but no simulator, GPU, Excel package, or robot connection.
The CSVs are scripts, not successful demonstrations or executable spawn layouts.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


COLORS = ("RED", "YELLOW", "WOOD", "GREEN", "BLUE")
MICROS = ("중앙", "좌", "우", "상", "하")
HEADERS = ("에피소드", "모드/태스크", "집는 순서", "타겟 색상", "배치 구역", "미세 위치")
DEFAULT_GRID = Path("var/custom_goal_pair/grid_agentview_check.json")
DEFAULT_OUTPUT = Path("var/custom_goal_pair/scenarios_fixed_order_138ep")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_zones(path):
    payload = json.loads(Path(path).read_text())
    grid = payload.get("grid", payload)
    zones = grid["zones"]
    ids = sorted(z["id"] for z in zones)
    require(ids == [f"Z{i:02}" for i in range(1, 47)], "Expected unique Z01..Z46")
    require(grid.get("cameras") == ["agentview"], "Use the current external-agentview grid report")
    return ids, grid


class BinaryCSP:
    """Zero-objective binary MILP: feasibility only, with randomized variable order."""

    def __init__(self, variables):
        self.variables = variables
        self.ri, self.ci, self.lo, self.hi = [], [], [], []

    def add(self, indices, lower, upper=None):
        indices = list(indices)
        self.ri.extend([len(self.lo)] * len(indices))
        self.ci.extend(indices)
        self.lo.append(lower)
        self.hi.append(lower if upper is None else upper)

    def solve(self, rng, seconds, label):
        matrix = coo_matrix(
            (np.ones(len(self.ri)), (self.ri, self.ci)),
            shape=(len(self.lo), self.variables),
        ).tocsc()
        permutation = rng.permutation(self.variables)
        print(f"[{label}] {self.variables} binary variables, {len(self.lo)} constraints", flush=True)
        result = milp(
            np.zeros(self.variables), integrality=np.ones(self.variables), bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix[:, permutation], self.lo, self.hi),
            options={"time_limit": seconds, "mip_rel_gap": 0.0},
        )
        if result.x is None:
            raise RuntimeError(f"{label}: no feasible solution; {result.message}")
        solution = np.zeros(self.variables)
        solution[permutation] = result.x
        require(np.max(np.abs(solution - np.rint(solution))) < 1e-5, f"{label}: nonintegral")
        solution = np.rint(solution).astype(int)
        values = matrix @ solution
        require(np.all(values >= np.array(self.lo) - 1e-7), f"{label}: lower constraint")
        require(np.all(values <= np.array(self.hi) + 1e-7), f"{label}: upper constraint")
        print(f"[{label}] feasible; all constraints verified", flush=True)
        return solution.reshape(-1, 5).argmax(axis=1)


def group_indices(values):
    groups = defaultdict(list)
    for i, value in enumerate(values):
        groups[value].append(i)
    return groups


def assign_labels(rng, seconds, zone, order, episode, color=None, fixed_order=False):
    """Color/zone/episode counts first; then micro-position constrained balancing."""
    csp = BinaryCSP(len(zone) * 5)
    for i in range(len(zone)):
        csp.add(range(i * 5, i * 5 + 5), 1)
    for indices in group_indices(zone).values():
        for value in range(5):
            csp.add((i * 5 + value for i in indices), 3)
    if color is None:
        for indices in group_indices(episode).values():
            for value in range(5):
                csp.add((i * 5 + value for i in indices), 1)
        # Each zone/order occurs three times: use three different colors there.
        for indices in group_indices(list(zip(zone, order))).values():
            for value in range(5):
                csp.add((i * 5 + value for i in indices), 0, 1)
        for indices in group_indices(order).values():
            for value in range(5):
                csp.add((i * 5 + value for i in indices), 27, 28)
    else:
        # Within each zone, each color/order visits three distinct micro-positions.
        for factor in (color, order):
            for indices in group_indices(list(zip(zone, factor))).values():
                for value in range(5):
                    csp.add((i * 5 + value for i in indices), 0, 1)
            for indices in group_indices(factor).values():
                for value in range(5):
                    csp.add((i * 5 + value for i in indices), 27, 28)
        # 690/125=5.52: best possible global three-factor cell balance is 5 or 6.
        if not fixed_order:
            for indices in group_indices(list(zip(color, order))).values():
                for value in range(5):
                    csp.add((i * 5 + value for i in indices), 5, 6)
    return csp.solve(rng, seconds, "color" if color is None else "micro")


def spaced_ring(ids, grid, rng, minimum, micro_m):
    """Min-conflicts CSP: every circular five-zone window must be separated.

    The extra 2*micro_m is a worst-case bound for independent spawn offsets.
    A half-ring shift then preserves spacing and provides disjoint Task2 sets.
    """
    centers = {z['id']: z['center'] for z in grid['zones']}
    xy = np.array([centers[z] for z in ids])
    bad = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1) < minimum + 2*micro_m - 1e-10
    left = np.repeat(np.arange(46), 4)
    right = (left + np.tile(np.arange(1, 5), 46)) % 46
    def conflicts(ring):
        return int(bad[ring[left], ring[right]].sum())
    for _ in range(30):
        ring = rng.permutation(46)
        score = conflicts(ring)
        for step in range(10000):
            if score == 0:
                return ring
            a, b = rng.choice(46, 2, replace=False)
            ring[a], ring[b] = ring[b], ring[a]
            new = conflicts(ring)
            temperature = max(.05, .7 * (1 - step / 10000))
            if new <= score or rng.random() < np.exp((score-new)/temperature):
                score = new
            else:
                ring[a], ring[b] = ring[b], ring[a]
    raise RuntimeError('No spacing-feasible zone cycle found; no invalid CSV written')


def validate_spacing(tasks, grid, minimum, micro_m):
    centers = {z['id']: np.array(z['center']) for z in grid['zones']}
    lower_bounds = []
    for rows in tasks:
        for begin in range(0, len(rows), 5):
            xy = np.array([centers[r[4]] for r in rows[begin:begin+5]])
            distances = np.linalg.norm(xy[:, None]-xy[None, :], axis=-1)
            lower = float(distances[np.triu_indices(5, 1)].min() - 2*micro_m)
            require(lower >= minimum - 1e-10, f'Spacing failed {rows[begin][1]} EP{rows[begin][0]}')
            lower_bounds.append(lower)
    return dict(passed=True, required_m=minimum, micro_offset_m=micro_m,
                guaranteed_min_m=min(lower_bounds), checked_episodes=len(lower_bounds))


def generate(ids, seed, seconds, order_mode="fixed", grid=None, minimum=0., micro_m=.002):
    rng = np.random.default_rng(seed)
    ring = spaced_ring(ids, grid, rng, minimum, micro_m) if minimum else rng.permutation(46)
    zone = []
    # Each of three cyclic rounds gives every zone each pick order once.
    # Randomize the ring, bases, and offset-to-order mapping, not output EP IDs.
    for _ in range(3):
        offsets = rng.permutation(5)
        for base in rng.permutation(46):
            zone.extend(ring[(base + offsets) % 46].tolist())
    order = list(range(1, 6)) * 138
    episode = [i // 5 + 1 for i in range(690)]
    color = np.array(order) - 1 if order_mode == "fixed" else assign_labels(rng, seconds, zone, order, episode)
    micro = assign_labels(rng, seconds, zone, order, episode, color, fixed_order=order_mode == "fixed")

    # AllDifferent CSP on a global zone permutation. A source zone may map only
    # to zones absent from EVERY same-number Task1 episode containing the source.
    allowed = np.ones((46, 46), dtype=bool)
    for start in range(0, 690, 5):
        present = zone[start:start + 5]
        allowed[np.ix_(present, present)] = False
    row_perm, col_perm = rng.permutation(46), rng.permutation(46)
    match = maximum_bipartite_matching(csr_matrix(allowed[row_perm][:, col_perm]), perm_type="column")
    require(np.all(match >= 0), "No zero-overlap Task2 zone permutation exists")
    shift = (dict(zip(ring.tolist(), np.roll(ring, -23).tolist())) if minimum else
             dict(zip(row_perm.tolist(), col_perm[match].tolist())))
    tasks = []
    for task in (1, 2):
        tasks.append([
            [episode[i], f"Task {task}", order[i], COLORS[color[i]],
             ids[zone[i] if task == 1 else shift[zone[i]]], MICROS[micro[i]]]
            for i in range(690)
        ])
    return tasks, {ids[a]: ids[b] for a, b in sorted(shift.items())}


def count_table(rows, columns):
    counts = Counter(tuple(row[i] for i in columns) for row in rows)
    return [{"values": list(key), "count": value} for key, value in sorted(counts.items())]


def validate(tasks, ids, order_mode="fixed"):
    """Independent output-level checks, unrelated to the CSP matrix implementation."""
    require(len(tasks) == 2, "Expected two tasks")
    require(order_mode in ("fixed", "variable"), "Unknown order mode")
    fixed = order_mode == "fixed"
    reports = {}
    for number, rows in enumerate(tasks, 1):
        label = f"Task {number}"
        require(len(rows) == 690, f"{label}: need 690 rows")
        require([(r[0], r[2]) for r in rows] == [(e, o) for e in range(1, 139) for o in range(1, 6)],
                f"{label}: episode/order sorting or continuity")
        require(all(len(r) == 6 and r[1] == label and r[3] in COLORS and r[4] in ids and r[5] in MICROS
                    for r in rows), f"{label}: invalid schema/value")
        if fixed:
            require(all(r[3] == COLORS[r[2] - 1] for r in rows), f"{label}: fixed color order violated")
        for e in range(138):
            part = rows[e * 5:e * 5 + 5]
            require({r[3] for r in part} == set(COLORS), f"{label}: duplicate/missing color EP{e+1}")
            require(len({r[4] for r in part}) == 5, f"{label}: duplicate zone EP{e+1}")
        zone_counts = Counter(r[4] for r in rows)
        require(zone_counts == Counter({z: 15 for z in ids}), f"{label}: zone total")
        for column, values in ((3, COLORS), (2, range(1, 6)), (5, MICROS)):
            counts = Counter((r[4], r[column]) for r in rows)
            require(counts == Counter({(z, v): 3 for z in ids for v in values}),
                    f"{label}: zone/factor {column} not exactly three")
        pairs = {}
        independent_pairs = ((3, 5), (2, 5)) if fixed else ((3, 2), (3, 5), (2, 5))
        for a, b in independent_pairs:
            counts = Counter((r[a], r[b]) for r in rows)
            require(len(counts) == 25 and set(counts.values()) <= {27, 28}, f"{label}: pair balance")
            pairs[f"{HEADERS[a]} × {HEADERS[b]}"] = count_table(rows, (a, b))
        triple = Counter((r[3], r[2], r[5]) for r in rows)
        require(len(triple) == (25 if fixed else 125) and
                set(triple.values()) <= ({27, 28} if fixed else {5, 6}), f"{label}: triple balance")
        for a, b in independent_pairs:
            counts = Counter((r[4], r[a], r[b]) for r in rows)
            require(max(counts.values()) == 1, f"{label}: repeated within-zone factor pair")
        reports[label] = {
            "episodes": 138, "rows": 690, "zones": 46,
            "zone_color_count": 3, "zone_order_count": 3, "zone_micro_count": 3,
            "order_mode": order_mode, "fixed_color_order": list(COLORS) if fixed else None,
            "pair_count_range": [27, 28], "triple_count_range": [27, 28] if fixed else [5, 6],
            "within_zone_pair_max": 1, "pair_tables": pairs,
            "triple_table": count_table(rows, (3, 2, 5)),
            "zone_color_table": count_table(rows, (4, 3)),
            "zone_order_table": count_table(rows, (4, 2)),
            "zone_micro_table": count_table(rows, (4, 5)),
        }
    overlaps = []
    for e in range(138):
        a, b = (rows[e * 5:e * 5 + 5] for rows in tasks)
        overlaps.append(len({r[4] for r in a} & {r[4] for r in b}))
        require(all(x[:4] == y[:1] + ["Task 1"] + y[2:4] and x[5] == y[5]
                    for x, y in zip(a, b)), "Paired color/order/micro changed")
    require(max(overlaps) == 0, "Same-episode Task1/Task2 zone-set overlap")
    mapping = defaultdict(set)
    for a, b in zip(*tasks):
        mapping[a[4]].add(b[4])
    require(all(len(v) == 1 for v in mapping.values()) and len(set.union(*mapping.values())) == 46,
            "Task2 remapping is not a bijection")
    return {"passed": True, "order_mode": order_mode, "tasks": reports, "same_episode_overlap_counts": overlaps}


def fix_existing_order(tasks, ids):
    """Keep original EP/order/zone/micro assignments; change only color labels."""
    import copy
    mode = "fixed" if all(r[3] == COLORS[r[2] - 1] for rows in tasks for r in rows) else "variable"
    validate(tasks, ids, order_mode=mode)
    result = copy.deepcopy(tasks)
    for rows in result:
        for r in rows:
            r[3] = COLORS[r[2] - 1]
    validate(result, ids, order_mode="fixed")
    return result


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        require(tuple(next(reader)) == HEADERS, "CSV header mismatch")
        return [[int(r[0]), r[1], int(r[2]), *r[3:]] for r in reader]


def write_xlsx(path, tasks):
    """Minimal standard OOXML workbook, inline strings, no extra dependency."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct = "http://schemas.openxmlformats.org/package/2006/content-types"
    tag = lambda name: f"{{{ns}}}{name}"
    workbook = ET.Element(tag("workbook"))
    sheets = ET.SubElement(workbook, tag("sheets"))
    relationships = ET.Element(f"{{{pkg}}}Relationships")
    types = ET.Element(f"{{{ct}}}Types")
    ET.SubElement(types, f"{{{ct}}}Default", Extension="rels", ContentType="application/vnd.openxmlformats-package.relationships+xml")
    ET.SubElement(types, f"{{{ct}}}Default", Extension="xml", ContentType="application/xml")
    ET.SubElement(types, f"{{{ct}}}Override", PartName="/xl/workbook.xml", ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml")
    root_rel = ET.Element(f"{{{pkg}}}Relationships")
    ET.SubElement(root_rel, f"{{{pkg}}}Relationship", Id="rId1", Type=rel + "/officeDocument", Target="xl/workbook.xml")
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for i, rows in enumerate(tasks, 1):
            ET.SubElement(sheets, tag("sheet"), name=f"Task{i}", sheetId=str(i), attrib={f"{{{rel}}}id": f"rId{i}"})
            ET.SubElement(relationships, f"{{{pkg}}}Relationship", Id=f"rId{i}", Type=rel + "/worksheet", Target=f"worksheets/sheet{i}.xml")
            ET.SubElement(types, f"{{{ct}}}Override", PartName=f"/xl/worksheets/sheet{i}.xml", ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml")
            sheet = ET.Element(tag("worksheet"))
            views = ET.SubElement(sheet, tag("sheetViews"))
            view = ET.SubElement(views, tag("sheetView"), workbookViewId="0")
            ET.SubElement(view, tag("pane"), ySplit="1", topLeftCell="A2", activePane="bottomLeft", state="frozen")
            cols = ET.SubElement(sheet, tag("cols"))
            ET.SubElement(cols, tag("col"), min="1", max="6", width="18", customWidth="1")
            data = ET.SubElement(sheet, tag("sheetData"))
            for j, row in enumerate([HEADERS, *rows], 1):
                element = ET.SubElement(data, tag("row"), r=str(j))
                for k, value in enumerate(row):
                    cell = ET.SubElement(element, tag("c"), r=f"{chr(65+k)}{j}", t="n" if isinstance(value, int) else "inlineStr")
                    if isinstance(value, int):
                        ET.SubElement(cell, tag("v")).text = str(value)
                    else:
                        ET.SubElement(ET.SubElement(cell, tag("is")), tag("t")).text = str(value)
            ET.SubElement(sheet, tag("autoFilter"), ref=f"A1:F{len(rows)+1}")
            archive.writestr(f"xl/worksheets/sheet{i}.xml", ET.tostring(sheet, encoding="utf-8", xml_declaration=True))
        for name, xml in (("xl/workbook.xml", workbook), ("xl/_rels/workbook.xml.rels", relationships),
                          ("_rels/.rels", root_rel), ("[Content_Types].xml", types)):
            archive.writestr(name, ET.tostring(xml, encoding="utf-8", xml_declaration=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-report", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--solve-seconds", type=float, default=180)
    parser.add_argument("--order-mode", choices=["fixed", "variable"], default="fixed")
    parser.add_argument("--min-center-distance", type=float, default=0., help="Enforce spacing in metres before offsets")
    parser.add_argument("--micro-mm", type=float, default=2.)
    parser.add_argument("--from-scenarios", type=Path, help="Fix color order in existing CSVs without changing zones/micro labels")
    args = parser.parse_args()
    require(not args.output.exists(), f"Output already exists: {args.output}; select a new path")
    ids, grid = load_zones(args.grid_report)
    if args.from_scenarios:
        require(args.order_mode == "fixed", "--from-scenarios requires fixed order")
        source_tasks = [read_csv(args.from_scenarios / f"Task{i}_138ep_Scenario.csv") for i in (1, 2)]
        tasks = fix_existing_order(source_tasks, ids)
        shift = {a[4]: b[4] for a, b in zip(*tasks)}
    else:
        tasks, shift = generate(ids, args.seed, args.solve_seconds, args.order_mode,
                                grid, args.min_center_distance, args.micro_mm/1000)
    report = validate(tasks, ids, args.order_mode)
    if args.min_center_distance:
        report['spacing'] = validate_spacing(tasks, grid, args.min_center_distance, args.micro_mm/1000)
    args.output.mkdir(parents=True)
    paths = []
    for i, rows in enumerate(tasks, 1):
        path = args.output / f"Task{i}_138ep_Scenario.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)
            writer.writerows(rows)
        paths.append(path)
    validate([read_csv(p) for p in paths], ids, args.order_mode)
    workbook = args.output / "Task1_Task2_138ep_Scenarios.xlsx"
    write_xlsx(workbook, tasks)
    report.update({
        "seed": args.seed, "order_mode": args.order_mode, "grid_report": str(args.grid_report.resolve()),
        "source_scenarios": str(args.from_scenarios.resolve()) if args.from_scenarios else None,
        "source_csv_sha256": {f"Task{i}": hashlib.sha256((args.from_scenarios / f"Task{i}_138ep_Scenario.csv").read_bytes()).hexdigest()
                              for i in (1, 2)} if args.from_scenarios else None,
        "grid_sha256": hashlib.sha256(args.grid_report.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "task2_zone_mapping": shift, "cameras": grid["cameras"],
        "algorithm": "fixed-order relabel of validated existing CSP schedule" if args.from_scenarios else
                     "cyclic zone/order coverage + binary MILP CSP + bipartite AllDifferent matching",
        "independence_note": "Fixed mode deliberately couples color and order. Micro-position/color and micro-position/order pairs are27/28; zone/factor counts exactly3. Variable mode additionally balances all125 triples at5/6.",
        "execution_note": "Schedule only. Collector checks geometry; distinct zones do not prove gripper clearance or collection success. Fixed mode always RED,YELLOW,WOOD,GREEN,BLUE.",
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*paths, workbook]},
    })
    (args.output / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (args.output / "grid_snapshot.json").write_text(json.dumps(grid, ensure_ascii=False, indent=2))
    print(json.dumps({"passed": True, "episodes_per_task": 138, "rows_per_task": 690,
                      "same_episode_overlap": 0, "output": str(args.output.resolve())}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
