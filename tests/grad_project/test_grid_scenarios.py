"""Fast format/input/solver failure tests; CLI also audits every exported row."""

import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from lerobot.grad_project.simulation.generate_grid_scenarios import (
    COLORS,
    MICROS,
    HEADERS,
    BinaryCSP,
    load_zones,
    read_csv,
    write_xlsx,
    fix_existing_order,
    validate,
)


def fixed_fixture():
    tasks = [[], []]
    for repetition in range(3):
        for base in range(46):
            episode = repetition * 46 + base + 1
            for order in range(5):
                zone = (base + order) % 46
                micro = MICROS[(zone + order + repetition) % 5]
                for task in range(2):
                    tasks[task].append([episode, f'Task {task+1}', order + 1, COLORS[order],
                                        f'Z{(zone + 5*task) % 46 + 1:02}', micro])
    return tasks, [f'Z{i:02}' for i in range(1, 47)]


def test_fixed_color_order_retains_exact_coverage_and_zero_overlap():
    tasks, ids = fixed_fixture()
    result = validate(tasks, ids)
    assert result['passed'] and result['order_mode'] == 'fixed'
    assert fix_existing_order(tasks, ids) == tasks
    tasks[0][0][3], tasks[0][1][3] = tasks[0][1][3], tasks[0][0][3]
    with pytest.raises(ValueError, match='fixed color order'):
        validate(tasks, ids)


def test_grid_requires_current_camera_and_all_ids(tmp_path):
    path = tmp_path / "grid.json"
    grid = {"zones": [{"id": f"Z{i:02}"} for i in range(1, 47)], "cameras": ["agentview"]}
    path.write_text(json.dumps({"grid": grid}))
    assert len(load_zones(path)[0]) == 46
    grid["cameras"] = ["topview"]
    path.write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="agentview"):
        load_zones(path)
    grid["cameras"] = ["agentview"]
    grid["zones"][0]["id"] = "Z02"
    path.write_text(json.dumps(grid))
    with pytest.raises(ValueError, match="Z01"):
        load_zones(path)


def test_infeasible_csp_never_returns_assignment():
    csp = BinaryCSP(5)
    csp.add([0], 0)
    csp.add([0], 1)
    with pytest.raises(RuntimeError, match="no feasible"):
        csp.solve(np.random.default_rng(0), 5, "impossible")


def test_csv_rejects_wrong_header(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("wrong,header\n")
    with pytest.raises(ValueError, match="header"):
        read_csv(path)


def test_xlsx_preserves_strings_numbers_headers_and_sheets(tmp_path):
    tasks = [[[1, f"Task {i}", 1, "RED", "Z01", "중앙"]] for i in (1, 2)]
    path = tmp_path / "scenarios.xlsx"
    write_xlsx(path, tasks)
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        for i, expected in enumerate(tasks, 1):
            sheet = ET.fromstring(archive.read(f"xl/worksheets/sheet{i}.xml"))
            result = []
            for row in sheet.findall("s:sheetData/s:row", ns):
                values = []
                for cell in row:
                    values.append(int(cell.find("s:v", ns).text) if cell.get("t") == "n"
                                  else cell.find("s:is/s:t", ns).text)
                result.append(values)
            assert result == [list(HEADERS), *expected]
            assert sheet.find("s:autoFilter", ns).get("ref") == "A1:F2"


def test_spaced_cycle_preserves_clearance_after_independent_offsets():
    from lerobot.grad_project.simulation.generate_grid_scenarios import spaced_ring, validate_spacing
    ids = [f'Z{i:02}' for i in range(1,47)]
    grid = {'zones': [{'id': z, 'center': [.0625*(i//8), .0625*(i%8)]} for i,z in enumerate(ids)]}
    ring = spaced_ring(ids, grid, np.random.default_rng(20261117), .075, .002)
    tasks = []
    for shift in (0,23):
        tasks.append([[base+1, f'Task {1 if shift == 0 else 2}', order+1, COLORS[order],
                       ids[ring[(base+order+shift)%46]], MICROS[0]]
                      for base in range(46) for order in range(5)])
    result = validate_spacing(tasks, grid, .075, .002)
    assert result['guaranteed_min_m'] >= .075
    for begin in range(0,230,5):
        assert not {r[4] for r in tasks[0][begin:begin+5]} & {r[4] for r in tasks[1][begin:begin+5]}
    tasks[0][1][4] = tasks[0][0][4]
    with pytest.raises(ValueError, match='Spacing failed'):
        validate_spacing(tasks, grid, .075, .002)
