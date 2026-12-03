"""Run the paired coordinate-supervision arm after the dense baseline's final evaluation."""
from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

experiment = Path(__file__).resolve().parent
data = experiment.parent
baseline = data.parent / 'three_slot_off_30000'
reference = json.loads((baseline/'run.json').read_text())
assert Path(reference['dataset']).resolve() == data/'lerobot'
model = experiment / 'model'


def stage(name):
    tmp = experiment / 'stage.tmp'
    tmp.write_text(name + '\n')
    tmp.replace(experiment / 'stage.txt')
    print(name, flush=True)


def paired_report():
    def rows(path):
        with (path / 'final_test/episodes.csv').open() as source:
            return {(int(r['layout_id']), r['task']): r for r in csv.DictReader(source)}
    arms = {'baseline': rows(baseline), 'goal_xy': rows(model)}
    before, after = arms.values()
    assert len(before) == 75 and before.keys() == after.keys()
    for k in before:
        for field in ('seed','initial_sha256','target_xy'):
            assert before[k][field] == after[k][field], (k, field)
    common = [k for k in before if before[k]['placed'] == after[k]['placed'] == 'True']
    out = {}
    for name, r in arms.items():
        placed = [row for row in r.values() if row['placed'] == 'True']
        offsets = [abs(float(row['lateral_mm'])) for row in placed]
        same_layout = [i for i in range(5,30) if (i,'left') in common and (i,'right') in common]
        common_shifts = [abs((float(r[i,'left']['lateral_mm']) + float(r[i,'right']['lateral_mm']))/2)
                         for i in same_layout]
        out[name] = dict(rollouts=len(r), placed=len(placed), successes=sum(row['success']=='True' for row in r.values()),
                         lateral_ge10mm_among_placed=sum(x >= 10 for x in offsets),
                         mean_abs_lateral_mm_among_placed=statistics.mean(offsets) if offsets else None,
                         common_placed=len(common), common_left_right_layouts=same_layout,
                         mean_abs_shared_shift_mm=statistics.mean(common_shifts) if common_shifts else None)
    out['goal_xy']['mean_initial_localization_mm'] = statistics.mean(
        float(row['goal_xy_initial_error_mm']) for row in after.values())
    (experiment/'comparison.json').write_text(json.dumps(out,indent=2))


parser = argparse.ArgumentParser()
parser.add_argument('--standalone', action='store_true')
args = parser.parse_args()
if not args.standalone:
    stage('waiting_for_baseline')
    while not (baseline/'complete.json').is_file():
        time.sleep(30)
    assert json.loads((baseline/'complete.json').read_text())['steps'] == 30000
    assert (baseline/'final_test/summary.json').is_file()
if not (model/'complete.json').is_file():
    if not (model/'latest.pt').is_file() and shutil.disk_usage(experiment).free < 16 * 1024**3:
        stage('insufficient_space')
        sys.exit(73)
    stage('training')
    cmd = [sys.executable, '-m', 'lerobot.grad_project.training.train_three_slot_off',
           '--run', str(model), '--dataset-root', reference['dataset'],
           '--repo-id', 'local/panda_three_slots_75ep', '--goal-xy-weight', '0.1']
    if model.exists():
        cmd.append('--resume')
    with (experiment/'train.log').open('a') as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as child:
        while child.poll() is None:
            if shutil.disk_usage(experiment).free < 10 * 1024**3:
                child.terminate()
                stage('insufficient_space')
                sys.exit(73)
            time.sleep(10)
        if child.returncode:
            sys.exit(1)
if args.standalone:
    with (model/'final_test/episodes.csv').open() as source:
        rows = list(csv.DictReader(source))
    placed = [r for r in rows if r['placed'] == 'True']
    assert len(rows) == 75
    result = dict(rollouts=len(rows), placed=len(placed),
                  complete=sum(r['success'] == 'True' for r in rows),
                  lateral_ge10mm_among_placed=sum(abs(float(r['lateral_mm'])) >= 10 for r in placed),
                  mean_initial_localization_mm=statistics.mean(float(r['goal_xy_initial_error_mm']) for r in rows))
    (experiment/'standalone_summary.json').write_text(json.dumps(result, indent=2))
else:
    stage('paired_evaluation_report')
    paired_report()
stage('complete')
