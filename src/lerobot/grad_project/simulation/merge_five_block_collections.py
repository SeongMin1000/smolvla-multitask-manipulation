"""Merge complete, disjoint accepted scenario sets using local hard links.

Source runs and failed attempts remain untouched. Different expert strategies
are explicitly preserved in source protocols and each record's metadata.
"""
import argparse
import hashlib
import html
import json
import os
import shutil
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def merge(sources, output, expected_episodes=138):
    fields = ('fps', 'cameras', 'image_size', 'image_transform', 'micro_mm',
              'micro_camera', 'state', 'action', 'acceptance', 'config_sha256',
              'csv_sha256', 'grid_sha256')
    protocol, config, selected, origins = None, None, {}, []
    for source in sources:
        current = read(source / 'protocol.json')
        scene = read(source / 'scene_config.json')
        if current['physics_only']:
            raise ValueError('Cannot merge physics-only records')
        if protocol is None:
            protocol, config = current, scene
        elif scene != config or any(current[k] != protocol[k] for k in fields):
            raise ValueError('Incompatible scene / recording / scenario protocol')
        accepted = read(source / 'accepted.json')
        if len(accepted) != len(set(accepted)):
            raise ValueError('Duplicate accepted filenames')
        records = {r['file']: r for r in read(source / 'summary.json')}
        origins.append(dict(path=str(source.resolve()), protocol=current,
                            accepted_sha256=hashlib.sha256((source / 'accepted.json').read_bytes()).hexdigest()))
        for name in accepted:
            if Path(name).name != name:
                raise ValueError('Expected local basename')
            r = records[name]
            key = (r['task'], r['episode_plan']['episode'])
            if key in selected:
                raise ValueError(f'Duplicate scenario {key}')
            if not r['success'] or not r['video'] or not r['final'][r['task']]:
                raise ValueError('Invalid accepted episode')
            for filename in (name, r['video'], r['name'] + '.json'):
                if Path(filename).name != filename or not (source / filename).is_file():
                    raise ValueError('Missing or nonlocal accepted artifact')
            selected[key] = (source, r)
    expected = {(task, ep) for task in ('slot', 'stack') for ep in range(1, expected_episodes + 1)}
    if set(selected) != expected:
        raise ValueError(f'Incomplete scenario set: missing={sorted(expected - set(selected))}, '
                         f'extra={sorted(set(selected) - expected)}')
    # Validate everything before creating a destination. No partial set is promoted.
    output.mkdir(parents=True, exist_ok=False)
    for filename in ('scene_config.json', 'Task1_138ep_Scenario.csv', 'Task2_138ep_Scenario.csv',
                     'scenario_grid.json', 'grid_report.json', 'preflight.json'):
        shutil.copy2(sources[0] / filename, output / filename)
    merged_protocol = dict(protocol, merged_sources=origins)
    # Individual source hashes, not the first run's implementation, govern this merge.
    merged_protocol.pop('source_sha256', None)
    (output / 'protocol.json').write_text(json.dumps(merged_protocol, indent=2))
    records, accepted, provenance, sections = [], [], [], []
    for key in sorted(selected):
        source, r = selected[key]
        for name in (r['file'], r['video'], r['name'] + '.json'):
            os.link(source / name, output / name)
        records.append(r)
        accepted.append(r['file'])
        provenance.append(dict(file=r['file'], source=str(source.resolve()), task=key[0], episode=key[1]))
        sections.append(f'<h2>{html.escape(r["name"])}</h2>'
                        f'<video controls preload="none" src="{html.escape(r["video"], quote=True)}"></video>')
    for name, value in (('summary.json', records), ('accepted.json', accepted),
                        ('merge_provenance.json', provenance)):
        (output / name).write_text(json.dumps(value, indent=2))
    (output / 'index.html').write_text('<meta charset="utf-8"><title>5블록 성공 시연</title>'
        '<style>body{background:#15202b;color:white}video{width:100%;max-width:1024px}</style>'
        '<h1>Task 1·2 성공 시연</h1>' + ''.join(sections))
    (output / 'COMPLETE').write_text(f'{len(accepted)} accepted RGB episodes; conversion verification pending.\n')
    print(json.dumps(dict(output=str(output), accepted=len(accepted), hardlinked=True)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sources', nargs='+', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    merge(args.sources, args.output)
