"""Non-colliding floor outlines and texture labels, visible from any camera."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from robosuite.utils.mjcf_utils import new_geom, new_site

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.grid_zones import candidates


def add_overlay_assets(arena, cfg):
    count = len(candidates(cfg))
    folder = lerobot_root() / 'var/custom_goal_pair/grid_label_assets'
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count + 1):
        name = f'grid_label_{i}'
        text = 'Target Area' if i == 0 else f'Z{i:02d}'
        path = folder / f'v2_{name}.png'
        if not path.exists():
            width = 256 if i == 0 else 128
            img = Image.new('RGB', (width, 64), '#e7f4fa')
            draw = ImageDraw.Draw(img)
            font = ImageFont.load_default(size=38 if i == 0 else 50)
            draw.text((width/2, 32), text, fill='#102939', font=font, anchor='mm')
            img.save(path)
        arena.asset.append(ET.Element('texture', name=name, type='2d', file=str(path)))
        arena.asset.append(ET.Element('material', name=name, texture=name, texrepeat='1 1',
                                      texuniform='false', specular='0', reflectance='0'))
        arena.worldbody.append(new_geom(name=name, type='plane', size=[.018, .006, .0001],
            pos=[0, 0, cfg['table_z'] + .0015], group=1, material=name,
            quat=[.7071067811865476, 0, 0, .7071067811865476],
            rgba=[1, 1, 1, 0], contype=0, conaffinity=0, mass=0))
        if i:
            for edge in range(4):
                arena.worldbody.append(new_site(name=f'grid_edge_{i}_{edge}', type='box',
                    pos=[0, 0, cfg['table_z'] + .0014], size=[.001, .001, .0001],
                    rgba=[.05, .45, .8, 0], group=1))


def set_overlay(env, show):
    if not hasattr(env, 'zones'):
        raise RuntimeError('Grid not built')
    model = env.sim.model
    for i in range(len(candidates(env.cfg)) + 1):
        gid = model.geom_name2id(f'grid_label_{i}')
        active = show and i <= len(env.zones)
        model.geom_rgba[gid, 3] = float(active)
        if i == 0:
            xy = env.center + [env.cfg['target_inner_size'][0] / 2 + .035, 0]
            model.geom_pos[gid, :2] = xy
            model.geom_size[gid, :2] = [.04, .010]
        elif i <= len(env.zones):
            z = env.zones[i-1]
            model.geom_pos[gid, :2] = np.array(z.center) + [z.size / 2 - .018, 0]
        if i:
            for edge in range(4):
                sid = model.site_name2id(f'grid_edge_{i}_{edge}')
                model.site_rgba[sid, 3] = float(active)
                if i <= len(env.zones):
                    z = env.zones[i-1]
                    axis, side = edge // 2, -1 if edge % 2 == 0 else 1
                    model.site_pos[sid, :2] = z.center
                    model.site_pos[sid, axis] += side * z.dimensions[axis] / 2
                    model.site_size[sid, :2] = z.dimensions / 2
                    model.site_size[sid, axis] = .0005
    env.show_zone_overlay = bool(show)
    env.sim.forward()
