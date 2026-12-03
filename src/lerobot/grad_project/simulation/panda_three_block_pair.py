"""Paired RGB slot and stack demonstrations in the fixed-board Panda scene."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lerobot.grad_project.simulation.collect_custom_goal_pair import control, state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import load_config, make_env
from lerobot.grad_project.simulation.panda_three_slots import CAMERAS, CELL, HZ, LINE, segment

COLORS = ("red", "yellow", "green")
TASKS = ("slot", "stack")
PROMPTS = {
    "slot": "Pick up the 3 blocks in sequence (red, yellow, green), then place each block separately into its designated target position.",
    "stack": "Pick up the 3 blocks in sequence (red, yellow, green), then hover over the target area and stack each block on top of the previous block.",
}
ANCHORS = ((.115, 0.), (.115, -.098), (.115, .098))
IMAGE_SIZE = 512
PLACEMENT_RADIUS_MM = {"slot": 8., "stack": 4.}


def disk(rng, radius):
    angle = rng.uniform(-np.pi, np.pi)
    return radius * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])


def spawn_order(seed):
    """Assign each color to each left/center/right anchor once per three layouts."""
    group, index = divmod(seed, 6)
    rng = np.random.default_rng([241130, group])
    order = list(rng.permutation(COLORS))
    if index >= 3:
        order.reverse()
    shifts = rng.permutation(3)
    shift = int(shifts[index % 3])
    return order[shift:] + order[:shift]


def layout(seed, task="slot", placement_scale=1., *, shuffle_spawn=True):
    rng = np.random.default_rng(seed)
    cfg = load_config()
    cfg.update(name="panda_three_block_fixed_board", spawn_mode="anchored", order=list(COLORS),
               target_center=[-.10, 0.], target_inner_size=[CELL, 3*CELL],
               slot_offsets=[[0., -CELL], [0., 0.], [0., CELL]], slot_size=[CELL-LINE]*2,
               target_border_width=LINE, show_slot_markers=False, show_stack_marker=False,
               prompts=PROMPTS.copy())
    # The original pilot used the center, left, right anchors in color order.
    if shuffle_spawn:
        slots = zip(spawn_order(seed), sorted(ANCHORS, key=lambda xy: xy[1]), strict=True)
    else:
        slots = zip(COLORS, ANCHORS, strict=True)
    cfg["spawn_poses"] = {
        c: dict(xy=(np.array(anchor) + disk(rng, .008)).tolist(), yaw=float(np.deg2rad(rng.uniform(-1.5, 1.5))))
        for c, anchor in slots
    }
    # Use the same tiny displacement / yaw draws in both tasks for each color.
    radius_m = PLACEMENT_RADIUS_MM[task] * placement_scale / 1000
    targets = {c: (disk(rng, radius_m), float(rng.uniform(-2., 2.))) for c in COLORS}
    return cfg, targets


def view(env):
    return [env.sim.render(width=IMAGE_SIZE, height=IMAGE_SIZE, camera_name=c)[::-1].copy() for c in CAMERAS]


def demo(env, color, target, yaw, home, rotation):
    body = env.body_ids[color]
    robot = env.robots[0]
    pos = lambda: env.sim.data.body_xpos[body].copy()
    z = env.cfg["table_z"]
    def follow(phase, a, b, steps, grip, rot=rotation):
        for point in segment(a, b, steps):
            yield phase, control(env, point, rot, grip)
    source = pos()
    above = source + [0., 0., .080]
    grasp = source + [0., 0., .005]
    yield from follow("approach", robot.controller.ee_pos.copy(), above, 34, -1.)
    yield from follow("descend_grasp", above, grasp, 27, -1.)
    for _ in range(16):
        yield "close", control(env, grasp, rotation, 1.)
        if env._check_grasp(robot.gripper, env.blocks[color]):
            break
    else:
        raise RuntimeError(f"{color} failed first grasp")
    offset = robot.controller.ee_pos.copy() - pos()
    lift = pos() + [0., 0., .045]
    hover = np.r_[env.center, z+.12]
    yield from follow("lift", robot.controller.ee_pos.copy(), lift+offset, 20, 1.)
    yield from follow("transport", lift+offset, hover+[0,0,.035]+offset, 92, 1.)
    yield from follow("transport", hover+[0,0,.035]+offset, hover+offset, 30, 1.)
    mat = env.sim.data.body_xmat[body].reshape(3,3)
    delta = np.deg2rad(yaw) - np.arctan2(mat[1,0], mat[0,0])
    cs, sn = np.cos(delta), np.sin(delta)
    turn = np.array([[cs,-sn,0.],[sn,cs,0.],[0.,0.,1.]])
    end_rotation = turn @ rotation
    end = target + turn @ offset
    yield from follow("place", hover+offset, end, 48, 1., end_rotation)
    for _ in range(8):
        # Correct the remaining block tracking error before opening the fingers.
        yield "settle", control(env, robot.controller.ee_pos + target - pos(), end_rotation, 1.)
    above_target = end + [0., 0., .085]
    yield from follow("release_rise", end, above_target, 32, -1., end_rotation)
    yield from follow("return", above_target, home, 78, -1.)


def episode(seed, task, dataset=None, previews=None, placement_scale=1.):
    radius = PLACEMENT_RADIUS_MM[task]
    cfg, targets = layout(seed, task, placement_scale)
    render = dataset is not None or previews is not None
    env = make_env(task, seed, IMAGE_SIZE, render, cfg, cameras=CAMERAS)
    try:
        obs = env.reset()
        if render:
            for c in CAMERAS:
                env._observables[c+'_image'].set_enabled(False)
        for _ in range(15):
            obs, *_ = env.step([0.,0.,0.,0.,0.,0.,-1.])
        robot = env.robots[0]
        home = obs["robot0_eef_pos"].copy()
        rotation = robot.controller.ee_ori_mat.copy()
        grasps, placements = [], []
        frame = 0
        if previews is not None:
            import imageio.v2 as imageio
            imageio.imwrite(previews / f"{task}_start.png", view(env)[0])
        for i,color in enumerate(COLORS):
            jitter, yaw = targets[color]
            if task=="slot":
                xy = env.slot_by_color[color]
            else:
                xy = env.center if i==0 else env.sim.data.body_xpos[env.body_ids[COLORS[i-1]]][:2].copy()
            z = cfg["table_z"] + env.half[2] + .0006
            if task=="stack" and i:
                z = env.sim.data.body_xpos[env.body_ids[COLORS[i-1]]][2] + 2*env.half[2]+.0006
            target = np.r_[xy+jitter, z]
            lifted = False
            phases = {}
            for phase, action in demo(env,color,target,yaw,home,rotation):
                phases.setdefault(phase, frame)
                if dataset is not None:
                    cams = view(env)
                    dataset.add_frame({"observation.state":state_vector(obs).astype(np.float32),
                                       "action":action.astype(np.float32),"task":cfg["prompts"][task],
                                       **{f"observation.images.camera{j}":im for j,im in enumerate(cams,1)}})
                obs,*_ = env.step(action)
                if phase in ("lift","transport") and not lifted:
                    lifted = (env.sim.data.body_xpos[env.body_ids[color]][2]>cfg["table_z"]+env.half[2]+.02
                              and env._check_grasp(robot.gripper,env.blocks[color]))
                if phase == "return" and frame-phases["return"] >= 68:
                    if not all(env.geometry()[task+"_each"][:i+1]):
                        raise RuntimeError(f"{seed}/{task}/{color} unstable at frame {frame}")
                frame+=1
            if not lifted:
                raise RuntimeError(f"{seed}/{task}/{color} was not physically lifted")
            grasps.append(color)
            mat = env.sim.data.body_xmat[env.body_ids[color]].reshape(3,3)
            placements.append(dict(color=color, commanded_xyz=target.tolist(), commanded_yaw_deg=yaw,
                                   actual_xyz=env.geometry()["positions"][color],
                                   actual_yaw_deg=float(np.rad2deg(np.arctan2(mat[1,0], mat[0,0]))), phases=phases))
        if not env.geometry()[task] or np.linalg.norm(obs['robot0_eef_pos']-home)>.015:
            raise RuntimeError(f"{seed}/{task} failed final geometry or return")
        final = env.geometry()
        xyz = np.array([final["positions"][c] for c in COLORS])
        rotations = np.array([env.sim.data.body_xmat[env.body_ids[c]].reshape(3, 3) for c in COLORS])
        nominal = env.slots if task == "slot" else np.vstack([env.center, xyz[:-1, :2]])
        xy_error = 1000 * (xyz[:, :2] - nominal)
        if np.linalg.norm(xy_error, axis=1).max() > radius:
            raise RuntimeError(f"{seed}/{task} final placement outside {radius} mm")
        landing = dict(xyz_m=xyz.tolist(), xy_errors_mm=xy_error.tolist(),
                       yaw_degrees=np.rad2deg(np.arctan2(rotations[:,1,0], rotations[:,0,0])).tolist())
        if task == "slot":
            half_y = (np.abs(rotations) @ env.half)[:, 1]
            gaps = 1000 * (np.diff(xyz[:, 1]) - half_y[:-1] - half_y[1:])
            if min(gaps) <= 0:
                raise RuntimeError(f"{seed}/slot overlapping final footprints")
            landing["adjacent_y_clearance_mm"] = gaps.tolist()
        else:
            landing["layer_contacts"] = [bool(env.check_contact(env.blocks[a], env.blocks[b]))
                                         for a, b in zip(COLORS[:-1], COLORS[1:])]
            assert all(landing["layer_contacts"])
        if previews is not None:
            imageio.imwrite(previews / f"{task}_final.png", view(env)[0])
        if dataset is not None:
            dataset.save_episode()
        return dict(seed=seed,task=task,prompt=cfg["prompts"][task],spawn=cfg["spawn_poses"],
                    grasps=grasps,placements=placements,frames=frame,success=True,
                    placement_radius_mm=radius,placement_scale=placement_scale,landing=landing)
    finally:
        env.close()


def qualify(seed, task):
    """Preserve the initial layout and pull in the aim point if settling overshoots."""
    for scale in (1., .875, .75, .625, .5):
        try:
            return episode(seed, task, placement_scale=scale)
        except RuntimeError as exc:
            if not any(k in str(exc) for k in ("final placement outside", "unstable at frame")):
                raise
            print("Adjusting placement offset", seed, task, scale, str(exc), flush=True)
    raise RuntimeError(f"No stable placement for seed {seed} and task {task}")


def record(root, seeds, previews):
    from lerobot.configs import VideoEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    features = {
        "action":dict(dtype="float32",shape=(7,),names=["dx","dy","dz","drx","dry","drz","grip"]),
        "observation.state":dict(dtype="float32",shape=(8,),names=["x","y","z","rx","ry","rz","jaw1","jaw2"]),
        **{f"observation.images.camera{i}":dict(dtype="video",shape=(IMAGE_SIZE,IMAGE_SIZE,3),
           names=["height","width","channels"]) for i in (1,2)}}
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)/"dataset"
        ds=LeRobotDataset.create(repo_id="local/panda_rgb_slot_stack",root=stage,robot_type="panda",
                                 features=features,fps=HZ,streaming_encoding=True,encoder_threads=2,
                                 camera_encoder=VideoEncoderConfig(vcodec="h264",pix_fmt="yuv444p",
                                                                  g=24,crf=20,preset="fast"))
        rows=[]
        for seed in seeds:
            for task in TASKS:
                scale = qualify(seed, task)["placement_scale"]
                row=episode(seed,task,ds,previews if seed==seeds[0] else None,scale)
                rows.append(row)
                print(seed,task,row["frames"],flush=True)
        ds.finalize()
        (stage/"meta/scenarios.json").write_text(json.dumps(rows,indent=2))
        stage.rename(root)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--count",type=int,default=1)
    cli.add_argument("--first-seed",type=int,default=0)
    cli.add_argument("--record",action="store_true")
    args=cli.parse_args()
    if args.count<1:
        cli.error("--count must be positive")
    args.output.mkdir(parents=True,exist_ok=True)
    seeds=range(args.first_seed,args.first_seed+args.count)
    if args.record:
        record(args.output/"lerobot",seeds,args.output)
    else:
        for seed in seeds:
            rows=[qualify(seed,task) for task in TASKS]
            (args.output/f"layout_{seed:04}.json").write_text(json.dumps(rows,indent=2))
            print(seed,[(r["task"],r["frames"]) for r in rows],flush=True)


if __name__=="__main__":
    main()
