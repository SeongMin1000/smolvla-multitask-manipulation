"""Build a separate, relocatable SO-101 scene from CAD assets and explicit calibration."""

from __future__ import annotations

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.calibration import COLORS, JOINTS


def numbers(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else lerobot_root() / path


def import_cad(source: Path, destination: Path):
    """Copy licensed mesh/CAD only; never modify the original experiment disk."""
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source / "assets", destination / "meshes")
    shutil.copy2(source.parents[1] / "LICENSE", destination / "LICENSE")
    xml = ET.parse(source / "so101_new_calib.xml")
    node = xml.getroot()
    node.find("compiler").set("meshdir", "meshes")
    for parent in node.iter():
        for child in list(parent):
            if child.tag == "camera":
                parent.remove(child)
    for geom in node.iter("geom"):
        mesh = geom.get("mesh", "")
        if mesh.startswith("sts"):
            geom.set("rgba", "0.09 0.09 0.09 1")
        else:
            geom.set("rgba", "0.29 0.09 0.55 1")
        geom.attrib.pop("material", None)
    # Explicit controller prior; not identified physical STS3215 parameters.
    for position in node.iter("position"):
        position.set("kp", "80")
        position.set("kv", "4")
    match_urdf_frames(node, source / "so101_new_calib.urdf")
    xml.write(destination / "cad.xml", encoding="unicode")
    (destination / "PROVENANCE.json").write_text(
        json.dumps(
            {
                "source": str(source),
                "license": "Apache-2.0; copied LICENSE retained",
                "reuse": "CAD meshes, inertias and joint transforms only; new scene/cameras/control/jaw mapping",
            },
            indent=2,
        )
        + "\n"
    )


def match_urdf_frames(cad, urdf_path):
    """Remove historical MJCF edits: use the exact URDF frames audited by offline FK."""
    from scipy.spatial.transform import Rotation

    joints = {j.get("name"): j for j in ET.parse(urdf_path).getroot().findall("joint")}
    for body in cad.iter("body"):
        joint = body.find("joint")
        if joint is None or joint.get("name") not in joints:
            continue
        origin = joints[joint.get("name")].find("origin")
        body.set("pos", origin.get("xyz"))
        angles = [float(v) for v in origin.get("rpy", "0 0 0").split()]
        quat = Rotation.from_euler("xyz", angles).as_quat()
        body.set("quat", numbers(np.r_[quat[3], quat[:3]]))
    origin = joints["gripper_frame_joint"].find("origin")
    for site in cad.iter("site"):
        if site.get("name") == "gripperframe":
            site.set("pos", origin.get("xyz"))
            angles = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            quat = Rotation.from_euler("xyz", angles).as_quat()
            site.set("quat", numbers(np.r_[quat[3], quat[:3]]))


def build(config, output: Path):
    """Construct a complete MJCF into a fresh generated directory."""
    output.mkdir(parents=True, exist_ok=False)
    cad = ET.parse(resolve(config["cad"]) / "cad.xml").getroot()
    cad.find("compiler").set("meshdir", str((resolve(config["cad"]) / "meshes").resolve()))
    root = ET.Element("mujoco", model="so101_dataset_reconstruction_v1")
    for node in list(cad):
        root.append(node)
    ET.SubElement(
        root,
        "option",
        timestep=str(1 / 600),
        integrator="implicitfast",
        cone="elliptic",
        solver="Newton",
        tolerance="1e-10",
        impratio=str(config.get("impratio", 10)),
        noslip_iterations=str(config.get("noslip_iterations", 3)),
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    lighting = config.get("lighting", {})
    ET.SubElement(
        visual,
        "headlight",
        ambient=numbers(lighting.get("ambient", [0.5] * 3)),
        diffuse=numbers(lighting.get("headlight_diffuse", [0.5] * 3)),
        specular="0 0 0",
    )
    world = root.find("worldbody")
    if "robot_base_position_m" in config:
        base_position = np.asarray(config["robot_base_position_m"], dtype=float)
        if base_position.shape != (3,) or not np.isfinite(base_position).all():
            raise ValueError("robot_base_position_m must contain three finite coordinates")
        world.find("body[@name='base']").set("pos", numbers(base_position))
    asset = root.find("asset")
    for position in root.find("actuator"):
        position.set("kp", str(config["motor_kp"]))
        position.set("kv", str(config["motor_kv"]))
    offsets = config.get("joint_offsets_deg", [0] * 5)
    limits = config.get("joint_limits_deg", {})
    # A CAD zero offset changes qpos coordinates, including their limits. It must
    # not silently clamp a valid motor command at a different logical angle.
    for index, name in enumerate(JOINTS[:5]):
        joint = next(j for j in world.iter("joint") if j.get("name") == name)
        actuator = next(a for a in root.find("actuator") if a.get("joint") == name)
        if name in limits:
            bounds = np.deg2rad(limits[name])
            if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
                raise ValueError(f"Invalid logical motor limits for {name}")
            joint.set("range", numbers(bounds + np.deg2rad(offsets[index])))
            actuator.set("ctrlrange", numbers(bounds + np.deg2rad(offsets[index])))
        elif offsets[index]:
            for node, key in ((joint, "range"), (actuator, "ctrlrange")):
                bounds = np.array([float(v) for v in node.get(key).split()])
                node.set(key, numbers(bounds + np.deg2rad(offsets[index])))
    for geom in world.iter("geom"):
        mesh = geom.get("mesh", "")
        material = "motor" if mesh.startswith("sts") else "robot"
        if mesh and material in config["materials"]:
            geom.set("rgba", numbers(config["materials"][material]))
            geom.attrib.pop("material", None)
    for joint in world.iter("joint"):
        if joint.get("name") == "gripper":
            joint.set("range", numbers(config["jaw_range_rad"]))
    for actuator in root.find("actuator"):
        if actuator.get("joint") == "gripper":
            actuator.set("ctrlrange", numbers(config["jaw_range_rad"]))
    if config.get("finger_collision") in ("cad_pad_boxes", "cad_segmented_meshes"):
        # A single convex hull of the L-shaped CAD finger fills part of the jaw gap.
        # Keep visual CAD intact and use explicit pad/palm boxes for contact.
        for body in world.iter("body"):
            name = body.get("name")
            for geom in list(body.findall("geom")):
                if geom.get("class") != "collision":
                    continue
                if (
                    name == "gripper" and geom.get("mesh") == "wrist_roll_follower_so101_v1"
                ) or name == "moving_jaw_so101_v1":
                    body.remove(geom)
            if name == "gripper":
                parts = [
                    ("fixed_pad", [-0.0185, 0, -0.083], [0.0106, 0.0085, 0.0214]),
                    ("palm", [-0.0025, 0, -0.025], [0.0325, 0.024, 0.025]),
                ]
            elif name == "moving_jaw_so101_v1":
                parts = [("moving_pad", [-0.00115, -0.0645, 0.0189], [0.01115, 0.0175, 0.0085])]
            else:
                parts = []
            if config["finger_collision"] == "cad_segmented_meshes":
                # Retain the palm; replace the two finger boxes with CAD segments below.
                parts = [part for part in parts if part[0] == "palm"]
            for part, pos, size in parts:
                ET.SubElement(
                    body,
                    "geom",
                    name=part,
                    type="box",
                    pos=numbers(pos),
                    size=numbers(size),
                    group="3",
                    contype="1",
                    conaffinity="1",
                    friction="2 .005 .0001",
                    condim="4",
                    solref=".005 1",
                    rgba=".3 .3 .3 .3",
                )
    for material in config["materials"]:
        ET.SubElement(
            asset,
            "material",
            name=material,
            rgba=numbers(config["materials"][material]),
            specular="0.02",
            shininess="0.05",
        )
    table = config["table"]
    center = np.array(table["target_center_m"])
    ET.SubElement(
        world,
        "light",
        pos="0.2 -0.2 1.4",
        dir="0 0 -1",
        directional="true",
        diffuse=numbers(lighting.get("overhead_diffuse", [0.25] * 3)),
        castshadow=str(bool(lighting.get("cast_shadows", True))).lower(),
    )
    ET.SubElement(
        world, "geom", name="lab_floor", type="plane", pos="0 0 -0.025", size="2 2 .01", rgba=".2 .19 .2 1"
    )
    if table.get("layout") == "checker_under_paper":
        from lerobot.grad_project.simulation.workspace import add_workspace

        add_workspace(world, table, config["materials"])
    else:
        add_legacy_table(world, table)
    # Thin painted target lines have no collision and do not introduce a fictitious lip.
    length, width, thick = table["target_length_m"], table["target_width_m"], table["border_m"]
    for suffix, delta, size in (
        ("back", [-width / 2 - thick / 2, 0, 0], [thick / 2, length / 2 + thick, 0.0001]),
        ("front", [width / 2 + thick / 2, 0, 0], [thick / 2, length / 2 + thick, 0.0001]),
        ("left", [0, -length / 2 - thick / 2, 0], [width / 2, thick / 2, 0.0001]),
        ("right", [0, length / 2 + thick / 2, 0], [width / 2, thick / 2, 0.0001]),
    ):
        ET.SubElement(
            world,
            "geom",
            name="target_" + suffix,
            type="box",
            pos=numbers(center + delta),
            size=numbers(size),
            material="border",
            contype="0",
            conaffinity="0",
        )
    for color in COLORS:
        body = ET.SubElement(
            world, "body", name="block_" + color, pos=numbers(config["initial_blocks"][color]["position"])
        )
        ET.SubElement(body, "freejoint", name="free_" + color)
        ET.SubElement(
            body,
            "geom",
            name="block_" + color + "_geom",
            type="box",
            size=".02 .02 .01",
            mass=str(config["block_mass_kg"]),
            material=color,
            friction=numbers(config["block_friction"]),
            condim="4",
            solref=".01 1",
        )
    if config.get("finger_collision") == "cad_segmented_meshes":
        add_segmented_finger_contacts(root, config)
    for name, parent in (
        ("top", world),
        ("wrist", next(b for b in world.iter("body") if b.get("name") == "gripper")),
    ):
        camera = config["cameras"][name]
        ET.SubElement(
            parent,
            "camera",
            name=name,
            pos=numbers(camera["position"]),
            xyaxes=numbers(camera["xyaxes"]),
            fovy=str(camera["fovy"]),
        )
    path = output / "scene.xml"
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="unicode")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return path


def add_segmented_finger_contacts(root, config):
    """Use separately convex CAD pieces without filling the stepped jaw opening.

    Contact compliance is a numerical prior, not measured filament deformation.
    Existing robot inertias and visual meshes are retained; blocks remain free.
    """
    world, asset = root.find("worldbody"), root.find("asset")
    parts = config["finger_contact_parts"]
    contact = ET.SubElement(root, "contact")
    parameters = config["finger_block_contact"]
    for part in parts:
        if part["body"] not in ("gripper", "moving_jaw_so101_v1"):
            raise ValueError(f"Unexpected finger contact body: {part['body']}")
        mesh = "contact_" + part["name"]
        ET.SubElement(asset, "mesh", name=mesh, file=str(resolve(part["file"])))
        body = next(b for b in world.iter("body") if b.get("name") == part["body"])
        ET.SubElement(
            body,
            "geom",
            name=part["name"],
            type="mesh",
            mesh=mesh,
            group="3",
            contype="1",
            conaffinity="1",
            friction="2 .005 .0001",
            condim="4",
            solref=".005 1",
            rgba=".3 .3 .3 .3",
        )
        for color in COLORS:
            ET.SubElement(
                contact,
                "pair",
                geom1=part["name"],
                geom2="block_" + color + "_geom",
                condim="4",
                friction=numbers(parameters["friction"]),
                solref=numbers(parameters["solref"]),
                solimp=numbers(parameters["solimp"]),
            )


def add_legacy_table(world, table):
    """Retain the old geometry when opening historical frozen scene recipes."""
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=numbers(
            [table.get("board_center_x_m", 0.25), table.get("board_center_y_m", 0), table["height_m"] - 0.006]
        ),
        size=numbers([table.get("board_half_x_m", 0.35), table.get("board_half_y_m", 0.39), 0.006]),
        material="board",
        contype="0",
        conaffinity="0",
        friction="1 .01 .001",
    )
    back, front = (
        table.get("collision_back_x_m", 0.10),
        table.get("board_center_x_m", 0.25) + table.get("board_half_x_m", 0.35),
    )
    ET.SubElement(
        world,
        "geom",
        name="table_collision",
        type="box",
        pos=numbers([(back + front) / 2, table.get("board_center_y_m", 0), table["height_m"] - 0.006]),
        size=numbers([(front - back) / 2, table.get("board_half_y_m", 0.39), 0.006]),
        group="3",
        contype="1",
        conaffinity="1",
        friction="1 .01 .001",
    )
    checker = table["checker"]
    for i in range(checker["rows"]):
        for j in range(checker["columns"]):
            square = checker["square_m"]
            ET.SubElement(
                world,
                "geom",
                type="box",
                pos=numbers(
                    [
                        checker["back_x_m"] + (i + 0.5) * square,
                        checker["left_y_m"] + (j + 0.5) * square,
                        table["height_m"] + 0.0002,
                    ]
                ),
                size=numbers([square / 2, square / 2, 0.0001]),
                material="border" if (i + j) % 2 == 0 else "board",
                contype="0",
                conaffinity="0",
            )
