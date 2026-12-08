"""Retarget a local GVHMR prediction to the official Booster T2 model."""

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from booster_assets import BOOSTER_ASSETS_DIR
from booster_assets.motions import T2_JOINT_NAMES
from general_motion_retargeting import (
    GeneralMotionRetargeting,
    IK_CONFIG_DICT,
    ROBOT_XML_DICT,
)
from general_motion_retargeting.utils.smpl import (
    get_gvhmr_data_offline_fast,
    load_gvhmr_pred_file,
)


ROBOT_XML = Path(BOOSTER_ASSETS_DIR) / "robots/T2/T2_31dof/T2_31dof.xml"
SUPPORTED_BODIES = {
    # T2 link: (SMPL-X joint, position cost, orientation cost)
    "waist_yaw_link": ("pelvis", 80, 12),
    "trunk": ("spine3", 70, 20),
    "head_pitch_link": ("head", 0, 2),
    "left_hip_yaw_link": ("left_hip", 12, 3),
    "right_hip_yaw_link": ("right_hip", 12, 3),
    "left_knee_pitch_link": ("left_knee", 40, 0),
    "right_knee_pitch_link": ("right_knee", 40, 0),
    "left_ankle_roll_link": ("left_foot", 120, 15),
    "right_ankle_roll_link": ("right_foot", 120, 15),
    "left_elbow_pitch_link": ("left_elbow", 12, 0),
    "right_elbow_pitch_link": ("right_elbow", 12, 0),
    "left_wrist_pitch_link": ("left_wrist", 12, 1),
    "right_wrist_pitch_link": ("right_wrist", 12, 1),
}
STANDING_JOINTS = {
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": -1.3,
    "right_shoulder_roll_joint": 1.3,
    "left_elbow_yaw_joint": -0.5,
    "right_elbow_yaw_joint": 0.5,
}


def align_frames(frames, calibration_frame):
    """Start with the chosen standing pelvis at the origin, facing T2's +X."""
    pelvis, quaternion = frames[calibration_frame]["pelvis"]
    forward = Rotation.from_quat(quaternion, scalar_first=True).apply([0, 0, 1])
    if np.linalg.norm(forward[:2]) < 0.1:
        raise ValueError("Pelvis heading is ambiguous. Choose an upright calibration frame.")
    yaw = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
    return [
        {
            name: (
                yaw.apply(position - pelvis),
                (yaw * Rotation.from_quat(rotation, scalar_first=True)).as_quat(
                    scalar_first=True
                ),
            )
            for name, (position, rotation) in frame.items()
        }
        for frame in frames
    ]


def calibrate(model, standing_human):
    """Use the training stance and the standing human frame to set IK offsets."""
    standing = mujoco.MjData(model)
    for joint_name, angle in STANDING_JOINTS.items():
        standing.qpos[model.joint(joint_name).qposadr[0]] = angle
    mujoco.mj_forward(model, standing)

    robot_pelvis = standing.body("waist_yaw_link").xpos
    human_pelvis = standing_human["pelvis"][0]
    robot_leg_length = np.mean([
        np.linalg.norm(standing.body(f"{side}_ankle_roll_link").xpos - robot_pelvis)
        for side in ("left", "right")
    ])
    human_leg_length = np.mean([
        np.linalg.norm(standing_human[f"{side}_ankle"][0] - human_pelvis)
        for side in ("left", "right")
    ])
    if not np.isfinite(human_leg_length) or human_leg_length < 0.15:
        raise ValueError("The calibration frame has invalid pelvis-to-ankle positions.")
    scale = float(robot_leg_length / human_leg_length)
    standing_height_offset = float(robot_pelvis[2] - scale * human_pelvis[2])
    world_height_offset = np.array([0.0, 0.0, standing_height_offset])

    orientation_table = {}
    position_table = {}
    for robot_name, (human_name, position_cost, rotation_cost) in SUPPORTED_BODIES.items():
        robot_body = standing.body(robot_name)
        human_position, human_quaternion = standing_human[human_name]
        human_rotation = Rotation.from_quat(human_quaternion, scalar_first=True)
        robot_rotation = Rotation.from_quat(robot_body.xquat, scalar_first=True)

        # Restore standing height in world Z. Only the residual rotates with each body.
        scaled_position = scale * human_position + world_height_offset
        translation_offset = robot_rotation.inv().apply(robot_body.xpos - scaled_position)
        rotation_offset = (human_rotation.inv() * robot_rotation).as_quat(scalar_first=True)
        offsets = [translation_offset.tolist(), rotation_offset.tolist()]
        orientation_table[robot_name] = [human_name, position_cost * 0.2, rotation_cost, *offsets]
        position_table[robot_name] = [human_name, position_cost, rotation_cost, *offsets]

    config = {
        "robot_root_name": "trunk",
        "human_root_name": "pelvis",
        "ground_height": 0.0,
        "standing_height_offset": standing_height_offset,
        "human_height_assumption": 1.66,
        "human_scale_table": {entry[0]: scale for entry in SUPPORTED_BODIES.values()},
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        "ik_match_table1": orientation_table,
        "ik_match_table2": position_table,
    }
    return config, standing.qpos.copy()


def stabilize_contact(model, qpos):
    """Smooth visual reconstruction jitter and align the lower sole to level ground."""
    rotations = qpos[:, 3:7]
    signs = np.where((rotations[1:] * rotations[:-1]).sum(axis=1) < 0, -1, 1)
    rotations *= np.r_[1, np.cumprod(signs)][:, None]
    qpos = gaussian_filter1d(qpos, sigma=1.0, axis=0, mode="nearest")
    rotations = qpos[:, 3:7]
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)

    data = mujoco.MjData(model)
    feet = [model.geom(f"{side}_ankle_collision").id for side in ("left", "right")]
    for pose in qpos:
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        half_heights = np.sum(np.abs(data.geom_xmat[feet, 6:9]) * model.geom_size[feet], axis=1)
        lowest_sole = np.min(data.geom_xpos[feet, 2] - half_heights)
        pose[2] += 0.003 - lowest_sole
    return qpos


def retarget_frames(frames, calibration_frame, config_path):
    """Return CSV columns and the calibrated GMR trajectory."""
    frames = align_frames(frames, calibration_frame)
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    ik_config, initial_qpos = calibrate(model, frames[calibration_frame])
    config_path.write_text(json.dumps(ik_config, indent=2) + "\n")
    ROBOT_XML_DICT["booster_t2"] = ROBOT_XML
    IK_CONFIG_DICT["smplx"]["booster_t2"] = config_path
    retargeter = GeneralMotionRetargeting("smplx", "booster_t2", solver="daqp", verbose=False)
    # GMR subtracts its ground offset from the world-space targets.
    retargeter.set_ground_offset(-ik_config["standing_height_offset"])
    retargeter.configuration.update(initial_qpos)

    qpos = np.array([retargeter.retarget(frame) for frame in frames])
    if not np.isfinite(qpos).all():
        raise RuntimeError("GMR returned non-finite values")
    qpos = stabilize_contact(model, qpos)

    joint_ids = [model.joint(name).id for name in T2_JOINT_NAMES]
    joint_values = qpos[:, model.jnt_qposadr[joint_ids]]
    limits = model.jnt_range[joint_ids]
    limit_error = float(np.maximum(limits[:, 0] - joint_values, joint_values - limits[:, 1]).max())
    if limit_error > 0.002:
        raise RuntimeError(f"GMR exceeded a T2 joint limit by {limit_error:.4f} rad")
    # MuJoCo uses wxyz; Booster's CSV reader expects xyzw.
    root_quaternion = qpos[:, [4, 5, 6, 3]]
    return np.column_stack((qpos[:, :3], root_quaternion, joint_values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gvhmr-results", type=Path, required=True)
    parser.add_argument("--body-models", type=Path, required=True, help="Directory containing smplx/SMPLX_NEUTRAL.npz")
    parser.add_argument("--calibration-frame", type=int, default=70, help="Zero-based standing frame")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    neutral = args.body_models / "smplx/SMPLX_NEUTRAL.npz"
    if not neutral.is_file():
        parser.error(f"SMPL-X neutral model is missing: {neutral}")
    if not args.gvhmr_results.is_file():
        parser.error(f"GVHMR prediction is missing: {args.gvhmr_results}")

    motion, model, body_output, _ = load_gvhmr_pred_file(args.gvhmr_results, args.body_models)
    if motion["pose_body"].shape[0] < 2:
        parser.error("GMR needs at least two motion frames")
    frames, fps = get_gvhmr_data_offline_fast(motion, model, body_output, tgt_fps=30)
    if not 0 <= args.calibration_frame < len(frames):
        parser.error("Calibration frame is outside the GVHMR trajectory")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    trajectory = retarget_frames(frames, args.calibration_frame, args.output.with_suffix(".ik.json"))
    header = ["root_pos_x", "root_pos_y", "root_pos_z", "root_quat_x", "root_quat_y", "root_quat_z", "root_quat_w"]
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*header, *T2_JOINT_NAMES])
        writer.writerows(trajectory)
    print(f"Saved {len(trajectory)} frames at {fps:g} FPS with {len(T2_JOINT_NAMES)} joints to {args.output}")


if __name__ == "__main__":
    main()
