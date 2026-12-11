"""Unitree G1 YAHMP environment configurations."""

import math
from dataclasses import dataclass
from pathlib import Path

from mjlab.actuator import ActuatorCfg, DelayedActuatorCfg
from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
  FULL_COLLISION_WITHOUT_SELF,
)
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from yahmp import mdp
from yahmp.mdp import (
  FutureJointRefAnchorRpMotionCommandCfg,
  JointRefAnchorRpMotionCommandCfg,
  JointRefOnlyAnchorRpMotionCommandCfg,
  TeacherStudentJointRefAnchorRpMotionCommandCfg,
)
from yahmp.yahmp_env_cfg import make_env_cfg
from yahmp.yahmp_student_env_cfg import make_student_env_cfg
from yahmp.yahmp_teacher_env_cfg import make_teacher_env_cfg

DEFAULT_YAHMP_MOTION_SOURCE = str(
  Path(__file__).resolve().with_name("motion_data_cfg.yaml")
)
G1_PELVIS_MASS_KG = 3.813
G1_PELVIS_MASS_DELTA_KG = 3.0
G1_PELVIS_ALPHA_RANGE = (
  0.5 * math.log((G1_PELVIS_MASS_KG - G1_PELVIS_MASS_DELTA_KG) / G1_PELVIS_MASS_KG),
  0.5 * math.log((G1_PELVIS_MASS_KG + G1_PELVIS_MASS_DELTA_KG) / G1_PELVIS_MASS_KG),
)
G1_YAHMP_TRACKED_BODY_NAMES = (
  "left_hip_roll_link",
  "left_knee_link",
  "left_ankle_roll_link",
  "right_hip_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_shoulder_roll_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_shoulder_roll_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

G1_EVALUATION_KEY_BODY_NAMES = (
  "left_knee_link",
  "left_ankle_roll_link",
  "right_knee_link",
  "right_ankle_roll_link",
  "torso_link",
  "left_elbow_link",
  "left_wrist_yaw_link",
  "right_elbow_link",
  "right_wrist_yaw_link",
)

G1_FIXED_SCALE_JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)

STIFFER_FIXED_SCALE_STIFFNESS = (
  100.0,
  100.0,
  100.0,
  150.0,
  40.0,
  40.0,
  100.0,
  100.0,
  100.0,
  150.0,
  40.0,
  40.0,
  150.0,
  150.0,
  150.0,
  40.0,
  40.0,
  40.0,
  40.0,
  4.0,
  4.0,
  4.0,
  40.0,
  40.0,
  40.0,
  40.0,
  4.0,
  4.0,
  4.0,
)

STIFFER_FIXED_SCALE_DAMPING = (
  2.0,
  2.0,
  2.0,
  4.0,
  2.0,
  2.0,
  2.0,
  2.0,
  2.0,
  4.0,
  2.0,
  2.0,
  4.0,
  4.0,
  4.0,
  5.0,
  5.0,
  5.0,
  5.0,
  0.2,
  0.2,
  0.2,
  5.0,
  5.0,
  5.0,
  5.0,
  0.2,
  0.2,
  0.2,
)


def _make_g1_delayed_actuators(
  base_actuators: tuple[ActuatorCfg, ...],
) -> tuple[DelayedActuatorCfg, ...]:
  return tuple(
    DelayedActuatorCfg(
      base_cfg=actuator_cfg,
      delay_target="position",
      delay_min_lag=0,
      delay_max_lag=4,
      delay_hold_prob=1.0,
    )
    for actuator_cfg in base_actuators
  )


@dataclass(kw_only=True)
class _StifferFixedScaleG1Cfg(EntityCfg):
  joint_pd_gains: dict[str, tuple[float, float]]

  def build(self) -> Entity:
    robot = super().build()
    # Edit the position gains in place to preserve the G1 actuator order and
    # the delayed actuator groups, each of which owns a shared delay buffer.
    for joint_name, (stiffness, damping) in self.joint_pd_gains.items():
      actuator = robot.spec.actuator(joint_name)
      actuator.gainprm[0] = stiffness
      actuator.biasprm[1] = -stiffness
      actuator.biasprm[2] = -damping
    return robot


def _apply_unitree_g1_overrides(
  cfg: ManagerBasedRlEnvCfg,
  play: bool,
  control_profile: str = "yahmp",
) -> ManagerBasedRlEnvCfg:
  """Apply Unitree G1 robot/sensor/DR overrides to a YAHMP task template."""

  robot_cfg = get_g1_robot_cfg()
  if control_profile == "stiffer-fixed-scale":
    robot_cfg = _StifferFixedScaleG1Cfg(
      **vars(robot_cfg),
      joint_pd_gains={
        joint_name: (stiffness, damping)
        for joint_name, stiffness, damping in zip(
          G1_FIXED_SCALE_JOINT_NAMES,
          STIFFER_FIXED_SCALE_STIFFNESS,
          STIFFER_FIXED_SCALE_DAMPING,
          strict=True,
        )
      },
    )
  elif control_profile != "yahmp":
    raise ValueError(f"Unsupported Unitree G1 control profile: {control_profile}")
  robot_cfg.collisions = (FULL_COLLISION_WITHOUT_SELF,)
  assert robot_cfg.articulation is not None
  robot_cfg.articulation = EntityArticulationInfoCfg(
    actuators=_make_g1_delayed_actuators(robot_cfg.articulation.actuators),
    soft_joint_pos_limit_factor=robot_cfg.articulation.soft_joint_pos_limit_factor,
  )
  cfg.scene.entities = {"robot": robot_cfg}

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  cfg.scene.sensors = (feet_ground_cfg,)

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  if control_profile == "stiffer-fixed-scale":
    joint_pos_action.scale = 0.5
  else:
    joint_pos_action.scale = dict(G1_ACTION_SCALE)

  motion_cmd = cfg.commands["motion"]
  assert isinstance(
    motion_cmd,
    (
      FutureJointRefAnchorRpMotionCommandCfg,
      JointRefAnchorRpMotionCommandCfg,
      JointRefOnlyAnchorRpMotionCommandCfg,
      TeacherStudentJointRefAnchorRpMotionCommandCfg,
    ),
  )
  motion_cmd.motion_file = DEFAULT_YAHMP_MOTION_SOURCE
  motion_cmd.anchor_body_name = "pelvis"
  motion_cmd.root_body_name = "pelvis"
  motion_cmd.body_names = G1_YAHMP_TRACKED_BODY_NAMES
  motion_cmd.sampling_mode = "adaptive"

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot[1-7]_collision$"
  for observation_group in cfg.observations.values():
    if observation_group is None or "friction_coeff" not in observation_group.terms:
      continue
    observation_group.terms["friction_coeff"].params[
      "asset_cfg"
    ].geom_names = r"^(left|right)_foot[1-7]_collision$"
  if "base_mass" in cfg.events:
    cfg.events["base_mass"].params["asset_cfg"].body_names = ("pelvis",)
    cfg.events["base_mass"].params["alpha_range"] = G1_PELVIS_ALPHA_RANGE
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)
  if "push_end_effector" in cfg.events:
    cfg.events["push_end_effector"].params["asset_cfg"].body_names = (
      "left_wrist_yaw_link",
      "right_wrist_yaw_link",
    )
    # G1 palm sites are defined at +X = 0.08 in each wrist-yaw link frame.
    cfg.events["push_end_effector"].params["body_point_offset"] = (0.08, 0.0, 0.0)
    cfg.events["push_end_effector"].params["randomize_application_point"] = True
    cfg.events["push_end_effector"].params["application_point_delta_range"] = (
      (-0.04, 0.06),
      (-0.01, 0.01),
      (-0.03, 0.03),
    )

  if "foot_slip" in cfg.rewards:
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = (
      "left_foot",
      "right_foot",
    )

  if "ee_body_pos" in cfg.terminations:
    cfg.terminations["ee_body_pos"].params["body_names"] = (
      "left_ankle_roll_link",
      "right_ankle_roll_link",
      "left_wrist_yaw_link",
      "right_wrist_yaw_link",
    )

  cfg.viewer.body_name = "pelvis"

  # Apply play mode overrides.
  if play:
    cfg.episode_length_s = int(1e9)

    for observation_group in cfg.observations.values():
      if observation_group is not None:
        observation_group.enable_corruption = False
    motion_expiration_termination = cfg.terminations.get("motion_ref_expired")
    cfg.terminations.clear()
    if motion_expiration_termination is not None:
      cfg.terminations["motion_ref_expired"] = motion_expiration_termination
    cfg.events.pop("push_robot", None)
    cfg.events.pop("action_delay", None)
    cfg.events.pop("push_end_effector", None)

    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg


def _enable_hand_force_randomization(
  cfg: ManagerBasedRlEnvCfg,
) -> ManagerBasedRlEnvCfg:
  cfg.events["push_end_effector"] = EventTermCfg(
    func=mdp.apply_torque_limited_body_force,
    mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=()),
      "duration_s": (0.5, 2.0),
      "cooldown_s": (0.0, 0.5),
      "joint_names": (
        "waist_.*_joint",
        ".*_shoulder_.*_joint",
        ".*_elbow_joint",
        ".*_wrist_.*_joint",
      ),
      "feasible_force_fraction_range": (0.05, 0.25),
      "max_force_magnitude": 20.0,
      "force_ramp_time_fraction": 0.15,
      "dirichlet_alpha": 1.0,
      "subtract_commanded_torque_margin": True,
      "use_current_qvel_for_inverse_dynamics": True,
      "body_point_offset": None,
      "randomize_application_point": False,
      "application_point_delta_range": None,
      "randomize_body": True,
      "eps": 1.0e-6,
      "debug_force_vis_enabled": True,
      "debug_force_vis_scale": 0.015,
      "debug_force_vis_width": 0.01,
    },
  )
  return cfg


def unitree_g1_yahmp_teacher_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP teacher configuration."""
  return _apply_unitree_g1_overrides(make_teacher_env_cfg(), play=play)


def unitree_g1_yahmp_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP direct-training configuration."""
  return _apply_unitree_g1_overrides(make_env_cfg(), play=play)


def unitree_g1_yahmp_hand_force_rand_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration with randomized hand forces."""
  cfg = _enable_hand_force_randomization(make_env_cfg())
  return _apply_unitree_g1_overrides(cfg, play=play)


def unitree_g1_yahmp_history20_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration with 20 history steps."""
  return _apply_unitree_g1_overrides(make_env_cfg(history_length=20), play=play)


def unitree_g1_yahmp_no_history_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration without observation history."""
  return _apply_unitree_g1_overrides(make_env_cfg(include_history=False), play=play)


def unitree_g1_yahmp_no_residual_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration with direct joint-position actions."""
  return _apply_unitree_g1_overrides(make_env_cfg(action_type="direct"), play=play)


def unitree_g1_yahmp_stiff_pd_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration with stiff PD gains/action scales."""
  return _apply_unitree_g1_overrides(
    make_env_cfg(),
    play=play,
    control_profile="stiffer-fixed-scale",
  )


def unitree_g1_yahmp_q_only_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP configuration without joint-velocity commands."""
  return _apply_unitree_g1_overrides(make_env_cfg(command_type="q_only"), play=play)


def unitree_g1_yahmp_student_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the Unitree G1 YAHMP student-teacher configuration."""
  return _apply_unitree_g1_overrides(make_student_env_cfg(), play=play)
