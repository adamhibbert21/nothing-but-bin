"""Arm specifications: everything in the environment that depends on which arm is simulated.

Sources for the human5 values (docs/2026-11-19-arm-parameter-references.md):
masses and lengths in arm_human5.xml follow de Leva (1996) for a 75 kg man;
torque limits are below the maximum isometric moments in Holzbaur et al. (2007);
joint speed limits and the swivel values are unsourced estimates (the agents reach
only 15-41% of the speed limits). Values are cited, not tuned: changing them would
invalidate every run since phase 1.
"""
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent


@dataclass(frozen=True)
class ArmSpec:
    name: str
    scene: Path  # top-level MJCF that composes office.xml, the arm and the paper
    joints: tuple  # actuated joint names, in action and observation order
    home_pose: tuple  # radians, one per joint
    max_torque: tuple  # N m, one per joint (estimates)
    max_joint_speed: tuple  # rad/s where Hill torque reaches zero (estimates)
    observation_size: int  # including the wind slot


ARMS = {
    "planar3": ArmSpec(
        name="planar3",
        scene=HERE / "scene_planar3.xml",
        joints=("shoulder", "elbow", "wrist"),
        home_pose=(0.35, -1.6, 0.0),  # arm cocked back, ready to throw
        max_torque=(30.0, 20.0, 6.0),
        max_joint_speed=(20.0, 26.0, 32.0),
        observation_size=15,
    ),
    "human5": ArmSpec(
        name="human5",
        scene=HERE / "scene_human5.xml",
        joints=("swivel", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow", "wrist"),
        # Neutral seated rest: chair straight, upper arm hanging close to the body, elbow bent
        # about 83 deg so the forearm is level and the hand rests over the lap (about 0.79 m up).
        # The earlier raised pose (0.0, 1.4, 0.5, -0.4, 1.8, 0.0) held the hand cocked by the
        # head, which gave the learned wrist flick a head start (runs/v3_raised_pose_300k/).
        home_pose=(0.0, 0.15, 0.2, 0.0, 1.45, 0.0),
        # Below measured strength (Holzbaur et al. 2007: shoulder adductors 67.9 +- 28.4 N m,
        # wrist extensors 10.2 +- 4.6 N m). Swivel: feet pushing on the floor (estimate).
        max_torque=(20.0, 30.0, 25.0, 15.0, 20.0, 6.0),
        max_joint_speed=(6.0, 20.0, 20.0, 25.0, 26.0, 32.0),  # unsourced; swivel kept slow (whole body)
        # angles 6 + speeds 6 + hand position 3 + hand velocity 3 + time 1 + activations 6 + wind 1
        observation_size=26,
    ),
}


def get_arm(name):
    """Returns the ArmSpec called `name`, or raises ValueError listing the valid names."""
    try:
        return ARMS[name]
    except KeyError:
        raise ValueError(f"unknown arm {name!r}; choose one of {sorted(ARMS)}") from None
