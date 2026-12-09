"""Arm specifications and the shared office scene."""
import mujoco
import numpy as np
import pytest

from paper_throw.arms import get_arm
from paper_throw.env import EnvConfig, PaperThrowEnv

VISUAL_GROUP = 2


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="planar3"):
        get_arm("octopus")


def test_planar_spec_matches_v2_values():
    spec = get_arm("planar3")
    assert spec.joints == ("shoulder", "elbow", "wrist")
    assert spec.home_pose == (0.35, -1.6, 0.0)
    assert spec.max_torque == (30.0, 20.0, 6.0)
    assert spec.max_joint_speed == (20.0, 26.0, 32.0)
    assert spec.observation_size == 15


def visual_geoms_check(arm):
    model = PaperThrowEnv(EnvConfig(arm=arm)).model
    visual = model.geom_group == VISUAL_GROUP
    assert visual.any()
    assert np.all(model.geom_contype[visual] == 0)
    assert np.all(model.geom_conaffinity[visual] == 0)
    spec = mujoco.MjSpec.from_file(str(get_arm(arm).scene))
    for geom in [g for g in spec.geoms if g.group == VISUAL_GROUP]:
        spec.delete(geom)
    assert np.allclose(spec.compile().body_mass, model.body_mass)


def test_visual_geoms_add_no_mass_and_no_contacts():
    visual_geoms_check("planar3")


def test_office_scene_has_window_ac_desk_and_video_camera():
    model = PaperThrowEnv(EnvConfig(arm="planar3")).model
    for name in ("window", "ac_unit", "desk_top"):
        model.geom(name)  # raises KeyError if missing
    model.camera("video")


def test_action_space_follows_arm_joint_count():
    env = PaperThrowEnv(EnvConfig(arm="planar3"))
    assert env.action_space.shape == (len(get_arm("planar3").joints) + 1,)
