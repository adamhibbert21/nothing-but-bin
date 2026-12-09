"""Reward functions over goals of the form (x, y, landed).

Inputs may be a single goal or a batch, because HER recomputes rewards for
whole batches of relabelled goals.
"""
import numpy as np


def landing_error(achieved_goal, desired_goal):
    """Horizontal distance in metres between the paper and the goal."""
    difference = np.asarray(achieved_goal)[..., :2] - np.asarray(desired_goal)[..., :2]
    return np.linalg.norm(difference, axis=-1)


def has_landed(achieved_goal):
    """True once the paper has been released and finished its flight."""
    return np.asarray(achieved_goal)[..., 2] > 0.5


def sparse_reward(achieved_goal, desired_goal, success_radius):
    """1 for a landing inside the bin, otherwise 0.

    There is deliberately no per-step penalty. With -1 per step, every seed in
    the first prototype run learned to drop the paper on step one, which ends
    the penalties soonest.
    """
    inside = landing_error(achieved_goal, desired_goal) <= success_radius
    return np.where(inside & has_landed(achieved_goal), 1.0, 0.0)


def shaped_reward(achieved_goal, desired_goal, success_radius, scale=0.3, weight=0.5):
    """The sparse reward plus a bonus for landing close to the bin.

    Closeness is 1 / (1 + error / scale): its slow decay still points the way
    after a miss of a metre or more, where exp(-error / scale) is nearly flat.
    Shaped minus sparse is exactly the closeness term, so comparing the two
    isolates the shaping. Every value is non-negative and a paper in the hand
    earns 0, so holding on to delay a landing never pays under discounting.
    With weight 0.5, a hit earns about 1.38 and the best near miss about 0.38.
    """
    error = landing_error(achieved_goal, desired_goal)
    closeness = 1.0 / (1.0 + error / scale)
    landed = has_landed(achieved_goal)
    return sparse_reward(achieved_goal, desired_goal, success_radius) + np.where(
        landed, weight * closeness, 0.0
    )


REWARD_FUNCTIONS = {"sparse": sparse_reward, "shaped": shaped_reward}
