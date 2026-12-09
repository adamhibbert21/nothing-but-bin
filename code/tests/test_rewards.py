"""Properties any shaped reward must have, whatever its exact form."""
import numpy as np

from paper_throw.rewards import shaped_reward, sparse_reward

RADIUS = 0.095
GOAL = np.array([1.5, 0.0, 1.0])


def landed_at(x):
    return np.array([x, 0.0, 1.0])


def test_accepts_batches_for_her():
    achieved = np.array([landed_at(1.5), landed_at(2.5), [1.5, 0.0, 0.0]])
    desired = np.tile(GOAL, (3, 1))
    assert shaped_reward(achieved, desired, RADIUS).shape == (3,)


def test_accepts_a_single_goal():
    assert np.ndim(shaped_reward(landed_at(1.6), GOAL, RADIUS)) == 0


def test_closer_landings_earn_more():
    errors = [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]
    rewards = [float(shaped_reward(landed_at(1.5 + e), GOAL, RADIUS)) for e in errors]
    assert all(a >= b for a, b in zip(rewards, rewards[1:]))
    assert rewards[2] > rewards[-1]  # still a gradient from far away


def test_a_hit_earns_more_than_any_miss():
    hit = float(shaped_reward(landed_at(1.5 + 0.9 * RADIUS), GOAL, RADIUS))
    near_miss = float(shaped_reward(landed_at(1.5 + 1.1 * RADIUS), GOAL, RADIUS))
    assert hit > near_miss


def test_paper_in_hand_is_never_rewarded_above_a_landing():
    """Otherwise holding on would beat throwing, even a bad throw."""
    in_hand = float(shaped_reward(np.array([1.5, 0.0, 0.0]), GOAL, RADIUS))
    worst_landing = float(shaped_reward(landed_at(1.5 + 5.0), GOAL, RADIUS))
    assert in_hand <= worst_landing


def test_sparse_reward_still_defines_success():
    assert sparse_reward(landed_at(1.5), GOAL, RADIUS) == 1.0
