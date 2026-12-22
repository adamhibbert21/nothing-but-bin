"""Gymnasium environment: a seated arm throws crumpled paper into a bin.

Each episode has two phases:

1. Control: at 50 Hz the agent sets three joint commands and chooses whether
   to let go. The paper moves rigidly with the hand and adds no load to the arm.
   Commands drive joint torque through two muscle-like effects, applied at every
   physics step (see `_apply_joint_torques`):
   - activation dynamics: torque follows the command with a first-order lag;
   - a torque-velocity curve: a joint produces less torque the faster it is
     already moving in the direction it is pushing (Hill's hyperbola).
   Without these, full torque was available instantly and at any speed, so the
   hand reached 7.7 m/s within 60 ms and policies released almost at once.
2. Flight: after release the agent has no control. The paper flies under
   gravity and quadratic drag until it descends through the height of the bin's
   rim, and that one step returns the result.

A release is forced at the time limit, so every episode ends with a landing.
HER relies on this to have a real landing point to relabel with.
"""
from dataclasses import dataclass

import gymnasium as gym
import mujoco
import numpy as np

from paper_throw.arms import get_arm
from paper_throw.rewards import REWARD_FUNCTIONS, sparse_reward



@dataclass
class EnvConfig:
    """Task parameters. Physical values are estimates until measured."""

    drag: bool = True
    air_density: float = 1.2  # kg/m^3
    drag_coefficient: float = 0.8  # estimate for a rough, crumpled sphere
    goal_range: tuple = (1.0, 2.5)  # bin distance from the shoulder, in metres
    bin_inner_radius: float = 0.13  # metres
    rim_height: float = 0.30  # metres
    reset_noise: float = 0.03  # radians, uniform on each joint
    max_steps: int = 75  # 1.5 s of control at 50 Hz
    frame_skip: int = 10  # physics steps per control step
    release_threshold: float = 0.9  # release when the action exceeds this
    max_flight_time: float = 3.0  # seconds
    reward: str = "sparse"  # a key of rewards.REWARD_FUNCTIONS
    arm: str = "human5"  # a key of arms.ARMS: "human5" (five joints) or "planar3" (three, planar)
    bin_angle_max: float = 45.0  # degrees either side of straight ahead; 0 puts every bin straight ahead
    # Air-conditioner crosswind: w_y ~ U[0, wind_max] per episode, blowing away from
    # the window only. It acts on the paper's flight, not on the held paper.
    wind_max: float = 0.0  # m/s
    observe_wind: bool = True  # if False the observation's wind slot reads 0
    # Actuation. Torques, speeds and the time constant are estimates to be checked
    # against the literature before they are reported.
    max_torque: tuple = None  # N m per joint; None uses the arm's values (arms.py)
    max_joint_speed: tuple = None  # rad/s where torque reaches zero; None uses the arm's
    hill_curvature: float = 0.25  # a/F0 in Hill (1938); fitted 0.07-0.93 across muscles (Baratta et al. 1995)
    activation_time_constant: float = 0.04  # s; the published deactivation value (Zajac 1989: 10 ms on, 40 ms off)


@dataclass
class FlightResult:
    """Outcome of one simulated flight."""

    landing: np.ndarray  # world position where the flight ended
    final_velocity: np.ndarray
    flight_time: float
    path: np.ndarray  # positions over time, shape (n, 3)


def drag_force(velocity, rho, cd, area, wind=np.zeros(3)):
    """Quadratic drag on the velocity relative to the air: F = -1/2 * rho * Cd * A * |u| * u, u = v - w."""
    relative = np.asarray(velocity) - np.asarray(wind)
    return -0.5 * rho * cd * area * np.linalg.norm(relative) * relative


def torque_velocity_scale(activation, joint_speed, max_speed, curvature):
    """Fraction of isometric torque a joint can produce at its current speed.

    When torque and motion point the same way (shortening, in muscle terms) the
    fraction follows Hill's hyperbola, (1 - v/v_max) / (1 + v / (k * v_max)),
    falling from 1 at rest to 0 at v_max. Torque that opposes the motion is not
    weakened. Real muscle gets somewhat stronger there; capping it at 1 is the
    conservative choice.
    """
    activation, joint_speed = np.asarray(activation), np.asarray(joint_speed)
    shortening = np.where(activation * joint_speed > 0, np.abs(joint_speed), 0.0)
    ratio = np.minimum(shortening / max_speed, 1.0)
    return (1.0 - ratio) / (1.0 + ratio / curvature)


def terminal_speed(mass, rho, cd, area, g=9.81):
    """Speed at which drag balances weight: sqrt(2mg / (rho * Cd * A))."""
    return np.sqrt(2.0 * mass * g / (rho * cd * area))


class PaperThrowEnv(gym.Env):
    """Goal-conditioned throwing task.

    Action: (shoulder, elbow, wrist, release), each in [-1, 1].
    Goals: (x, y, landed), where landed is 1 only after the flight has ended,
    so a paper still in the hand can never count as reaching a goal.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, config=None, render_mode=None):
        self.config = config or EnvConfig()
        self.render_mode = render_mode
        self.arm = get_arm(self.config.arm)
        self.model = mujoco.MjModel.from_xml_path(str(self.arm.scene))
        self.data = mujoco.MjData(self.model)
        self._renderer = None

        self._joint_qpos = [self.model.joint(name).qposadr[0] for name in self.arm.joints]
        self._joint_qvel = [self.model.joint(name).dofadr[0] for name in self.arm.joints]
        self._max_torque = np.array(self.config.max_torque or self.arm.max_torque)
        self._max_joint_speed = np.array(self.config.max_joint_speed or self.arm.max_joint_speed)
        timestep = self.model.opt.timestep
        self._activation_rate = 1.0 - np.exp(-timestep / self.config.activation_time_constant)
        self.activation = np.zeros(len(self.arm.joints))
        paper_joint = self.model.joint("paper")
        self._paper_qpos = paper_joint.qposadr[0]
        self._paper_qvel = paper_joint.dofadr[0]
        self._paper_body = self.model.body("paper").id
        self._hand_site = self.model.site("hand").id
        self._bin_mocap = self.model.body("bin").mocapid[0]

        self._paper_mass = self.model.body_mass[self._paper_body]
        self._paper_radius = self.model.geom("paper").size[0]
        self._paper_area = np.pi * self._paper_radius**2
        self._reward_fn = REWARD_FUNCTIONS[self.config.reward]

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(len(self.arm.joints) + 1,), dtype=np.float32)
        goal_space = gym.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(
            observation=gym.spaces.Box(-np.inf, np.inf, shape=(self.arm.observation_size,), dtype=np.float32),
            achieved_goal=goal_space,
            desired_goal=goal_space,
        )

        self._goal = np.array([sum(self.config.goal_range) / 2, 0.0, 1.0])
        self.wind = np.zeros(3)
        self._landing = None
        self._steps = 0

    @property
    def success_radius(self):
        """How far the paper's centre can be from the bin's centre and still clear the rim."""
        return self.config.bin_inner_radius - self._paper_radius

    @property
    def paper_terminal_speed(self):
        return terminal_speed(
            self._paper_mass,
            self.config.air_density,
            self.config.drag_coefficient,
            self._paper_area,
        )

    def joint_angles(self):
        return self.data.qpos[self._joint_qpos].copy()

    def joint_limits(self):
        ids = [self.model.joint(name).id for name in self.arm.joints]
        return self.model.jnt_range[ids, 0], self.model.jnt_range[ids, 1]

    def paper_state(self):
        """Paper position and linear velocity in world coordinates."""
        position = self.data.qpos[self._paper_qpos : self._paper_qpos + 3].copy()
        velocity = self.data.qvel[self._paper_qvel : self._paper_qvel + 3].copy()
        return position, velocity

    def hand_state(self):
        """Hand position and linear velocity. Requires up-to-date kinematics."""
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacobian, None, self._hand_site)
        return self.data.site_xpos[self._hand_site].copy(), jacobian @ self.data.qvel

    def compute_reward(self, achieved_goal, desired_goal, info):
        return self._reward_fn(achieved_goal, desired_goal, self.success_radius)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)

        noise = self.np_random.uniform(
            -self.config.reset_noise, self.config.reset_noise, size=len(self.arm.joints)
        )
        self.data.qpos[self._joint_qpos] = np.array(self.arm.home_pose) + noise

        # Random draw order: joint noise, goal distance, wind, bin angle. Keep this order:
        # the saved runs and the planar reference episodes depend on it.
        low, high = self.config.goal_range
        distance = self.np_random.uniform(low, high)
        self.wind = np.array([0.0, self.np_random.uniform(0.0, self.config.wind_max), 0.0])
        max_angle = np.radians(self.config.bin_angle_max)
        angle = self.np_random.uniform(-max_angle, max_angle)
        if angle == 0.0:
            self._goal = np.array([distance, 0.0, 1.0])  # no rounding from cos/sin
        else:
            self._goal = np.array([distance * np.cos(angle), distance * np.sin(angle), 1.0])

        # Optional overrides for fixed evaluations. The random draws above still happen,
        # so the rest of the episode sees the same random stream either way.
        options = options or {}
        if "goal" in options:
            self._goal = np.array([options["goal"][0], options["goal"][1], 1.0])
        if "wind" in options:
            self.wind = np.array([0.0, float(options["wind"]), 0.0])
        self.data.mocap_pos[self._bin_mocap] = [self._goal[0], self._goal[1], 0.0]

        self._landing = None
        self._steps = 0
        self.activation = np.zeros(len(self.arm.joints))
        self._attach_paper_to_hand()
        return self._observation(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        for _ in range(self.config.frame_skip):
            self._apply_joint_torques(action[:-1])
            mujoco.mj_step(self.model, self.data)
        self._attach_paper_to_hand()
        self._steps += 1

        info = {"is_success": False}
        release = action[-1] > self.config.release_threshold
        if release or self._steps >= self.config.max_steps:
            position, velocity = self.paper_state()
            self.data.qfrc_applied[:] = 0.0  # the arm goes limp during the flight
            flight = self.simulate_flight(position, velocity)
            self._landing = flight.landing
            info.update(
                release_position=position,
                release_velocity=velocity,
                flight_time=flight.flight_time,
                flight_path=flight.path,
                release_step=self._steps,
            )

        observation = self._observation()
        reward = float(
            self.compute_reward(observation["achieved_goal"], observation["desired_goal"], info)
        )
        terminated = self._landing is not None
        if terminated:
            info["is_success"] = bool(
                sparse_reward(
                    observation["achieved_goal"], observation["desired_goal"], self.success_radius
                )
                == 1.0
            )
            info["landing_error"] = float(
                np.linalg.norm(self._landing[:2] - self._goal[:2])
            )
        return observation, reward, terminated, False, info

    def simulate_flight(self, position, velocity):
        """Fly the paper until it descends through rim height or time runs out."""
        self.data.qpos[self._paper_qpos : self._paper_qpos + 3] = position
        self.data.qvel[self._paper_qvel : self._paper_qvel + 3] = velocity

        timestep = self.model.opt.timestep
        max_steps = int(round(self.config.max_flight_time / timestep))
        path = [np.array(position, dtype=float)]
        elapsed = 0.0
        for _ in range(max_steps):
            _, current_velocity = self.paper_state()
            self.data.xfrc_applied[self._paper_body, :3] = (
                drag_force(
                    current_velocity,
                    self.config.air_density,
                    self.config.drag_coefficient,
                    self._paper_area,
                    self.wind,
                )
                if self.config.drag
                else 0.0
            )
            mujoco.mj_step(self.model, self.data)
            elapsed += timestep

            current_position, current_velocity = self.paper_state()
            path.append(current_position)
            if current_position[2] <= self.config.rim_height and current_velocity[2] < 0:
                break

        self.data.xfrc_applied[self._paper_body, :3] = 0.0
        final_position, final_velocity = self.paper_state()
        return FlightResult(final_position, final_velocity, elapsed, np.array(path))

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=720, width=1280)
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, camera="video")  # fixed camera in office.xml
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _apply_joint_torques(self, command):
        """Advance activation one physics step and set the resulting joint torques.

        The activation update is the exact solution of da/dt = (u - a) / tau for a
        command u held over one timestep.
        """
        self.activation += self._activation_rate * (command - self.activation)
        speeds = self.data.qvel[self._joint_qvel]
        scale = torque_velocity_scale(
            self.activation, speeds, self._max_joint_speed, self.config.hill_curvature
        )
        self.data.qfrc_applied[self._joint_qvel] = self._max_torque * self.activation * scale

    def _attach_paper_to_hand(self):
        """Refresh kinematics and move the held paper to the hand."""
        mujoco.mj_forward(self.model, self.data)
        position, velocity = self.hand_state()
        self.data.qpos[self._paper_qpos : self._paper_qpos + 3] = position
        self.data.qvel[self._paper_qvel : self._paper_qvel + 3] = velocity

    def _observation(self):
        hand_position, hand_velocity = self.hand_state()
        angles = self.data.qpos[self._joint_qpos]
        speeds = self.data.qvel[self._joint_qvel]
        time_left = 1.0 - self._steps / self.config.max_steps
        # The planar arm moves in the x-z plane, so its hand terms have two components (x, z).
        axes = [0, 2] if self.arm.name == "planar3" else [0, 1, 2]
        observation = np.concatenate(
            [
                angles / np.pi,
                speeds / 20.0,
                hand_position[axes],
                hand_velocity[axes] / 10.0,
                [time_left],
                self.activation,
                [self.wind[1] if self.config.observe_wind else 0.0],
            ]
        )
        if self._landing is None:
            achieved = [hand_position[0], hand_position[1], 0.0]
        else:
            achieved = [self._landing[0], self._landing[1], 1.0]
        return {
            "observation": observation.astype(np.float32),
            "achieved_goal": np.array(achieved, dtype=np.float32),
            "desired_goal": self._goal.astype(np.float32),
        }
