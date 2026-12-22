"""Renders raw video clips of trained agents for the project video.

Each clip replays saved policies (the median-success seed of each agent, so the
throws are typical rather than best) on fixed bins and winds. Every 2 ms physics
substep is recorded, then frames are sampled at a fixed playback rate, so slow
motion is exact. After release the arm is frozen at its release pose and the paper
follows the simulated flight path (the env lets the arm fall limp during the
flight, which looks odd on camera). Below rim height the paper keeps falling under
gravity only, for the picture; the hit/miss verdict is the env's own.

Outputs MP4s (30 fps) to runs/video/. The env and evaluation code are untouched.

Usage (PowerShell: $env:PYTHONPATH = "." first):
  python scripts/make_clips.py [--only 03_compare] [--out runs/video]
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from paper_throw import evaluation
from paper_throw.cmaes_policy import MLPPolicy
from paper_throw.env import EnvConfig, PaperThrowEnv

ROOT = Path("runs/exp")
FPS = 30
W, H = 1280, 720
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"

# The fixed camera sits on the +y wall, so bins far to the left (+y) leave the frame:
# clips keep left bins within ~15 degrees.
# Each agent is filmed with its median-success seed (runs/exp/*/final_eval.npz).
AGENTS = {
    "sac": ("main/sac_default/seed1", "SAC+HER"),
    "ppo_default": ("main/ppo_default/seed2", "PPO (defaults)"),
    "ppo_tuned": ("main/ppo_tuned/seed5", "PPO (tuned)"),
    "cmaes_long": ("main/cmaes_tuned_long/seed9", "CMA-ES (10M steps)"),
    "sac_instant": ("instant/sac_default/seed1", "SAC+HER, instant torque"),
    "sac_hidden": ("hiddenwind/sac_default/seed2", "SAC+HER, wind hidden"),
}

PAPER_TRAIL = (1.0, 0.55, 0.1, 1.0)
HAND_TRAIL = (0.2, 0.55, 1.0, 1.0)
WIND_COLORS = {0.0: (0.35, 0.75, 1.0, 1.0), 0.75: (1.0, 0.7, 0.1, 1.0), 1.5: (0.95, 0.2, 0.2, 1.0)}


def goal(distance, angle_deg):
    a = np.radians(angle_deg)
    return (distance * np.cos(a), distance * np.sin(a))


# --------------------------------------------------------------------------- loading

def load_agent(key):
    folder = ROOT / AGENTS[key][0]
    config = json.loads((folder / "config.json").read_text())
    env_config = EnvConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in config["env"].items()})
    if config["algo"] == "cmaes":
        settings = config["algo_settings_resolved"]
        env = PaperThrowEnv(env_config)
        policy = MLPPolicy(env.observation_space["observation"].shape[0] + 3, env.action_space.shape[0],
                           settings["hidden"], np.load(folder / "input_scale.npy"),
                           np.load(folder / "input_mean.npy"))
        policy.set_params(np.load(folder / "weights.npy"))
    else:
        policy = evaluation.load_sb3_policy(folder, config, env_config)
    return policy, env_config


# --------------------------------------------------------------------------- recording

class FilmEnv(PaperThrowEnv):
    """PaperThrowEnv that keeps one qpos snapshot per physics substep (observes only)."""

    def reset(self, *, seed=None, options=None):
        self.snaps, self.hands = [], []
        return super().reset(seed=seed, options=options)

    def _snap(self):
        mujoco.mj_kinematics(self.model, self.data)  # positions only; mj_step recomputes them
        q = self.data.qpos.copy()
        hand = self.data.site_xpos[self._hand_site].copy()
        q[self._paper_qpos:self._paper_qpos + 3] = hand  # the held paper sits in the hand
        self.snaps.append(q)
        self.hands.append(hand)

    def _apply_joint_torques(self, command):
        super()._apply_joint_torques(command)
        self._snap()

    def simulate_flight(self, position, velocity):
        self._snap()  # the arm at release
        return super().simulate_flight(position, velocity)


def record(env, policy, target, wind, seed=0):
    obs, _ = env.reset(seed=seed, options={"goal": target, "wind": wind})
    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(policy(obs))
    dt = env.model.opt.timestep
    path = [p.copy() for p in info["flight_path"]]
    # Below rim height: keep falling under gravity, for the picture only.
    velocity = (path[-1] - path[-2]) / dt if len(path) > 1 else np.zeros(3)
    while path[-1][2] > 0.03 and len(path) < 5000:
        velocity = velocity + np.array([0, 0, -9.81]) * dt
        path.append(path[-1] + velocity * dt)
    return {
        "snaps": env.snaps, "hands": np.array(env.hands), "path": np.array(path),
        "n_flight": len(info["flight_path"]), "dt": dt, "success": bool(info["is_success"]),
        "error": float(info["landing_error"]), "release_step": int(info["release_step"]),
        "goal": target, "wind": wind, "mocap": env.data.mocap_pos.copy(), "paper_qpos": env._paper_qpos,
    }


def timeline(ep, slow, lead=0.4, tail=1.0):
    """List of (sample, time_since_reset) per output frame: arm phase, flight, then hold."""
    n_arm, n_path = len(ep["snaps"]), len(ep["path"])
    total = (n_arm - 1 + n_path - 1) * ep["dt"]
    frames = [(0, 0.0)] * int(lead * FPS)
    t = 0.0
    while t <= total:
        frames.append((int(round(t / ep["dt"])), t))
        t += 1.0 / (FPS * slow)
    frames += [(n_arm - 1 + n_path - 1, total)] * int(tail * FPS)
    return frames


# --------------------------------------------------------------------------- rendering

class Painter:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.renderer = mujoco.Renderer(model, height=H, width=W)
        self.overhead = mujoco.MjvCamera()
        self.overhead.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.overhead.lookat[:] = [1.0, 0.0, 0.4]
        self.overhead.distance = 2.6  # frames bins straight ahead out to ~2.5 m
        self.overhead.elevation = -90
        self.overhead.azimuth = 90

    def _sphere(self, pos, radius, rgba):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([radius, 0, 0]), np.asarray(pos, float), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        scene.ngeom += 1

    def _line(self, a, b, width, rgba):
        scene = self.renderer.scene
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))
        scene.ngeom += 1

    def frame(self, ep, sample, view="video", paper_trail=None, hand_trail=False, old_trails=(),
              aim_line=False):
        """One RGB frame of episode ep at substep `sample` (arm phase, then flight)."""
        n_arm = len(ep["snaps"])
        q = ep["snaps"][min(sample, n_arm - 1)].copy()
        k = sample - (n_arm - 1)
        if k > 0:
            q[ep["paper_qpos"]:ep["paper_qpos"] + 3] = ep["path"][min(k, len(ep["path"]) - 1)]
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        self.data.mocap_pos[:] = ep["mocap"]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.overhead if view == "overhead" else "video")
        # Top view: no shadows, or each trail casts a second dotted arc on the floor.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = view != "overhead"
        if aim_line:
            gx, gy = ep["goal"]
            self._line([0, 0, 0.02], [gx, gy, 0.02], 0.006, (1, 1, 1, 0.6))
        for path, rgba in old_trails:
            for p in path[::12]:
                self._sphere(p, 0.014, rgba)
        if paper_trail is not None and k > 0:
            for p in ep["path"][:min(k, len(ep["path"]))][::12]:
                self._sphere(p, 0.014, paper_trail)
        if hand_trail:
            for p in ep["hands"][:min(sample, n_arm - 1) + 1][::2]:
                self._sphere(p, 0.016, HAND_TRAIL)
        return self.renderer.render()


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:  # Segoe UI ships with Windows; elsewhere fall back to Pillow's built-in font
        return ImageFont.load_default(size)


def text(draw, xy, s, size, fill=(255, 255, 255), bold=False, anchor="la"):
    x, y = xy
    f = font(size, bold)
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (2, 2)):  # dark outline for legibility
        draw.text((x + dx, y + dy), s, font=f, fill=(0, 0, 0), anchor=anchor)
    draw.text((x, y), s, font=f, fill=fill, anchor=anchor)


def bin_label(ep):
    gx, gy = ep["goal"]
    d, a = np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))
    side = "straight" if abs(a) < 1 else f"{abs(a):.0f}° {'left' if a > 0 else 'right'}"
    return f"bin {d:.2f} m, {side}  ·  wind {ep['wind']:.2f} m/s"


def overlay(img, ep, sample, title, slow, size=(W, H), show_bin=True):
    img = Image.fromarray(img).resize(size, Image.LANCZOS) if size != (W, H) else Image.fromarray(img)
    draw = ImageDraw.Draw(img)
    s = size[0] / W
    text(draw, (24 * s, 16 * s), title, int(40 * s), bold=True)
    if slow != 1:
        text(draw, (size[0] - 24 * s, 20 * s), f"{slow:g}× slow motion", int(28 * s), anchor="ra")
    if show_bin:
        text(draw, (24 * s, size[1] - 52 * s), bin_label(ep), int(28 * s))
    landed = sample >= len(ep["snaps"]) - 1 + ep["n_flight"] - 1
    if landed:
        if ep["success"]:
            text(draw, (size[0] / 2, size[1] * 0.25), "IN", int(110 * s), (90, 230, 110), True, "mm")
        else:
            text(draw, (size[0] / 2, size[1] * 0.25), f"MISS ({ep['error']:.2f} m off)", int(72 * s),
                 (255, 90, 80), True, "mm")
    return np.asarray(img)


def write(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)
    print(f"wrote {path}  ({len(frames) / FPS:.1f} s)")


def canvas(panels, header=None, footer=None, size=(1920, 1080)):
    """Places equal panels side by side (or 2x2 for four) on a dark canvas with captions."""
    img = Image.new("RGB", size, (24, 26, 30))
    n = len(panels)
    if n == 4:
        pw, ph = size[0] // 2, size[1] // 2
        for i, p in enumerate(panels):
            img.paste(Image.fromarray(p), ((i % 2) * pw, (i // 2) * ph))
    else:
        pw = size[0] // n
        ph = pw * 9 // 16
        top = (size[1] - ph) // 2
        for i, p in enumerate(panels):
            img.paste(Image.fromarray(p), (i * pw, top))
    draw = ImageDraw.Draw(img)
    if header:
        text(draw, (size[0] / 2, 140), header, 46, bold=True, anchor="mm")
    if footer:
        for i, line in enumerate(footer.split("\n")):
            text(draw, (size[0] / 2, size[1] - 150 + 44 * i), line, 32, anchor="mm")
    return np.asarray(img)


def project(point, model):
    """Pixel position of a world point in the fixed `video` camera."""
    cam = model.camera("video")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pos, rot = data.cam_xpos[cam.id], data.cam_xmat[cam.id].reshape(3, 3)
    d = rot.T @ (np.asarray(point) - pos)  # camera frame: x right, y up, looks along -z
    f = (H / 2) / np.tan(np.radians(model.cam_fovy[cam.id]) / 2)
    return W / 2 + f * d[0] / -d[2], H / 2 - f * d[1] / -d[2]


# --------------------------------------------------------------------------- clips

def clip_setup(out):
    policy, cfg = load_agent("sac")
    env = FilmEnv(cfg)
    ep = record(env, policy, goal(1.75, 25), 0.75)
    painter = Painter(env.model)
    img = Image.fromarray(painter.frame(ep, 0))
    draw = ImageDraw.Draw(img)
    labels = [((0.0, -0.25, 1.05), "5-joint arm"), ((0.0, 0.0, 0.45), "swivel chair"),
              ((ep["goal"][0], ep["goal"][1], 0.32), "bin: 1–2.5 m, ±45°"),
              ((1.25, -1.7, 1.25), "AC crosswind, 0–1.5 m/s"), ((0.1, 0.9, 0.78), "desk")]
    for point, label in labels:
        u, v = project(point, env.model)
        draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=(255, 200, 60), outline=(0, 0, 0), width=2)
        text(draw, (u + 14, v - 18), label, 30, bold=True)
    text(draw, (24, 16), "Nothing but Bin: the task", 44, bold=True)
    text(draw, (24, H - 52), "Hold the paper, swing, release: hit the bin in a crosswind", 30)
    frame = np.asarray(img)
    img.save(out / "01_setup.png")
    write(out / "01_setup.mp4", [frame] * (5 * FPS))


def episode_frames(painter, ep, title, slow, size=(W, H), **kw):
    return [overlay(painter.frame(ep, s, **kw), ep, s, title, slow, size) for s, _ in timeline(ep, slow)]


def clip_sac_montage(out):
    policy, cfg = load_agent("sac")
    env = FilmEnv(cfg)
    painter = Painter(env.model)
    frames = []
    for target in (goal(1.0, 0), goal(2.5, 0), goal(1.75, 15), goal(1.4, -40), goal(2.2, -25)):
        ep = record(env, policy, target, 0.75)
        frames += episode_frames(painter, ep, "SAC+HER", 2, paper_trail=PAPER_TRAIL)
    write(out / "02_sac_montage.mp4", frames)


def side_by_side(painters_eps, titles, slow, header, footer, panel_kw):
    """Plays several episodes in sync; each holds its last frame until the longest ends."""
    n = len(painters_eps)
    size = (960, 540)
    lines = [timeline(ep, slow) for _, ep in painters_eps]
    length = max(len(l) for l in lines)
    frames = []
    for i in range(length):
        panels = []
        for (painter, ep), line, title, kw in zip(painters_eps, lines, titles, panel_kw):
            s = line[min(i, len(line) - 1)][0]
            panels.append(overlay(painter.frame(ep, s, **kw), ep, s, title, 1, size))
        frames.append(canvas(panels, header if n != 4 else None, footer if n != 4 else None))
    if slow != 1:
        for k in range(len(frames)):
            im = Image.fromarray(frames[k])
            text(ImageDraw.Draw(im), (1896, 1050 if n == 4 else 40), f"{slow:g}× slow motion", 28,
                 anchor="rd" if n == 4 else "ra")
            frames[k] = np.asarray(im)
    return frames


def clip_compare(out):
    keys = ("sac", "ppo_default", "ppo_tuned", "cmaes_long")
    agents = {k: load_agent(k) for k in keys}
    envs = {k: FilmEnv(agents[k][1]) for k in keys}
    painters = {k: Painter(envs[k].model) for k in keys}
    frames = []
    for target in (goal(1.2, 0), goal(2.4, 10), goal(1.8, -35)):
        pe = [(painters[k], record(envs[k], agents[k][0], target, 0.75)) for k in keys]
        frames += side_by_side(pe, [AGENTS[k][1] for k in keys], 2, None, None,
                               [{"paper_trail": PAPER_TRAIL}] * 4)
    write(out / "03_compare_grid.mp4", frames)


def clip_upwind(out):
    """Overhead: same bin, winds 0 / 0.75 / 1.5; trails accumulate. Wind-observing vs hidden."""
    keys = ("sac", "sac_hidden")
    agents = {k: load_agent(k) for k in keys}
    envs = {k: FilmEnv(agents[k][1]) for k in keys}
    painters = {k: Painter(envs[k].model) for k in keys}
    target = goal(2.0, 0)
    old = {k: [] for k in keys}
    frames = []
    for wind in (0.0, 0.75, 1.5):
        pe = [(painters[k], record(envs[k], agents[k][0], target, wind)) for k in keys]
        kw = [{"view": "overhead", "paper_trail": WIND_COLORS[wind], "old_trails": list(old[k]),
               "aim_line": True} for k in keys]
        frames += side_by_side(pe, ["SAC+HER (sees the wind)", "SAC+HER (wind hidden)"], 1,
                               "Top view: AC blows from the bottom of the frame",
                               "blue: no wind   ·   amber: 0.75 m/s   ·   red: 1.5 m/s\n"
                               "white line: straight at the bin", kw)
        for k, (_, ep) in zip(keys, pe):
            old[k].append((ep["path"], WIND_COLORS[wind]))
    write(out / "04_upwind_overhead.mp4", frames)


def clip_windup(out):
    policy, cfg = load_agent("sac")
    env = FilmEnv(cfg)
    painter = Painter(env.model)
    ep = record(env, policy, goal(2.5, 0), 0.75)
    frames = episode_frames(painter, ep, "Wind-up (blue: hand path)", 6, hand_trail=True,
                            paper_trail=PAPER_TRAIL)
    write(out / "05_windup_slowmo.mp4", frames)


def clip_instant(out):
    keys = ("sac", "sac_instant")
    agents = {k: load_agent(k) for k in keys}
    envs = {k: FilmEnv(agents[k][1]) for k in keys}
    painters = {k: Painter(envs[k].model) for k in keys}
    frames = []
    for target in (goal(2.2, 0), goal(1.5, -30)):
        pe = [(painters[k], record(envs[k], agents[k][0], target, 0.75)) for k in keys]
        frames += side_by_side(pe, ["Muscle model (40 ms lag + Hill curve)", "Instant torque"], 6,
                               "Same agent type, different arm",
                               "blue: hand path", [{"hand_trail": True, "paper_trail": PAPER_TRAIL}] * 2)
    write(out / "06_instant_vs_muscle.mp4", frames)


CLIPS = {"01_setup": clip_setup, "02_sac_montage": clip_sac_montage, "03_compare": clip_compare,
         "04_upwind": clip_upwind, "05_windup": clip_windup, "06_instant": clip_instant}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=list(CLIPS))
    parser.add_argument("--out", default="runs/video")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.only or CLIPS:
        CLIPS[name](out)


if __name__ == "__main__":
    main()
