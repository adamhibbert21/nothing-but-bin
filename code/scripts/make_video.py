"""Assembles the clips from make_clips.py into one captioned video.

Title cards (with the claim each clip supports) go between the clips; every clip is
scaled to 1920x1080. Numbers on the cards are the report's test IQM success rates.
Optional background music: --music track.mp3 (mixed quietly, faded out at the end).

Usage (PowerShell: $env:PYTHONPATH = "." first; run make_clips.py first):
  python scripts/make_video.py [--clips runs/video] [--music track.mp3]
"""
import argparse
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
SIZE = (1920, 1080)
BG = (24, 26, 30)
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FADE = int(0.35 * FPS)

# (title, body lines, seconds) before each clip; None = no card.
SEQUENCE = [
    (("Nothing but Bin", ["Learning to throw crumpled paper into a bin from an office chair",
                          "Adam Hibbert  ·  Reinforcement Learning final project"], 5), None),
    (("The task", ["A seated 5-joint arm with muscle-like torque must swing, release,",
                   "and land the paper in a bin 1–2.5 m away, in an air-conditioner crosswind."], 5),
     "01_setup.mp4"),
    (("SAC+HER after 1M steps", ["98% of test throws go in (median-success seed shown)."], 4),
     "02_sac_montage.mp4"),
    (("Same bins, four agents", ["Test success:  SAC+HER 98%  ·  PPO 79% (defaults), 71% (tuned)",
                                 "CMA-ES 2% at 1M steps, 9% at 10M steps"], 5),
     "03_compare_grid.mp4"),
    (("Does it aim into the wind?", ["Top view, same bin, three wind speeds.",
                                     "Left: the agent observes the wind.  Right: the wind is hidden from it."], 5),
     "04_upwind_overhead.mp4"),
    (("Upwind aim emerges", ["Seeing the wind, SAC releases further upwind as the wind grows.",
                             "Without it, the agent aims for the average wind and misses at both extremes."], 5), None),
    (("A backswing before the throw", ["Most SAC throws start by drawing the hand back (blue: hand path)."], 4),
     "05_windup_slowmo.mp4"),
    (("Why model muscles?", ["With instant torque the arm flicks the paper almost at once (100% success, no wind-up).",
                             "The 40 ms muscle lag and Hill force-velocity curve force a real swing."], 5),
     "06_instant_vs_muscle.mp4"),
    (("Takeaways", ["SAC+HER  >>  PPO  >>  CMA-ES on this task",
                    "Upwind aim and a wind-up emerge; strict shoulder-to-wrist sequencing and body turn do not",
                    "Full results in the report"], 6), None),
]


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT, size)
    except OSError:  # Segoe UI ships with Windows; elsewhere fall back to Pillow's built-in font
        return ImageFont.load_default(size)


def card(title, lines):
    img = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(img)
    cy = SIZE[1] / 2 - 40 * len(lines)
    draw.text((SIZE[0] / 2, cy), title, font=font(72, True), fill=(255, 255, 255), anchor="mm")
    for i, line in enumerate(lines):
        draw.text((SIZE[0] / 2, cy + 110 + 60 * i), line, font=font(38), fill=(205, 210, 218), anchor="mm")
    return np.asarray(img)


def fade(frame, k, n):
    return (frame.astype(np.float32) * (k / n)).astype(np.uint8)


def card_frames(title, lines, seconds):
    still = card(title, lines)
    n = int(seconds * FPS)
    for i in range(n):
        k = min(i, n - 1 - i, FADE)
        yield fade(still, k, FADE) if k < FADE else still


def clip_frames(path):
    reader = imageio.get_reader(path)
    n = reader.count_frames()
    for i, frame in enumerate(reader):
        if frame.shape[1] != SIZE[0]:
            frame = np.asarray(Image.fromarray(frame).resize(SIZE, Image.LANCZOS))
        k = min(i, n - 1 - i, FADE)
        yield fade(frame, k, FADE) if k < FADE else frame
    reader.close()


def add_music(video, music, out, volume=0.25):
    duration = float(imageio.get_reader(video).get_meta_data()["duration"])
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, "-y", "-i", str(video), "-stream_loop", "-1", "-i", str(music),
                    "-filter:a", f"volume={volume},afade=t=in:d=1,afade=t=out:st={duration - 2.5}:d=2.5",
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-shortest", str(out)],
                   check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", default="runs/video")
    parser.add_argument("--out", default="runs/video/nothing_but_bin.mp4")
    parser.add_argument("--music")
    args = parser.parse_args()
    clips, out = Path(args.clips), Path(args.out)
    silent = out.with_name(out.stem + "_silent.mp4") if args.music else out
    count = 0
    with imageio.get_writer(silent, fps=FPS, codec="libx264", quality=8, macro_block_size=8) as writer:
        for card_spec, clip in SEQUENCE:
            parts = []
            if card_spec:
                parts.append(card_frames(*card_spec))
            if clip:
                parts.append(clip_frames(clips / clip))
            for part in parts:
                for frame in part:
                    writer.append_data(frame)
                    count += 1
    print(f"wrote {silent}  ({count / FPS:.1f} s)")
    if args.music:
        add_music(silent, args.music, out)
        print(f"wrote {out}  (with music)")


if __name__ == "__main__":
    main()
