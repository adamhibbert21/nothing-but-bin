# Sources for the arm parameters (verified 2026-11-19)

Design: `docs/2026-11-19-leftovers-design.md`. Values are **cited, not changed**: changing any would invalidate every run since phase 1. Where a value disagrees with the literature, that goes into the README's Known limitations.

Every reference was checked against Crossref (title, authors, journal, volume, pages, year). Content comes from the PubMed abstract, the paper's own table (de Leva), or the documentation page quoted. How the trained agents use each limit was measured on the week-4 replays (`runs/exp/*/*/seed*/behavior.npz`).

| Parameter | Value in the model | Source and published value | Verdict |
|---|---|---|---|
| Segment masses (`arm_human5.xml`) | upper arm 2.0 kg, forearm 1.2 kg, hand 0.45 kg, torso 30 kg, head 5 kg | de Leva (1996), Table 4, adult males, % of body mass: upper arm 2.71, forearm 1.62, hand 0.61, trunk 43.46, head 6.94. For 75 kg: 2.03, 1.22, 0.46, 32.6, 5.2 kg | **matches** a 75 kg man (torso 8% light; the torso only rotates with the chair) |
| Segment lengths | upper arm 0.30 m, forearm 0.27 m | de Leva (1996), males: upper arm 281.7 mm, forearm 268.9 mm | **matches** (upper arm 6% long) |
| Activation time constant | 40 ms, one constant for both rise and fall | Zajac (1989), as quoted by the OpenSim documentation: activation 10 ms, deactivation 40 ms. MuJoCo's muscle default is the same pair (`timeconst` "0.01 0.04", XML reference) | **partly**: 40 ms is the published *deactivation* value; real activation is ~4× faster, so the simulated arm builds force more slowly than a real one |
| Hill curvature a/F0 | 0.25 | Hill (1938) gives the force-velocity equation. Baratta et al. (1995) fitted a/P0 from 0.067 to 0.927 across nine cat hindlimb muscles, depending on fibre type | **within the measured range** (no single standard value exists; the range is from cat, not human, muscle) |
| Torque limits (N m) | swivel 20, shoulder flex 30, shoulder abd 25, shoulder rot 15, elbow 20, wrist 6 | Holzbaur et al. (2007), maximum isometric moments in 10 young adults: largest shoulder adductors 67.9 ± 28.4 N m, smallest wrist extensors 10.2 ± 4.6 N m | **below** measured strength: shoulder roughly ½ to ⅓, wrist about ⅔. The agents run at 70-99% median peak activation, so these limits bind |
| Joint speed limits (rad/s, zero-torque speed of the Hill curve) | swivel 6, shoulder 20 / 20 / 25, elbow 26, wrist 32 | no verified source | **not binding**: SAC and PPO reach only 15-41% of each cap (median peak speed per throw) |
| Swivel (chair) torque and speed | 20 N m, 6 rad/s | design estimate (feet pushing on the floor); no source | unsourced; the agents barely use the swivel (week-4 body-turn result) |

**What this means for the report.** Masses and lengths are standard anthropometry. The time constant and torque limits make the arm *slower and weaker* than a healthy adult: force builds over 40 ms instead of ~10 ms, and peak torques are below measured maximum strength. The speed caps don't matter in practice, since the agents never get near them. A weaker, slower arm still has to deliver 2-6 m/s release speeds for 1-2.5 m bins, which it does. These choices make the task harder, not easier, and they can't explain the missing shoulder-first sequence by making the arm unrealistically strong.

## BibTeX

```bibtex
@article{deleva1996adjustments,
  author  = {de Leva, Paolo},
  title   = {Adjustments to {Zatsiorsky-Seluyanov's} segment inertia parameters},
  journal = {Journal of Biomechanics},
  volume  = {29},
  number  = {9},
  pages   = {1223--1230},
  year    = {1996},
  url     = {https://doi.org/10.1016/0021-9290(95)00178-6}
}
@article{zajac1989muscle,
  author  = {Zajac, Felix E.},
  title   = {Muscle and tendon: properties, models, scaling, and application to biomechanics and motor control},
  journal = {Critical Reviews in Biomedical Engineering},
  volume  = {17},
  number  = {4},
  pages   = {359--411},
  year    = {1989},
  url     = {https://pubmed.ncbi.nlm.nih.gov/2676342/}
}
@article{hill1938heat,
  author  = {Hill, A. V.},
  title   = {The heat of shortening and the dynamic constants of muscle},
  journal = {Proceedings of the Royal Society of London. Series B - Biological Sciences},
  volume  = {126},
  number  = {843},
  pages   = {136--195},
  year    = {1938},
  url     = {https://doi.org/10.1098/rspb.1938.0050}
}
@article{baratta1995force,
  author  = {Baratta, R. V. and Solomonow, M. and Best, R. and Zembo, M. and D'Ambrosia, R.},
  title   = {Force-velocity relations of nine load-moving skeletal muscles},
  journal = {Medical \& Biological Engineering \& Computing},
  volume  = {33},
  number  = {4},
  pages   = {537--544},
  year    = {1995},
  url     = {https://doi.org/10.1007/BF02522511}
}
@article{holzbaur2007moment,
  author  = {Holzbaur, Katherine R. S. and Delp, Scott L. and Gold, Garry E. and Murray, Wendy M.},
  title   = {Moment-generating capacity of upper limb muscles in healthy adults},
  journal = {Journal of Biomechanics},
  volume  = {40},
  number  = {11},
  pages   = {2442--2449},
  year    = {2007},
  url     = {https://doi.org/10.1016/j.jbiomech.2006.11.013}
}
@misc{mujoco_xmlreference,
  author       = {{Google DeepMind}},
  title        = {{MuJoCo} {XML} Reference: muscle actuator, timeconst},
  howpublished = {MuJoCo documentation},
  url          = {https://mujoco.readthedocs.io/en/stable/XMLreference.html}
}
```

## How each was verified

| Key | Record | Content |
|---|---|---|
| deleva1996adjustments | Crossref 10.1016/0021-9290(95)00178-6 | the paper's Table 4, read from the PDF (UFABC copy) |
| zajac1989muscle | PubMed 2676342 (no DOI in Crossref for this journal issue) | 10/40 ms quoted from the OpenSim "First-Order Activation Dynamics" page, which cites Zajac 1989 and Winters 1990; Zajac's abstract doesn't state the numbers |
| hill1938heat | Crossref 10.1098/rspb.1938.0050 (issue 843 from the journal record) | cited for the equation only |
| baratta1995force | Crossref / PubMed 7475384 | abstract: a/P0 0.067 (EDL) to 0.927 (soleus), cat hindlimb |
| holzbaur2007moment | Crossref 10.1016/j.jbiomech.2006.11.013, PubMed 17250841 | abstract: 67.9 ± 28.4 N m and 10.2 ± 4.6 N m |
| mujoco_xmlreference | MuJoCo `doc/XMLreference.rst` on GitHub (main) | line `timeconst: real(2), "0.01 0.04"` |

Usage numbers: median over throws of each joint's peak |speed| divided by its cap. SAC main 0.15-0.39, PPO main 0.19-0.41. Median peak |activation|: SAC 0.72-0.97, PPO 0.70-0.99.
