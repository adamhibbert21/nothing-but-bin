# Human throwing references for the week-4 behavior analysis (verified 2026-11-19)

Every entry below was checked against its Crossref record (title, authors, journal, volume, pages, year). Content claims come from the PubMed abstract (PMID given) or the publisher page, never from memory. Claims that need the full text are marked as such and are **not** used. Most sources study standing or seated overarm throws (baseball, tennis balls, javelin), not a seated paper toss, so they are context for "is this signature present", not numbers to match.

## Per signature

**1. Body-outward sequencing.**
- Putnam (1993): reviews proximal-to-distal sequencing in striking and throwing. It argues the sequence comes from interaction between adjacent segments, not only from joint torques, and that differences in segment interaction explain variation in timing between skills (PMID 8505347, abstract).
- Hirashima et al. (2007): skilled pitchers throwing at three speeds. Fingertip speed came mainly from trunk rotation, shoulder internal rotation, elbow extension and wrist flexion. Proximal (shoulder and trunk) muscle torque created interaction torques that drove the distal joints: "hierarchical control" (PMID 17079349, abstract).
- No verified source gives a peak-time lag number from its abstract, so the README gives no human lag values. (The often-quoted pitching order, elbow extension peaking before shoulder internal rotation, needs full texts that weren't checked, so it isn't cited.)

**2. Wind-up.**
- Roach et al. (2013): in human overhand throwing, the arm-cocking phase stretches shoulder tissues that store elastic energy and then release it to speed up the arm; braces that limit cocking reduce this. *Transfer:* the simulated arm has no elastic tendons, so a backswing can only buy path length and time to accelerate, not stored energy.

**3. Graded speed with distance.**
- Wilson et al. (2016): ten expert throwers hit targets at 3 distances × 3 heights and scaled their release angle, speed and height to target location (PMID 26766510, abstract).
- Hirashima et al. (2007): throws at different speeds used the same four main motions with their angular velocities scaled, i.e. one technique scaled rather than different techniques (abstract).

**4. Release near peak hand speed.**
- Hore et al. (1995): seated throwers with a fixed trunk, targets at 1.5, 3.0 and 4.5 m. 95% of release times fell within about 9.6 ms (finger opening 10.0 ms) when lined up to the moment the hand was vertical, and this did not depend on distance (PMID 7789435, abstract).
- No verified source says outright that humans release at peak hand speed, so the README frames signature 4 as a design check, not a match to a human value. Hore et al.'s ~10 ms release window is finer than the simulation's 20 ms release decision.

**5. Upwind aim.**
- No study of humans adjusting aim for a crosswind in throwing was found (searched 2026-11-19). The README says so; this signature is judged against physics (aim into the wind so drift carries the paper onto the bin), not against a human study.

**6. Turning the body toward side bins.**
- Hirashima et al. (2007): trunk rotation is one of the four main contributors to fingertip speed in standing pitchers (abstract).
- Chow, Kuenster & Lim (2003): seated (wheelchair) javelin throwers. Trunk inclination at release correlated with functional class, and release speed with distance (publisher abstract).
- Watts, Pessotto & Hore (2004): skilled throwers **seated with the chest fixed** hit targets at different heights and distances by changing the finger-path direction (via upper-arm orientation), with no change in release timing (PMID 15232669, abstract). *Transfer:* a seated thrower can aim with the arm alone, so a chair swivel isn't required to aim. Its absence is not un-human for a seated toss, unlike missing trunk rotation in a standing throw.

## BibTeX (ready to copy into proposal/references.bib)

```bibtex
@article{putnam1993sequential,
  author  = {Putnam, Carol A.},
  title   = {Sequential motions of body segments in striking and throwing skills: Descriptions and explanations},
  journal = {Journal of Biomechanics},
  volume  = {26},
  pages   = {125--135},
  year    = {1993},
  url     = {https://doi.org/10.1016/0021-9290(93)90084-R}
}
@article{hirashima2007control,
  author  = {Hirashima, Masaya and Kudo, Kazutoshi and Watarai, Koji and Ohtsuki, Tatsuyuki},
  title   = {Control of {3D} Limb Dynamics in Unconstrained Overarm Throws of Different Speeds Performed by Skilled Baseball Players},
  journal = {Journal of Neurophysiology},
  volume  = {97},
  number  = {1},
  pages   = {680--691},
  year    = {2007},
  url     = {https://doi.org/10.1152/jn.00348.2006}
}
@article{roach2013elastic,
  author  = {Roach, Neil T. and Venkadesan, Madhusudhan and Rainbow, Michael J. and Lieberman, Daniel E.},
  title   = {Elastic energy storage in the shoulder and the evolution of high-speed throwing in {Homo}},
  journal = {Nature},
  volume  = {498},
  number  = {7455},
  pages   = {483--486},
  year    = {2013},
  url     = {https://doi.org/10.1038/nature12267}
}
@article{wilson2016affordances,
  author  = {Wilson, Andrew D. and Weightman, Andrew and Bingham, Geoffrey P. and Zhu, Qin},
  title   = {Using task dynamics to quantify the affordances of throwing for long distance and accuracy},
  journal = {Journal of Experimental Psychology: Human Perception and Performance},
  volume  = {42},
  number  = {7},
  pages   = {965--981},
  year    = {2016},
  url     = {https://doi.org/10.1037/xhp0000199}
}
@article{hore1995timing,
  author  = {Hore, J. and Watts, S. and Martin, J. and Miller, B.},
  title   = {Timing of finger opening and ball release in fast and accurate overarm throws},
  journal = {Experimental Brain Research},
  volume  = {103},
  number  = {2},
  pages   = {277--286},
  year    = {1995},
  url     = {https://doi.org/10.1007/BF00231714}
}
@article{watts2004simple,
  author  = {Watts, S. and Pessotto, I. and Hore, J.},
  title   = {A simple rule for controlling overarm throws to different targets},
  journal = {Experimental Brain Research},
  volume  = {159},
  number  = {3},
  pages   = {329--339},
  year    = {2004},
  url     = {https://doi.org/10.1007/s00221-004-1957-3}
}
@article{chow2003wheelchair,
  author  = {Chow, John W. and Kuenster, Ann F. and Lim, Young-tae},
  title   = {Kinematic Analysis of Javelin Throw Performed by Wheelchair Athletes of Different Functional Classes},
  journal = {Journal of Sports Science and Medicine},
  volume  = {2},
  number  = {2},
  pages   = {36--46},
  year    = {2003},
  url     = {https://www.jssm.org/jssm-02-36.xml-abst}
}
```

## How each was verified

| Key | Crossref / record | Content source |
|---|---|---|
| putnam1993sequential | Crossref DOI 10.1016/0021-9290(93)90084-r | PubMed 8505347 abstract |
| hirashima2007control | Crossref DOI 10.1152/jn.00348.2006 | PubMed 17079349 abstract |
| roach2013elastic | Crossref DOI 10.1038/nature12267 | search summaries of the paper and Harvard press release; claim kept to the cocking-phase energy storage |
| wilson2016affordances | Crossref DOI 10.1037/xhp0000199 | PubMed 26766510 abstract |
| hore1995timing | Crossref DOI 10.1007/bf00231714 (pages 277-286 from PubMed) | PubMed 7789435 abstract |
| watts2004simple | Crossref DOI 10.1007/s00221-004-1957-3 | PubMed 15232669 abstract |
| chow2003wheelchair | JSSM page (HTTP 200, title and authors match); JSSM issues no DOI | JSSM abstract page and search summary |

Checked but not used: Fleisig et al. (1999), J Biomech 32:1371-1375, DOI 10.1016/s0021-9290(99)00127-x. Verified, but its abstract doesn't state the order of joint peaks.
Chow (2003) volume 2, issue 2, pages 36-46 and date 2003-06-01 confirmed from the JSSM page's citation metadata.
