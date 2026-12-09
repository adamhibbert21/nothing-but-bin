"""Builds the code submission zip from an explicit list of what goes in.

Layout inside the zip (one top folder, so it unzips cleanly):
  nothing_but_bin/README.md   <- ../README.md (the submission README)
  nothing_but_bin/code/...    <- this folder: source, tests, configs, docs, saved results
  nothing_but_bin/report/...  <- ../report: LaTeX source, generated figures and tables, PDF

Left out: the virtual environment, caches, training locks, development backups
(docs/*-baseline), prototype-stage runs and rendered video files.

Usage (from this folder): python scripts/make_submission_zip.py [--out ../nothing_but_bin_code.zip]
"""
import argparse
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the code folder
TOP = "nothing_but_bin"
CODE_DIRS = ("paper_throw", "scripts", "tests", "conditions", "settings", "experiments", "docs",
             "runs/exp", "runs/sweep")
CODE_FILES = ("requirements.txt", "pytest.ini", "runs/phase2_sweep_rank.md",
              # prototype model + its log: tests/test_evaluation.py checks it still scores the same
              "runs/v3_raised_pose_300k/smoke_human5_shaped_ang45_wind1.5_seed2.zip",
              "runs/v3_raised_pose_300k/smoke_human5_shaped_ang45_wind1.5_seed2.json")
REPORT_FILES = ("main_final.tex", "main_final.pdf", "references.bib", "plainnat_nourl.bst")
REPORT_DIRS = ("figures", "tables")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_NAMES = {"RUNNING.lock"}
SKIP_SUFFIXES = {".pyc"}


def keep(path):
    return (not SKIP_PARTS.intersection(path.parts) and path.name not in SKIP_NAMES
            and path.suffix not in SKIP_SUFFIXES and not any(p.endswith("-baseline") for p in path.parts))


def entries():
    """(source path, name in zip) for every file that goes in."""
    out = [(HERE.parent / "README.md", f"{TOP}/README.md")]
    for rel in CODE_FILES:
        out.append((HERE / rel, f"{TOP}/code/{rel}"))
    for rel in CODE_DIRS:
        out += [(p, f"{TOP}/code/{p.relative_to(HERE).as_posix()}")
                for p in sorted((HERE / rel).rglob("*")) if p.is_file() and keep(p.relative_to(HERE))]
    report = HERE.parent / "report"
    out += [(report / name, f"{TOP}/report/{name}") for name in REPORT_FILES]
    for rel in REPORT_DIRS:
        out += [(p, f"{TOP}/report/{p.relative_to(report).as_posix()}")
                for p in sorted((report / rel).rglob("*")) if p.is_file()]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(HERE.parent / "nothing_but_bin_code.zip"))
    args = parser.parse_args(argv)
    files = entries()
    missing = [str(src) for src, _ in files if not src.exists()]
    if missing:
        raise FileNotFoundError("missing: " + ", ".join(missing))
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for src, name in files:
            z.write(src, name)
    size = Path(args.out).stat().st_size / 2**20
    print(f"wrote {args.out}: {len(files)} files, {size:.1f} MB")


if __name__ == "__main__":
    main()
