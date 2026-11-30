"""Run local CPU release gates with the current, pre-provisioned Python.

Standalone mode verifies the public runtime without reference dependencies.
Dist needs JAX, build and the pyproject build requirements installed locally.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
CORE_TESTS = (
    "tests/test_cpu_e2e.py",
    "tests/test_doctor.py",
    "tests/test_generate.py",
    "tests/test_run_recovery.py",
    "tests/test_profiling.py",
    "tests/test_online_config.py",
    "tests/test_online_convrot.py",
)


def run(*args: str | Path, cwd: Path, env: dict[str, str]) -> int:
    command = [sys.executable, *(str(arg) for arg in args)]
    print(f"+ {shlex.join(command)}", flush=True)
    status = subprocess.run(command, cwd=cwd, env=env).returncode
    print(f"exit code: {status}", flush=True)
    return status if status >= 0 else 128 - status


def check_junit(report: Path, files: tuple[str, ...]) -> None:
    cases = list(ET.parse(report).iter("testcase"))
    skipped = [case.get("name", "?") for case in cases if case.find("skipped") is not None]
    if skipped:
        raise ValueError(f"unexpected skips or xfails in {report}: {', '.join(skipped)}")
    classnames = [case.get("classname", "").split(".") for case in cases]
    missing = [file for file in files if not any(Path(file).stem in name for name in classnames)]
    if missing:
        raise ValueError(f"no test results in {report} for: {', '.join(missing)}")


def test(mode: str, workdir: Path, junit_dir: Path, env: dict[str, str]) -> int:
    junit_dir.mkdir(parents=True, exist_ok=True)
    report = junit_dir / f"{mode}.xml"
    report.unlink(missing_ok=True)

    files = CORE_TESTS

    # Do not let ambient pytest flags or globally installed plugins filter the gate.
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    with tempfile.TemporaryDirectory(prefix=f"{mode}-", dir=workdir) as scratch:
        options = [
            "-m", "pytest", "--strict-markers", "-o", "xfail_strict=true",
            "-p", "no:cacheprovider", "--basetemp", Path(scratch) / "pytest",
            f"--junitxml={report}",
        ]
        status = run(*options, *files, cwd=ROOT, env=env)
    if status == 0:
        check_junit(report, files)
    return status


def dist(workdir: Path, env: dict[str, str]) -> int:
    outdir = workdir / "dist"
    outdir.mkdir(exist_ok=True)
    if any(outdir.iterdir()):
        raise ValueError(f"use a fresh workdir or empty the distribution directory: {outdir}")

    status = run(
        "-c", "import jax; "
        "raise SystemExit(0 if jax.default_backend() == 'cpu' else 'JAX CPU backend required')",
        cwd=workdir, env=env,
    )
    if status:
        return status
    with tempfile.TemporaryDirectory(prefix="build-", dir=workdir) as scratch:
        build_env = dict(env, TMPDIR=scratch, TMP=scratch, TEMP=scratch)
        # By default build creates the sdist, then builds the wheel from it.
        status = run(
            "-m", "build", "--no-isolation", "--outdir", outdir, ROOT,
            cwd=workdir, env=build_env,
        )
    if status:
        return status
    return run(ROOT / "tools/check_dist.py", outdir, cwd=workdir, env=env)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("standalone", "dist"),
        help="run standalone CPU tests or build and verify distributions",
    )
    parser.add_argument("--workdir", required=True, type=Path, help="scratch and output directory")
    parser.add_argument("--junit-dir", type=Path, help="pytest report directory (default: WORKDIR/junit)")
    args = parser.parse_args()
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", JAX_PLATFORM_NAME="cpu", CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
    )
    status_file = None
    try:
        workdir = args.workdir.expanduser().resolve()
        workdir.mkdir(parents=True, exist_ok=True)
        status_file = workdir / f"{args.mode}.exit-code"
        if args.mode == "dist":
            status = dist(workdir, env)
        else:
            junit_dir = args.junit_dir.expanduser().resolve() if args.junit_dir else workdir / "junit"
            status = test(args.mode, workdir, junit_dir, env)
    except (OSError, ValueError, ET.ParseError) as exc:
        print(f"ci_cpu {args.mode}: {exc}", file=sys.stderr)
        status = 1
    if status_file is not None:
        try:
            status_file.write_text(f"{status}\n", encoding="ascii")
        except OSError as exc:
            print(f"ci_cpu: could not record the exit code: {exc}", file=sys.stderr)
            status = status or 1
    print(f"{args.mode}: exit code {status}", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
