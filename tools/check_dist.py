"""Check the contents of one local h3x wheel and sdist without extracting them."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Set
from configparser import ConfigParser
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import stat
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
LICENSES = {"LICENSE", "THIRD_PARTY.md"}
LOCAL_DIRS = {
    "__pycache__", "artifacts", "build", "cache", "checkpoints", "data", "dist",
    "htmlcov", "outputs", "runs", "venv",
}
EGG_INFO_MEMBERS = (
    "PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt", "requires.txt", "top_level.txt",
)


def package_sources() -> set[str]:
    # Mirror Python package sources and the explicit native source.
    package = ROOT / "src/h3x"
    files = {"h3x/__init__.py", "h3x/cli.py", "h3x/ops/cublaslt_f32.cc", "h3x/ops/flash_split.cc", "h3x/ops/time_silu.cu"}
    for path in package.rglob("*.py"):
        rel = path.relative_to(package)
        # h3x/data is a real package; any other local data directory is not.
        dirs = rel.parts[1:-1] if rel.parts[0] == "data" else rel.parts[:-1]
        if path.is_file() and not path.is_symlink() and path.stem.isidentifier() and all(
            part.isidentifier() and part not in LOCAL_DIRS for part in dirs
        ):
            files.add(f"h3x/{rel.as_posix()}")
    return files


def check_members(
    label: str,
    members: Iterable[tuple[str, bool, bool]],
    required: set[str],
    optional: Set[str] = frozenset(),
) -> None:
    allowed = required | optional
    dirs = {str(parent) for path in allowed for parent in PurePosixPath(path).parents} - {"."}
    seen = set()
    files = set()
    for name, is_dir, is_file in members:
        if is_dir:
            name = name.removesuffix("/")
        if name in seen:
            raise ValueError(f"{label} contains duplicate path: {name!r}")
        seen.add(name)
        if is_file and name in allowed:
            files.add(name)
        elif not (is_dir and name in dirs):
            raise ValueError(f"{label} contains unexpected path or member type: {name!r}")
    if missing := required - files:
        raise ValueError(f"{label} is missing required files: {', '.join(sorted(missing))}")


def wheel_members(archive: zipfile.ZipFile) -> Iterator[tuple[str, bool, bool]]:
    for member in archive.infolist():
        kind = stat.S_IFMT(member.external_attr >> 16)
        directory = member.is_dir()
        yield (
            member.orig_filename,
            directory and kind in (0, stat.S_IFDIR),
            not directory and kind in (0, stat.S_IFREG),
        )


def check_metadata(label: str, content: bytes) -> None:
    metadata = BytesParser().parsebytes(content, headersonly=True)
    if metadata["Name"] != "h3x" or metadata["License-Expression"] != "Apache-2.0":
        raise ValueError(f"{label} metadata must declare h3x and Apache-2.0")
    if not LICENSES.issubset(metadata.get_all("License-File", [])):
        raise ValueError(f"{label} metadata must list LICENSE and THIRD_PARTY.md")


def check_dist(dist: Path) -> None:
    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError(f"expected one wheel and one sdist in {dist}; got {wheels!r} and {sdists!r}")
    wheel, sdist = wheels[0], sdists[0]
    root = sdist.name.removesuffix(".tar.gz")
    if not root.startswith("h3x-") or not wheel.name.startswith(f"{root}-"):
        raise ValueError(f"distribution names do not match: {wheel.name}, {sdist.name}")

    package = package_sources()
    info = f"{root}.dist-info"
    metadata = f"{info}/METADATA"
    with zipfile.ZipFile(wheel) as archive:
        check_members(
            "wheel", wheel_members(archive),
            package | {metadata, f"{info}/WHEEL", f"{info}/RECORD", f"{info}/entry_points.txt"}
            | {f"{info}/licenses/{name}" for name in LICENSES},
            {f"{info}/top_level.txt"},
        )
        check_metadata("wheel", archive.read(metadata))
        entry_points = ConfigParser()
        entry_points.read_string(archive.read(f"{info}/entry_points.txt").decode("utf-8"))
        if entry_points.sections() != ["console_scripts"] or dict(entry_points["console_scripts"]) != {
            "h3x": "h3x.cli:main"
        }:
            raise ValueError("wheel must expose exactly one console command, h3x")

    source = LICENSES | {
        "README.md", "CHANGELOG.md", "pyproject.toml", "MANIFEST.in", "PKG-INFO",
        "setup.cfg", "tools/ci_cpu.py", "tools/check_dist.py",
    }
    source.update(f"src/{path}" for path in package)
    source.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("*.py"))
    source.update(path.relative_to(ROOT).as_posix() for path in (ROOT / "manifests").glob("*.example.toml"))
    generated = {f"src/h3x.egg-info/{name}" for name in EGG_INFO_MEMBERS}
    with tarfile.open(sdist, "r:gz") as archive:
        check_members(
            "sdist", ((member.name, member.isdir(), member.isfile()) for member in archive),
            {f"{root}/{path}" for path in source},
            {f"{root}/{path}" for path in generated},
        )
        with archive.extractfile(f"{root}/PKG-INFO") as metadata_file:
            check_metadata("sdist", metadata_file.read())

    print(f"distribution contents OK: {wheel.name}, {sdist.name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path, help="directory containing the wheel and sdist")
    args = parser.parse_args()
    try:
        check_dist(args.dist_dir.expanduser().resolve())
    except (OSError, ValueError, EOFError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"check_dist: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
