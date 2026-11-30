"""Command-line entry points for inventory, preflight and adapter training."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tomllib
from typing import Any


_CONFIG_PATHS = ("checkpoint_path", "manifest_path", "output_dir", "resume_from")


def _load_config(path: Path) -> dict[str, Any]:
    path = path.expanduser().resolve()
    with path.open("rb") as source:
        config = tomllib.load(source)
    for key in _CONFIG_PATHS:
        if key not in config:
            continue
        value = config[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must be a nonempty path string")
        config[key] = str((path.parent / Path(value).expanduser()).resolve())
    return config


def _inspect(args: argparse.Namespace) -> None:
    from .io.base import Checkpoint

    if args.online_convrot_group_size is not None and not args.online_convrot:
        raise ValueError("--online-convrot-group-size requires --online-convrot")
    checkpoint = Checkpoint(
        args.checkpoint.expanduser().resolve(),
        online_convrot=args.online_convrot,
        group_size=256 if args.online_convrot_group_size is None else args.online_convrot_group_size,
    )
    shapes = checkpoint.shapes
    groups = checkpoint.groups
    tensor_nbytes = checkpoint.tensor_nbytes
    on_disk_sizes = checkpoint.on_disk_tensor_nbytes
    block_tensor_bytes = {
        f"blocks.{index}": sum(
            nbytes
            for name, nbytes in tensor_nbytes.items()
            if name.startswith(f"blocks.{index}.")
        )
        for index in checkpoint.block_indices
    }
    inventory = {
        "path": str(checkpoint.path),
        "metadata": checkpoint.metadata,
        "tensor_count": len(shapes),
        "total_tensor_bytes": sum(tensor_nbytes.values()),
        "total_on_disk_tensor_bytes": sum(on_disk_sizes.values()),
        "online_convrot": checkpoint.online_convrot,
        "block_count": len(checkpoint.block_indices),
        "block_indices": checkpoint.block_indices,
        "block_tensor_bytes": block_tensor_bytes,
        "convrot_module_count": len(groups),
    }
    if args.tensors:
        inventory.update(
            shapes=shapes, convrot_groups=groups, tensor_nbytes=tensor_nbytes,
            on_disk_tensor_nbytes=on_disk_sizes,
        )
    print(json.dumps(inventory, indent=2, sort_keys=True))


def _resume_config(config: dict[str, Any], state: Path | None) -> None:
    if state is not None:
        config["resume_from"] = str(state.expanduser().resolve())
    elif "resume_from" not in config:
        if "output_dir" not in config:
            raise ValueError("missing config key: output_dir")
        config["resume_from"] = str(Path(config["output_dir"]) / "resume.npz")


def _reject_export_destination(output: Path) -> None:
    from .io.resume import pending_resume_path, previous_resume_path
    from .train.run_directory import LOCK_NAME

    latest = Path("resume.npz")
    reserved = {
        LOCK_NAME,
        latest.name,
        previous_resume_path(latest).name,
        pending_resume_path(latest).name,
    }
    reserved = {name.casefold() for name in reserved}
    if output.name.casefold() in reserved:
        raise ValueError(
            f"export output must not overwrite the run lock or a tracked snapshot generation: {output}"
        )


def _export_run_root(output: Path, run_dir: Path) -> Path | None:
    from .train.run_directory import LOCK_NAME

    if output == run_dir:
        return run_dir
    for ancestor in output.parents:
        if ancestor == run_dir or (ancestor / LOCK_NAME).exists():
            return ancestor
    return None


def _doctor(args: argparse.Namespace) -> int:
    from .doctor import config_error_report, diagnose

    try:
        config = _load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        report = config_error_report(exc, args.config)
    else:
        report = diagnose(config, config_path=args.config)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


def _run(args: argparse.Namespace) -> int | None:
    from .train.trainer import Trainer, TrainingInterrupted

    config = _load_config(args.config)
    if args.command == "resume":
        _resume_config(config, args.state)
    trainer = Trainer(config)
    try:
        state = trainer.run()
    except TrainingInterrupted as exc:
        print(f"h3x {args.command}: {exc}", file=sys.stderr, flush=True)
        return 128 + exc.signum
    print(json.dumps({
        "output_dir": str(trainer.output_dir),
        "update_step": state.update_step,
        "epoch": state.epoch,
        "position": state.position,
        "micro_step": state.micro_step,
        "last_metrics": trainer.last_metrics,
    }, indent=2))


def _export(args: argparse.Namespace) -> None:
    from .train.export import export_adapters
    from .train.run_directory import RunDirectory
    from .train.trainer import Trainer

    config = _load_config(args.config)
    _resume_config(config, args.state)
    output = args.output.expanduser().resolve()
    _reject_export_destination(output)
    inputs = {args.config.expanduser().resolve()}
    inputs.update(Path(config[key]).resolve() for key in ("checkpoint_path", "manifest_path", "resume_from") if key in config)
    if output in inputs:
        raise ValueError("export output must not overwrite a config, checkpoint, manifest, or resume input")
    # Construction may take its own lock when resume_from lives in output_dir;
    # acquire the export lock only after it has returned.
    trainer = Trainer(config)
    state = trainer.state
    run_root = _export_run_root(output, Path(config["output_dir"]).expanduser().resolve())
    lock = RunDirectory(run_root) if run_root is not None else nullcontext()
    with lock:
        export_adapters(output, state, metadata=trainer._export_metadata())
    print(f"Exported update {state.update_step} to {output}")


def _cache(args: argparse.Namespace) -> None:
    from .data.cache_dataset import cache_dataset

    print(cache_dataset(args.config))


def _generate(args: argparse.Namespace) -> None:
    from .generate import generate

    options = vars(args).copy()
    del options["handler"], options["command"]
    generate(**options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    inspect = commands.add_parser("inspect", help="inventory a supported FL2VA checkpoint")
    inspect.add_argument("checkpoint", type=Path)
    inspect.add_argument("--tensors", action="store_true", help="include canonical tensor shapes and ConvRot groups")
    inspect.add_argument(
        "--online-convrot", action="store_true",
        help="show the effective ConvRot inventory for a dense checkpoint without quantizing it",
    )
    inspect.add_argument(
        "--online-convrot-group-size", type=int, metavar="N",
        help="group size for --online-convrot (a power of four, default: 256)",
    )
    inspect.set_defaults(handler=_inspect)

    doctor = commands.add_parser("doctor", help="read-only preflight of a TOML training config")
    doctor.add_argument("config", type=Path)
    doctor.set_defaults(handler=_doctor)

    cache = commands.add_parser("cache", help="encode T2VA clips and captions into a training manifest")
    cache.add_argument("config", type=Path)
    cache.set_defaults(handler=_cache)

    generate = commands.add_parser("generate", help="generate prompt-only video and stereo audio")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("output", type=Path)
    generate.add_argument("--prompt", required=True)
    for part in ("text-encoder", "tokenizer", "video-vae", "audio-vae"):
        generate.add_argument(f"--{part}", required=True, type=Path)
    for field in ("width", "height", "frames"):
        generate.add_argument(f"--{field}", required=True, type=int)
    generate.add_argument("--steps", type=int, default=51, help="sigma points including the terminal zero (default: 51)")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--device", default="gpu:0")
    generate.add_argument("--online-convrot", action="store_true")
    generate.add_argument("--online-convrot-group-size", type=int, metavar="N",
                          help="group size for --online-convrot (a power of four, default: 256)")
    generate.add_argument("--native-int8", action="store_true",
                          help="use the optional reference CUDA inference arithmetic profile")
    generate.add_argument("--adapter", type=Path)
    generate.add_argument("--multiplier", type=float, default=1.0)
    generate.add_argument("--raw-video-vae", action="store_true", help="skip video VAE patch-boundary filtering")
    generate.add_argument("--resident-blocks", type=int, default=0)
    generate.add_argument(
        "--fp32-time-embedding", action=argparse.BooleanOptionalAction, default=None,
        help="override timestep MLP precision (default: keep FP32 time weights on dense checkpoints)",
    )
    generate.add_argument(
        "--model-dtype-residual", action="store_true",
        help="store the packed transformer residual stream in model dtype",
    )
    generate.add_argument(
        "--reference-output-head", action="store_true",
        help="round final modulation in model dtype and evaluate output projections in FP32",
    )
    generate.add_argument(
        "--reference-head-library", type=Path,
        help="use a compiled cuBLASLt FP32 projection library with --reference-output-head",
    )
    generate.add_argument(
        "--reference-attention-library", type=Path,
        help="use a compatible CUDA FlashAttention library for unmasked BF16 attention",
    )
    generate.add_argument(
        "--reference-lora-merge-map", type=Path,
        help="merge a dense LoRA using explicit reference CUDA patch dtypes from a JSON map",
    )
    generate.add_argument(
        "--reference-patch-projections", action="store_true",
        help="evaluate audio and video patch projections in FP32 before casting to model dtype",
    )
    generate.add_argument(
        "--reference-block-modulation", action="store_true",
        help="round normalization, scale and product in the residual dtype before adding the shift",
    )
    generate.add_argument(
        "--reference-rotary", action="store_true",
        help="round Q/K and rotary coefficients in model dtype before evaluating rotation in FP32",
    )
    generate.add_argument(
        "--reference-schedule", action="store_true",
        help="use the reference Euler sigma grid and model timestep conversion",
    )
    generate.set_defaults(handler=_generate)

    train = commands.add_parser("train", help="train from a TOML config")
    train.add_argument("config", type=Path)
    train.set_defaults(handler=_run)

    resume = commands.add_parser("resume", help="continue training from a snapshot")
    resume.add_argument("config", type=Path)
    resume.set_defaults(handler=_run)

    export = commands.add_parser("export", help="export adapters from a snapshot without training")
    export.add_argument("config", type=Path)
    export.add_argument("output", type=Path, help="destination .safetensors file")
    export.set_defaults(handler=_export)

    for command in (resume, export):
        command.add_argument(
            "--state", type=Path,
            help="override the snapshot path (default: resume_from or output_dir/resume.npz)",
        )

    args = parser.parse_args(argv)
    try:
        status = args.handler(args)
    except (OSError, ValueError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f"h3x {args.command}: {exc}\n")
    return 0 if status is None else status


if __name__ == "__main__":
    raise SystemExit(main())
