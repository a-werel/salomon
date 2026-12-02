"""Container CLI: source code -> Joern AST -> checkpoint -> JSON."""

import argparse
import json
import subprocess
from pathlib import Path

import torch

from .checkpoint import create_demo_checkpoint
from .inference import predict_records
from .representation import export_sequences

__all__ = ["export_sequences", "predict_records"]

DEFAULT_CHECKPOINT = Path("/app/checkpoints/model.pt")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initialize = commands.add_parser("init-demo", help="Create explicitly untrained random weights.")
    initialize.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    initialize.add_argument("--seed", type=int, default=42)
    for name in ("predict", "predict-sequences"):
        command = commands.add_parser(name)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
        if name == "predict":
            command.add_argument("--timeout", type=positive_int, default=600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.command == "init-demo":
            create_demo_checkpoint(args.output, args.seed)
            print(json.dumps({"checkpoint": str(args.output), "model_status": "untrained"}))
            return
        records = (
            export_sequences(args.input, args.timeout)
            if args.command == "predict"
            else json.loads(args.input.read_text(encoding="utf-8"))
        )
        print(json.dumps(predict_records(records, args.checkpoint)))
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"LSTM inference failed: {error}\n")


if __name__ == "__main__":
    main()
