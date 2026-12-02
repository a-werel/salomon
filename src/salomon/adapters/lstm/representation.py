"""Joern AST records and the token encoding shared by training and inference."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PAD = "<PAD>"
UNK = "<UNK>"
REPRESENTATION = "joern-ast-preorder-vars-v2"


def export_sequences(input_path: Path, timeout: int = 600) -> list[dict]:
    """Run Joern and return one AST token record per function."""
    if not input_path.exists():
        raise ValueError(f"Source path does not exist: {input_path}")
    script = Path(__file__).with_name("export_sequences.sc")
    with tempfile.TemporaryDirectory(prefix="salomon-ast-") as directory:
        work = Path(directory)
        output = work / "sequences.json"
        subprocess.run(
            [
                "joern",
                "--script",
                str(script),
                "--param",
                f"inputPath={input_path.resolve()}",
                "--param",
                f"outputPath={output}",
            ],
            cwd=work,
            stdout=sys.stderr,
            stderr=sys.stderr,
            check=True,
            timeout=timeout,
        )
        return json.loads(output.read_text(encoding="utf-8"))


def validate_record(record: dict) -> None:
    """Check that the record matches the model's AST input format."""
    if not isinstance(record, dict):
        raise TypeError("Each AST record must be an object.")
    tokens = record.get("tokens")
    if not isinstance(tokens, list) or not tokens or any(not isinstance(token, str) for token in tokens):
        raise ValueError("Each function must have a nonempty list of string tokens.")
    if not isinstance(record.get("source"), str) or not isinstance(record.get("function"), str):
        raise TypeError("Each function must have source and function names.")
    if record.get("representation") != REPRESENTATION:
        raise ValueError("AST representation is missing or outdated; export sequences again with the current image.")


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_length: int) -> list[int]:
    """Truncate a token sequence and map out-of-vocabulary tokens to UNK."""
    unknown = vocab[UNK]
    return [vocab.get(token, unknown) for token in tokens[:max_length]]
