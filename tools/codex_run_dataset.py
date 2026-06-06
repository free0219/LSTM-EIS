import argparse
import ast
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "eis_training" / "dataset.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "codex_run_outputs"


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return f"<external>/{path.name}"


def configure_console() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("MPLBACKEND", "Agg")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def parse_override(raw: str) -> tuple[str, object]:
    if "=" not in raw:
        raise ValueError(f"Override must look like NAME=VALUE, got: {raw}")
    name, value = raw.split("=", 1)
    name = name.strip()
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name):
        raise ValueError(f"Override name must be an uppercase constant, got: {name}")
    try:
        parsed = ast.literal_eval(value)
    except Exception:
        parsed = value
    return name, parsed


def replace_constant(source: str, name: str, value: object) -> str:
    pattern = re.compile(rf"^{re.escape(name)}\s*=.*$", re.MULTILINE)
    if isinstance(value, str):
        literal = json.dumps(value, ensure_ascii=False)
    else:
        literal = repr(value)
    replacement = f"{name} = {literal}"
    new_source, count = pattern.subn(lambda _: replacement, source, count=1)
    if count != 1:
        raise ValueError(f"Could not find a top-level assignment for {name}")
    return new_source


def make_output_dir(output_dir: Optional[str], run_name: Optional[str]) -> Path:
    if output_dir:
        path = Path(output_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
    else:
        stamp = run_name or datetime.now().strftime("dataset_%Y%m%d_%H%M%S")
        path = DEFAULT_OUTPUT_ROOT / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def main() -> None:
    configure_console()

    parser = argparse.ArgumentParser(
        description="Run eis_training/dataset.py without editing the source file."
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Path to dataset.py")
    parser.add_argument("--output-dir", default=None, help="Directory for figures and arrays")
    parser.add_argument("--run-name", default=None, help="Name under codex_run_outputs when output-dir is omitted")
    parser.add_argument("--no-save", action="store_true", help="Run training and metrics without writing result files")
    parser.add_argument("--base-dir", default=None, help="Temporary BASE_DIR override")
    parser.add_argument("--manifest-path", default=None, help="Temporary MANIFEST_PATH override")
    parser.add_argument("--test-sample", default=None, help="Temporary TEST_SAMPLE override, for example sample1")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Temporary constant override, for example --override ROLLOUT_K=5",
    )
    args = parser.parse_args()

    src_path = Path(args.source)
    if not src_path.is_absolute():
        src_path = PROJECT_ROOT / src_path
    src_path = src_path.resolve()

    output_dir = DEFAULT_OUTPUT_ROOT.resolve() if args.no_save else make_output_dir(args.output_dir, args.run_name)
    source = src_path.read_text(encoding="utf-8")

    replacements: dict[str, object] = {"FIGURE_DIR": str(output_dir)}
    if args.no_save:
        replacements["SAVE_OUTPUTS"] = False
    if args.base_dir:
        replacements["BASE_DIR"] = args.base_dir
    if args.manifest_path:
        replacements["MANIFEST_PATH"] = args.manifest_path
    if args.test_sample:
        replacements["TEST_SAMPLE"] = args.test_sample
    for raw in args.override:
        name, value = parse_override(raw)
        replacements[name] = value

    for name, value in replacements.items():
        source = replace_constant(source, name, value)

    if not args.no_save:
        config_path = output_dir / "_codex_run_config.json"
        config_path.write_text(
            json.dumps(
                {
                    "source": display_path(src_path),
                    "output_dir": display_path(output_dir),
                    "overrides": {
                        key: display_path(Path(value))
                        if key in {"BASE_DIR", "MANIFEST_PATH", "FIGURE_DIR"} and isinstance(value, str)
                        else value
                        for key, value in replacements.items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"Running: {display_path(src_path)}")
    print(f"Output:  {display_path(output_dir)}")
    globals_dict = {
        "__file__": str(src_path),
        "__name__": "__main__",
    }
    exec(compile(source, str(src_path), "exec"), globals_dict)


if __name__ == "__main__":
    main()
