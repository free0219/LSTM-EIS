import re
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_ROOT_FILES = {
    ".gitignore",
    "DATA_PRIVACY.md",
    "README.md",
    "requirements.txt",
}
ALLOWED_CODE_FILES = {
    "eis_training/dataset.py",
    "tools/codex_run_dataset.py",
    "tools/generate_synthetic_eis.py",
    "tools/prepare_518_eis_manifest.py",
    "tools/privacy_check.py",
    "tools/run_dataset.cmd",
}
SYNTHETIC_ROOT = Path("examples/synthetic_data")
FORBIDDEN_SUFFIXES = {".bin", ".npz", ".png", ".h5", ".keras", ".ckpt", ".log"}
SENSITIVE_PATTERNS = {
    "private key": re.compile(r"BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY"),
    "GitHub token": re.compile(r"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]+"),
    "Windows user path": re.compile(r"[A-Za-z]:\\Users\\[^\\\s]+", re.IGNORECASE),
    "local drive path": re.compile(r"[A-Za-z]:\\(?:python|study|work)\\", re.IGNORECASE),
    "email address": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
}


def publish_files() -> list[Path]:
    files = [PROJECT_ROOT / path for path in sorted(ALLOWED_ROOT_FILES | ALLOWED_CODE_FILES)]
    files.extend(sorted((PROJECT_ROOT / SYNTHETIC_ROOT).rglob("*")))
    return [path for path in files if path.is_file()]


def main() -> int:
    errors = []
    files = publish_files()
    allowed_csv_root = (PROJECT_ROOT / SYNTHETIC_ROOT).resolve()

    for path in files:
        relative = path.relative_to(PROJECT_ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden artifact type: {relative}")
            continue
        if path.suffix.lower() == ".csv" and allowed_csv_root not in path.resolve().parents:
            errors.append(f"CSV outside synthetic example: {relative}")
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-text publish file: {relative}")
            continue

        for label, pattern in SENSITIVE_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{label} found in {relative}")

    expected = len(ALLOWED_ROOT_FILES) + len(ALLOWED_CODE_FILES)
    if len(files) <= expected:
        errors.append("synthetic example files are missing")

    if errors:
        print("Privacy check failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"Privacy check passed for {len(files)} publish files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
