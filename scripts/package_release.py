"""Verify synthetic release evidence and package an explicit allowlist, without Git or a network."""

import hashlib
import json
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
BASENAME = "Data_Science_Lab_v" + PROJECT["version"].rsplit(".", 1)[0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_files():
    files = [
        ROOT / name
        for name in (
            ".github/workflows/test.yml",
            ".gitignore",
            ".gitattributes",
            "CHANGELOG.md",
            "LICENSE",
            "README.md",
            "VALIDATION.md",
            "pyproject.toml",
            "MANIFEST.in",
            "requirements-tested.txt",
            "notebooks/README.md",
            "reports/README.md",
            "data/raw/README.md",
            "data/demo/sample_submission.csv",
            "scripts/execute_notebooks.py",
            "scripts/package_release.py",
            "configs/demo.json",
            "configs/rossmann.json",
            "configs/study_quick.json",
            "configs/study_full.json",
        )
    ]
    for pattern in (
        "src/data_science_lab/*.py",
        "tests/test_*.py",
        "tests/conftest.py",
        "docs/*.md",
    ):
        files.extend(ROOT.glob(pattern))
    notebooks = sorted(ROOT.glob("notebooks/[0-9][0-9]_*.ipynb"))
    if [path.name[:2] for path in notebooks] != [f"{i:02}" for i in range(12)]:
        raise ValueError("Expected walkthroughs 00 through 11")
    for path in notebooks:
        cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
        outputs = [o for c in cells for o in c["outputs"]]
        if not cells or any(c["execution_count"] is None for c in cells):
            raise ValueError(f"Unexecuted code in {path}")
        if "SYNTHETIC DEMO" not in json.dumps(outputs) or any(
            o["output_type"] == "error" or o.get("name") == "stderr" for o in outputs
        ):
            raise ValueError(f"Check synthetic provenance and execution of {path}")
    files.extend(notebooks)
    demo = ROOT / "data/demo"
    if json.loads((demo / "dataset_info.json").read_text()).get("kind") != "synthetic":
        raise ValueError("Expected synthetic demonstration data")
    for name in ("study", "demo"):
        report = ROOT / "reports" / name
        manifest = report / "run_manifest.json"
        record = json.loads(manifest.read_text())
        if record["package_version"] != PROJECT["version"] or "SYNTHETIC" not in record["source"]:
            raise ValueError(f"Unexpected version or provenance in {manifest}")
        files.append(manifest)
        for source, key in (
            (demo, "input_sha256"),
            (ROOT / "src/data_science_lab", "code_sha256"),
            (report, "output_sha256"),
        ):
            for filename, expected in record[key].items():
                path = source / filename
                if path.name != filename or path.suffix not in {
                    ".csv",
                    ".json",
                    ".md",
                    ".html",
                    ".png",
                    ".py",
                }:
                    raise ValueError(f"Unexpected evidence file {filename}")
                if digest(path) != expected:
                    raise ValueError(f"Stale evidence: {path}")
                files.append(path)
    return sorted(set(files))


def main():
    files = collect_files()
    if any(p.is_symlink() or p.resolve() != p for p in files):
        raise ValueError("Release files must be local regular files")
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    manifest = ROOT / "PACKAGE_MANIFEST.json"
    manifest.write_text(
        json.dumps(
            dict(project=PROJECT["name"], version=PROJECT["version"], file_sha256=hashes), indent=2
        )
        + "\n"
    )
    archive = ROOT / (BASENAME + ".zip")
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as package:
        for path in [*files, manifest]:
            package.write(path, BASENAME + "/" + path.relative_to(ROOT).as_posix())
    with ZipFile(archive) as package:
        if package.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
        for file, expected in hashes.items():
            if hashlib.sha256(package.read(BASENAME + "/" + file)).hexdigest() != expected:
                raise ValueError(f"Archive hash mismatch: {file}")
    print(f"{archive.name}: {len(files)} verified files plus manifest. SHA-256 {digest(archive)}")


if __name__ == "__main__":
    main()
