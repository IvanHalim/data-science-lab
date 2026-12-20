"""Verify historical and current evidence and package an explicit allowlist offline."""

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


# Historical manifests pin both the original outputs and the source digests at that release.
HISTORICAL = {
    "demo": "d8a7ab9f00118c2cbc2b1e6cd08f4514f9150c56ae8be95f3e3f865205d4b74a",
    "study": "6e0dd927606256d58522e4b82e8a547121a3e8a1ee1a74155333c2e2a9f39d34",
    "retail": "fdaed6ff7c63f6ce6274ed918d51073328801fec9b49323940410f80a634763f",
}
PANELS = {
    "activity": ("exposed", "https://doi.org/10.24432/C5CG6D", "CC BY 4.0"),
    "external": ("external", "https://doi.org/10.5281/zenodo.19680571", "CC0 1.0"),
}
ACTIVITY_FILES = {
    "config.json",
    "data_audit.json",
    "report.html",
    *(
        name + ".csv"
        for name in (
            "bounds",
            "components",
            "corrections",
            "diagnosis",
            "distributions",
            "fits",
            "interval_metrics",
            "paired",
            "point_components",
            "pooled",
            "predictions",
            "reliability",
            "rolling_bounds",
            "rolling_components",
            "rolling_corrections",
            "rolling_distributions",
            "rolling_interval_metrics",
            "rolling_reliability",
            "scores",
            "selections",
            "series_models",
            "slices",
            "splits",
            "trials",
        )
    ),
}


def _check_activity(report, record):
    evidence, doi, license_name = PANELS[report.name]
    contract = record["contract"]
    audit_path = report / "data_audit.json"
    audit = json.loads(audit_path.read_text())
    retrieval = audit["retrieval"]
    if (
        record["package_version"] != PROJECT["version"]
        or record["status"] != "complete"
        or record["experiment"] != "activity"
        or contract["evidence"] != evidence
        or contract["protocol_sha256"] != digest(ROOT / "docs/ACTIVITY_PROTOCOL.md")
        or record["retrieval"] != retrieval
        or retrieval["license"] != license_name
        or retrieval["doi"] != doi
        or contract["source_hash"] != retrieval["archive_sha256"]
        or record["input_sha256"]["data_audit.json"] != digest(audit_path)
        or record["input_sha256"]["daily.csv"] != audit["daily_sha256"]
        or set(record["output_sha256"]) != ACTIVITY_FILES
        or set(record["code_sha256"])
        != {p.name for p in (ROOT / "src/data_science_lab").glob("*.py")}
        or json.loads((report / "config.json").read_text())
        != json.loads((ROOT / "configs/activity_full.json").read_text())
    ):
        raise ValueError(f"Check activity protocol and provenance in {report}")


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
            "configs/retail_quick.json",
            "configs/retail_full.json",
            "configs/activity_quick.json",
            "configs/activity_full.json",
            "reports/retail/findings.md",
            "reports/activity/findings.md",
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
    if [path.name[:2] for path in notebooks] != [f"{i:02}" for i in range(16)]:
        raise ValueError("Expected walkthroughs 00 through 15")
    for index, path in enumerate(notebooks):
        cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
        outputs = [o for c in cells for o in c["outputs"]]
        if not cells or any(c["execution_count"] is None for c in cells):
            raise ValueError(f"Unexecuted code in {path}")
        marker = "SYNTHETIC DEMO" if index < 12 else "RECORDED UCI"
        if index >= 14:
            marker = "RETROSPECTIVE UCI"
        if marker not in json.dumps(outputs) or any(
            o["output_type"] == "error" or o.get("name") == "stderr" for o in outputs
        ):
            raise ValueError(f"Check provenance and execution of {path}")
    files.extend(notebooks)
    demo = ROOT / "data/demo"
    if json.loads((demo / "dataset_info.json").read_text()).get("kind") != "synthetic":
        raise ValueError("Expected synthetic demonstration data")
    for name in (*HISTORICAL, *PANELS):
        report = ROOT / "reports" / name
        manifest = report / "run_manifest.json"
        record = json.loads(manifest.read_text())
        evidence = [(report, "output_sha256")]
        if name in HISTORICAL:
            if digest(manifest) != HISTORICAL[name]:
                raise ValueError(f"Changed historical evidence in {manifest}")
            if name in ("demo", "study"):
                evidence.append((demo, "input_sha256"))
            elif json.loads((report / "config.json").read_text()) != json.loads(
                (ROOT / "configs/retail_full.json").read_text()
            ):
                raise ValueError("Changed historical retail configuration")
        else:
            _check_activity(report, record)
            evidence.append((ROOT / "src/data_science_lab", "code_sha256"))
        files.append(manifest)
        for source, key in evidence:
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
