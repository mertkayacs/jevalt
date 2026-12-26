from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_project_version() -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["project"]["version"]


def _extract_readme_bibtex_version() -> str:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bibtex_match = re.search(r"```bibtex\s*\n(.*?)```", readme_text, re.DOTALL)
    assert bibtex_match is not None, "Missing ```bibtex block in README.md"
    version_match = re.search(
        r"^\s*version\s*=\s*\{([^}]+)\}",
        bibtex_match.group(1),
        re.MULTILINE,
    )
    assert version_match is not None, "Missing version field in README.md BibTeX block"
    return version_match.group(1).strip()


def _extract_citation_cff_version() -> str:
    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version_match = re.search(
        r"^version:\s*['\"]?([^'\"\s#]+)['\"]?",
        citation_text,
        re.MULTILINE,
    )
    assert version_match is not None, "Missing version field in CITATION.cff"
    return version_match.group(1).strip()


def test_citation_versions_match_project_version() -> None:
    project_version = _extract_project_version()
    readme_version = _extract_readme_bibtex_version()
    citation_cff_version = _extract_citation_cff_version()

    assert readme_version == project_version
    assert citation_cff_version == project_version


def test_release_updates_readme_citation_version() -> None:
    config = json.loads((REPO_ROOT / "release-please-config.json").read_text(encoding="utf-8"))
    extra_files = config["packages"]["."]["extra-files"]
    assert {"type": "generic", "path": "README.md"} in extra_files

    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"version\s*=.*x-release-please-version", readme_text)
