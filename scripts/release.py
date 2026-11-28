"""
Prepare immutable public PyPI artifacts and verify registry bytes without exposing credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from bouncemarket import env
from packaging.version import Version

_LOGGER = logging.getLogger(__name__)
_NAME = "bouncemarket-research"


def verify_tag(tag: str, repository: str, revision: str) -> str:
    """
    Require GitHub to recognize a signed annotated tag bound to the exact build commit.

    Args:
        tag (str): Explicit v-prefixed PEP 440 version.
        repository (str): Authoritative GITHUB_REPOSITORY value.
        revision (str): Authoritative immutable GITHUB_SHA value.

    Returns:
        str: Canonical package version selected by the signed tag.

    Raises:
        ValueError: If the tag, signature, repository or revision binding is invalid.
    """
    if not tag.startswith("v") or not repository or not revision:
        raise ValueError("Release requires a v-prefixed version, repository and immutable source revision")
    version = str(Version(tag[1:]))
    if tag != "v" + version:
        raise ValueError("Release tag must contain the canonical PEP 440 version")
    reference = json.loads(
        subprocess.run(
            ["gh", "api", f"repos/{repository}/git/ref/tags/{tag}"], check=True, capture_output=True, text=True, timeout=30
        ).stdout
    )
    if reference["object"]["type"] != "tag":
        raise ValueError("Release requires an annotated signed tag")
    signed = json.loads(
        subprocess.run(
            ["gh", "api", f"repos/{repository}/git/tags/{reference['object']['sha']}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    )
    if signed["object"]["type"] != "commit" or signed["object"]["sha"] != revision or signed["verification"]["verified"] is not True:
        raise ValueError("Release tag is not verified for this immutable source commit")
    _LOGGER.info("Verified signed release tag %s and its source binding", tag)
    return version


def artifact_manifest(directory: Path, version: str, revision: str) -> dict[str, object]:
    """
    Bind the exact wheel and source archive selected for this package release.

    Args:
        directory (Path): Owned distribution directory containing only this build's package files.
        version (str): Canonical tag-derived package version.
        revision (str): Immutable source commit.

    Returns:
        dict[str, object]: Registry identity, source and exact distribution SHA-256 values.

    Raises:
        ValueError: If the complete intended wheel/source pair is absent or ambiguously named.
    """
    paths = sorted(path for path in directory.iterdir() if path.name.endswith((".whl", ".tar.gz")))
    if (
        len(paths) != 2
        or sum(path.suffix == ".whl" for path in paths) != 1
        or any(
            path.is_symlink()
            or not (
                path.name.startswith(f"bouncemarket_research-{version}-")
                if path.suffix == ".whl"
                else path.name == f"bouncemarket_research-{version}.tar.gz"
            )
            for path in paths
        )
    ):
        raise ValueError("Release requires exactly its tag-versioned wheel and source archive")
    return {
        "name": _NAME,
        "version": version,
        "source_revision": revision,
        "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }


def verify_registry(manifest: dict[str, object], *, require_complete: bool = False, client: httpx.Client | None = None) -> None:
    """
    Reject mismatched or yanked existing files and optionally verify every published download.

    Args:
        manifest (dict[str, object]): Locally reviewed artifact identities and hashes.
        require_complete (bool): Require registry completeness and verify downloaded bytes after upload.
        client (httpx.Client | None): Caller-owned test transport; None owns a bounded public HTTP client.

    Returns:
        None: Confirms permissible retry state or the full published artifact pair.

    Raises:
        ValueError: If registry identity, files, hashes or completeness do not match.
    """
    expected = manifest["files"]
    if manifest["name"] != _NAME or not isinstance(expected, dict) or len(expected) != 2:
        raise ValueError("Registry verification requires this package's exact artifact pair")
    owned = client is None
    active = client or httpx.Client(timeout=30, follow_redirects=False, trust_env=False)
    try:
        for attempt in range(5 if require_complete else 1):
            response = active.get(f"https://pypi.org/pypi/{_NAME}/{manifest['version']}/json")
            if response.status_code == 404:
                remote = []
            else:
                response.raise_for_status()
                remote = response.json()["urls"]
            observed = {}
            for item in remote:
                filename = item["filename"]
                if item.get("yanked") or filename not in expected or item["digests"]["sha256"] != expected[filename]:
                    raise ValueError("Existing PyPI artifacts differ from the tested immutable release")
                observed[filename] = item
            if not require_complete:
                _LOGGER.info("Validated %d identical existing registry files for a safe partial-upload retry", len(observed))
                return
            if set(observed) == set(expected):
                for filename, item in observed.items():
                    origin = urlsplit(item["url"])
                    if origin.scheme != "https" or origin.hostname != "files.pythonhosted.org":
                        raise ValueError("Registry download must use the official HTTPS artifact host")
                    with active.stream("GET", item["url"]) as download:
                        download.raise_for_status()
                        digest, size = hashlib.sha256(), 0
                        for chunk in download.iter_bytes():
                            size += len(chunk)
                            if size > 64 * 1024 * 1024:
                                raise ValueError("Published artifact exceeds the bounded download contract")
                            digest.update(chunk)
                    if digest.hexdigest() != expected[filename]:
                        raise ValueError("Downloaded PyPI bytes differ from the tested release")
                _LOGGER.info("Verified both published PyPI distributions against the tested bytes")
                return
            if attempt < 4:
                _LOGGER.info("Waiting for complete PyPI metadata propagation, attempt %d of 5", attempt + 1)
                time.sleep(2**attempt)
        raise ValueError("The complete intended release is absent from PyPI")
    finally:
        if owned:
            active.close()


def verify_install(directory: Path, version: str) -> None:
    """
    Install the exact wheel outside the checkout and verify its owned CPU CLI with reused locked dependencies.

    Args:
        directory (Path): Exact release distributions, already checked against their manifest.
        version (str): Expected tag-derived package version.

    Returns:
        None: Runs the independent package ownership/version check and bounded CPU study.
    """
    wheel = next(directory.glob("*.whl")).resolve()
    smoke = Path(__file__).with_name("package_smoke.py").resolve()
    with tempfile.TemporaryDirectory(prefix="bouncemarket-release-") as temporary:
        target = Path(temporary) / "installed"
        _LOGGER.info("Installing the tested wheel outside the source checkout")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", "--no-compile", "--target", str(target), str(wheel)],
            check=True,
            cwd=temporary,
        )
        subprocess.run([sys.executable, str(smoke), "--target", str(target), "--version", version], check=True, cwd=temporary)


def main() -> int:
    """
    Prepare a signed-tag build or verify the exact release in the public registry.

    Returns:
        int: Zero after the requested operation succeeds; failures propagate to CI.

    Raises:
        ValueError: If downloaded release inputs do not match their immutable manifest.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("operation", choices=("prepare", "preflight", "verify", "smoke"))
    parser.add_argument("--directory", type=Path, default=Path("build/release/packages"))
    parser.add_argument("--version", help="explicit expected package version for a local smoke operation")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting %s release operation", arguments.operation)
    if arguments.operation == "smoke":
        if not arguments.version:
            raise ValueError("A local package smoke check requires its explicit expected --version")
        verify_install(arguments.directory, arguments.version)
        return 0
    manifest_path = arguments.directory.parent / "release-manifest.json"
    if arguments.operation == "prepare":
        revision = env.get("GITHUB_SHA", "")
        version = verify_tag(env.get("GITHUB_REF_NAME", ""), env.get("GITHUB_REPOSITORY", ""), revision)
        source_epoch = subprocess.run(
            ["git", "show", "-s", "--format=%ct", revision], check=True, capture_output=True, text=True, timeout=30
        ).stdout.strip()
        child = dict(env, SOURCE_DATE_EPOCH=source_epoch)
        subprocess.run(["poetry", "version", version], check=True)
        subprocess.run(["poetry", "build", "--clean", "--output", str(arguments.directory)], check=True, env=child)
        paths = sorted(str(path) for path in arguments.directory.iterdir() if path.name.endswith((".whl", ".tar.gz")))
        subprocess.run(["poetry", "run", "twine", "check", "--strict", *paths], check=True)
        manifest = artifact_manifest(arguments.directory, version, revision)
        verify_install(arguments.directory, version)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_registry(manifest, require_complete=arguments.operation == "verify")
        if arguments.operation == "verify":
            version = str(manifest["version"])
            if artifact_manifest(arguments.directory, version, str(manifest["source_revision"])) != manifest:
                raise ValueError("Downloaded release inputs differ from their manifest")
            verify_install(arguments.directory, version)
    _LOGGER.info("Completed %s release operation", arguments.operation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
