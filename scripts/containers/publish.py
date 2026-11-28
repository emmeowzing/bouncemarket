"""
Publish only same-run accepted Docker configs to the dedicated development registry package.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

from bouncemarket import env

from scripts.containers.check import run

_LOGGER = logging.getLogger(__name__)


def publish(root: Path, repository: str, revision: str) -> dict[str, str]:
    """
    Verify accepted image configs, push native variants and assemble the two pullable manifests.

    Args:
        root (Path): Downloaded same-run architecture artifact directories.
        repository (str): Authoritative GitHub owner/repository used for one development package.
        revision (str): Immutable source commit that passed all prerequisite jobs.

    Returns:
        dict[str, str]: Exact production and development manifest references by digest.

    Raises:
        ValueError: If source, architecture or loaded config ownership differs from its acceptance receipt.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Container publication requires the authoritative repository and immutable source")
    image = "ghcr.io/" + repository.lower() + "-dev"
    prefixes = {"production": "sha-", "development": "development-"}
    for architecture in ("amd64", "arm64"):
        candidates = list(root.glob(f"container-images-{revision}-{architecture}-*"))
        if not candidates or any(path.is_symlink() or not path.name.rsplit("-", 1)[1].isdigit() for path in candidates):
            raise ValueError("Accepted container producer receipt is missing or has an invalid attempt identity")
        # Failed-job retries can reuse a successful earlier producer from the same workflow/source without overwriting its bytes.
        directory = max(candidates, key=lambda path: int(path.name.rsplit("-", 1)[1]))
        receipt = json.loads((directory / "receipt.json").read_bytes())
        if receipt["source_revision"] != revision or receipt["architecture"] != architecture:
            raise ValueError("Container acceptance receipt belongs to another source or architecture")
        _LOGGER.info("Loading the accepted %s image pair", architecture)
        run(["docker", "image", "load", "--input", str(directory / "images.tar.gz")], timeout=300)
        for target, prefix in prefixes.items():
            local = "bouncemarket:" + target
            actual = run(["docker", "image", "inspect", "--format", "{{.Id}}", local]).strip()
            if actual != receipt[target + "_id"]:
                raise ValueError("Loaded image config differs from the accepted producer")
            selected = f"{image}:{prefix}{revision}-{architecture}"
            run(["docker", "image", "tag", local, selected])
            run(["docker", "image", "push", selected], timeout=600)
    results: dict[str, str] = {}
    for target, prefix in prefixes.items():
        reference = f"{image}:{prefix}{revision}"
        run(["docker", "buildx", "imagetools", "create", "--tag", reference, reference + "-amd64", reference + "-arm64"])
        digest = run(["docker", "buildx", "imagetools", "inspect", reference, "--format", "{{.Manifest.Digest}}"]).strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError("Published manifest did not return an immutable digest")
        results[target] = image + "@" + digest
        alias = "edge" if target == "production" else "development"
        run(["docker", "buildx", "imagetools", "create", "--tag", image + ":" + alias, results[target]])
        _LOGGER.info("Published %s manifest %s", target, results[target])
    return results


def main() -> int:
    """
    Publish accepted development images using the platform-provided repository and source once.

    Returns:
        int: Zero after both immutable manifests and convenience tags are retained in the workflow summary.

    Raises:
        ValueError: If the platform event does not authorize repository branch publication.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/container-images"))
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting accepted development-image publication")
    if env.get("GITHUB_EVENT_NAME") not in {"push", "workflow_dispatch"} or not env.get("GITHUB_REF", "").startswith("refs/heads/"):
        raise ValueError("Only trusted repository branch runs may publish development images")
    if env.get("BOUNCEMARKET_CONTAINER_PUBLICATION") != "true":
        raise ValueError("Container publication requires explicit GHCR activation for this repository")

    # Publish only where the scheduled retention workflow is deployed alongside the image producers.
    event_path = env.get("GITHUB_EVENT_PATH")
    event = json.loads(Path(event_path).read_bytes()) if event_path else {}
    repository = event.get("repository", {}) if isinstance(event, dict) else {}
    default_branch = repository.get("default_branch") if isinstance(repository, dict) else None
    if (
        not isinstance(repository, dict)
        or repository.get("private") is not False
        or repository.get("full_name") != env.get("GITHUB_REPOSITORY")
        or not isinstance(default_branch, str)
        or not default_branch
        or env.get("GITHUB_REF") != "refs/heads/" + default_branch
    ):
        raise ValueError("Only the public repository's default branch may publish development images")
    result = publish(arguments.root, env.get("GITHUB_REPOSITORY", ""), env.get("GITHUB_SHA", ""))
    if summary := env.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write("Published accepted development manifests (two-day retention):\n\n")
            for target, reference in result.items():
                stream.write(f"- {target}: `{reference}`\n")
    print(json.dumps(result))
    _LOGGER.info("Completed development-image publication")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
