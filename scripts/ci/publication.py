"""
Prepare allowlisted research PR publication and preserve any already published branch without rewriting history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from pathlib import Path

from bouncemarket import env

from scripts.ci.research import read_config
from scripts.setup_release import github, object_value, records

_LOGGER = logging.getLogger(__name__)


def main() -> int:
    """
    Emit safe action outputs for a new branch, or recover the exact existing verified publication without another push.

    Returns:
        int: Zero after the allowlisted study is ready or its identical existing PR is recovered.

    Raises:
        ValueError: If a published branch differs, lacks verification or was explicitly closed without merging.
        RuntimeError: If branch discovery fails without proving absence.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/research"))
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting allowlisted research publication preflight")
    root = arguments.root
    config = read_config(root)
    publication = object_value(json.loads((root / "publication.json").read_bytes()))
    branch, study = str(publication["branch"]), Path(str(publication["study"]))
    if branch != "automation/research-" + config.run_id or study != Path("studies") / ("ci-" + config.mode + "-" + config.run_id):
        raise ValueError("Research publication left its unique owned branch or study boundary")
    files: dict[str, str] = {}
    manifest_path = study / "data/publication-manifest.json"
    for path in sorted(study.rglob("*")):
        if path.is_symlink():
            raise ValueError("Public research output must not cross symlink boundaries")
        if path.is_file() and path != manifest_path:
            files[path.relative_to(study).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {"source_revision": config.source_revision, "run_id": config.run_id, "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    result = subprocess.run(["git", "ls-remote", "--exit-code", "--heads", "origin", branch], capture_output=True, check=False, timeout=60)
    if result.returncode not in {0, 2}:
        raise RuntimeError("Remote branch discovery failed; absence was not inferred")
    values = {"branch": branch, "study": study.as_posix(), "create": "true", "url": ""}
    if result.returncode == 0:
        head = result.stdout.decode().split()[0]
        commit = object_value(json.loads(github(["api", f"repos/{config.repository}/commits/{head}"])))
        verification = object_value(object_value(commit.get("commit")).get("verification"))
        stored = json.loads(
            github(
                [
                    "api",
                    f"repos/{config.repository}/contents/{manifest_path.as_posix()}?ref={head}",
                    "--header",
                    "Accept: application/vnd.github.raw+json",
                ]
            )
        )
        if verification.get("verified") is not True or stored != manifest:
            raise ValueError("Existing publication differs or is unverified; preserve it and use a new explicitly reviewed dispatch")
        requests = records(
            json.loads(
                github(
                    ["pr", "list", "--repo", config.repository, "--head", branch, "--state", "all", "--json", "url,state", "--limit", "10"]
                )
            )
        )
        if any(item.get("state") == "CLOSED" for item in requests):
            raise ValueError("The existing study PR was closed; it was not silently reopened or replaced")
        if requests:
            values["url"] = str(requests[0]["url"])
        else:
            values["url"] = (
                github(
                    [
                        "pr",
                        "create",
                        "--repo",
                        config.repository,
                        "--head",
                        branch,
                        "--title",
                        "Research results " + config.run_id,
                        "--body-file",
                        str(root / "pr-body.md"),
                    ]
                )
                .decode()
                .strip()
            )
        values["create"] = "false"
        _LOGGER.info("Recovered the identical existing research PR without rewriting its branch")
    output = env.get("GITHUB_OUTPUT")
    if output is None:
        raise ValueError("Publication outputs require the platform-provided GITHUB_OUTPUT destination")
    with Path(output).open("a", encoding="utf-8") as stream:
        for key, value in values.items():
            stream.write(f"{key}={value}\n")
    _LOGGER.info("Completed publication preflight; new branch required=%s", values["create"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
