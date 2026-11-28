"""
Project the existing encrypted observer into branch-protected manual research environments without disclosing its UUID.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from bouncemarket.game.player_key import load_player_key

from scripts.setup_release import github, object_value, records, validate_repository

_LOGGER = logging.getLogger(__name__)


def configure_environment(repository: str, name: str, branch: str) -> None:
    """
    Preserve existing protection while admitting only the reviewed default branch.

    Args:
        repository (str): Explicit verified public repository.
        name (str): Research or betting environment.
        branch (str): Authoritative remote default branch.

    Returns:
        None: Creates the bounded environment or validates its unchanged policy without removing reviewers.

    Raises:
        ValueError: If existing admission would need an unreviewed policy change.
    """
    environments = object_value(json.loads(github(["api", f"repos/{repository}/environments"])))
    selected = [item for item in records(environments.get("environments")) if item.get("name") == name]
    policy = {"protected_branches": False, "custom_branch_policies": True}
    if selected:
        if selected[0].get("deployment_branch_policy") != policy:
            raise ValueError("Existing research environment admission differs; preserve it and reconcile explicitly")
    else:
        github(
            ["api", "--method", "PUT", f"repos/{repository}/environments/{name}", "--input", "-"],
            payload=json.dumps({"deployment_branch_policy": policy}).encode(),
        )
    response = object_value(json.loads(github(["api", f"repos/{repository}/environments/{name}/deployment-branch-policies"])))
    admitted = records(response.get("branch_policies"))
    if not admitted:
        github(
            ["api", "--method", "POST", f"repos/{repository}/environments/{name}/deployment-branch-policies", "--input", "-"],
            payload=json.dumps({"name": branch, "type": "branch"}).encode(),
        )
    elif any(item.get("name") != branch or item.get("type") != "branch" for item in admitted):
        raise ValueError("Research environment admits additional refs; no existing rule was silently removed")


def main() -> int:
    """
    Verify destination ownership and project only the already selected observer into CI secret storage.

    Returns:
        int: Zero after branch policies, secret names, public origin and PR-creation permission are confirmed.

    Raises:
        ValueError: If remote metadata or projected configuration does not match the selected repository.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--player-key", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting scoped manual research setup")
    validate_repository(arguments.repo)
    from bouncemarket.game.board import fetch_board
    from bouncemarket.game.layout import require_canonical_layout

    require_canonical_layout(fetch_board(arguments.base_url))
    metadata = object_value(json.loads(github(["api", f"repos/{arguments.repo}"])))
    branch = metadata.get("default_branch")
    if not isinstance(branch, str) or not branch:
        raise ValueError("Repository default branch could not be resolved")
    player = load_player_key(arguments.player_key, arguments.base_url)
    for name in ("research", "betting"):
        configure_environment(arguments.repo, name, branch)
        github(["secret", "set", "BOUNCEMARKET_PLAYER_ID", "--repo", arguments.repo, "--env", name], payload=player.player_id.encode())
        configured = records(json.loads(github(["secret", "list", "--repo", arguments.repo, "--env", name, "--json", "name"])))
        if "BOUNCEMARKET_PLAYER_ID" not in {item.get("name") for item in configured}:
            raise ValueError("Observer secret projection is incomplete")
    github(["variable", "set", "BOUNCEMARKET_BASE_URL", "--repo", arguments.repo], payload=player.base_url.encode())
    permissions = object_value(json.loads(github(["api", f"repos/{arguments.repo}/actions/permissions/workflow"])))
    github(
        ["api", "--method", "PUT", f"repos/{arguments.repo}/actions/permissions/workflow", "--input", "-"],
        payload=json.dumps(
            {"default_workflow_permissions": permissions["default_workflow_permissions"], "can_approve_pull_request_reviews": True}
        ).encode(),
    )
    observed = object_value(json.loads(github(["api", f"repos/{arguments.repo}/actions/permissions/workflow"])))
    if observed.get("can_approve_pull_request_reviews") is not True:
        raise ValueError("Repository did not confirm Actions pull-request creation permission")
    _LOGGER.info("Configured the existing observer in protected research/betting environments; no game stream or order was executed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
