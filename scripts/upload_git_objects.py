"""
Transport a signed Git commit through rate-limited GitHub API requests without moving refs.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import logging
import math
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import cattrs
from attrs import field, frozen
from bouncemarket import env

_LOGGER = logging.getLogger(__name__)
_SHA = re.compile(r"[a-f0-9]{40}")
_CONVERTER = cattrs.Converter()


@frozen
class Actor:
    """
    Preserve original Git author or committer metadata.

    Attributes:
        name (str): Existing display name.
        email (str): Existing commit email.
        date (str): ISO timestamp retaining the original UTC offset.
    """

    name: str
    email: str
    date: str


@frozen
class SignedCommit:
    """
    Carry the exact single-parent PGP-signed commit payload.

    Attributes:
        tree (str): Expected tree object identifier.
        parents (list[str]): One expected parent identifier.
        message (str): Original message, including its final newline.
        author (Actor): Original author metadata.
        committer (Actor): Original committer metadata.
        signature (str): Detached armor without an extra final newline.
    """

    tree: str
    parents: list[str]
    message: str
    author: Actor
    committer: Actor
    signature: str


@frozen
class TreeEntry:
    """
    Describe one regular-file change relative to the parent tree.

    Attributes:
        path (str): Exact repository-relative filename.
        mode (str): Original regular-file mode.
        sha (str | None): Blob identity, or None for a deletion.
        type (str): GitHub's blob object discriminator.
    """

    path: str
    mode: str
    sha: str | None
    type: str = "blob"


@frozen
class RepositoryAccess:
    """
    Normalize authoritative destination visibility and permission.

    Attributes:
        full_name (str): Exact repository identity returned by GitHub.
        visibility (str): Authoritative visibility classification.
        push (bool): Authenticated caller's push permission.
    """

    full_name: str
    visibility: str
    push: bool


@frozen
class GitObject:
    """
    Normalize accepted object identity and optional hosted verification.

    Attributes:
        sha (str): Provider's exact SHA-1 object identity.
        verified (bool): Whether GitHub reports a valid commit signature.
        reason (str): Verification reason, or unavailable for non-commit objects.
    """

    sha: str
    verified: bool = False
    reason: str = "unavailable"


@frozen
class RateLimit:
    """
    Pace serial API calls using an injectable monotonic clock.

    Attributes:
        requests_per_minute (float): Maximum requested rate, from one to sixty.
        clock (Callable[[], float]): Monotonic seconds provider.
        sleep (Callable[[float], None]): Interruptible wait boundary.
        last (list[float]): Owned mutable timestamp cell for the preceding call.
    """

    requests_per_minute: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    last: list[float] = field(factory=list)

    def __attrs_post_init__(self) -> None:
        """
        Validate the supported request-rate domain.

        Returns:
            None: Invalid rates fail before any request.

        Raises:
            ValueError: If the rate is nonfinite or outside one to sixty.
        """
        if not math.isfinite(self.requests_per_minute) or not 1 <= self.requests_per_minute <= 60:
            raise ValueError("requests-per-minute must be finite and between 1 and 60")

    def wait(self) -> None:
        """
        Admit the next serial request after its minimum spacing.

        Returns:
            None: Updates only this limiter's timestamp cell.
        """
        if self.last:
            delay = self.last[0] + 60 / self.requests_per_minute - self.clock()
            if delay > 0:
                _LOGGER.debug("Pacing the next API request by %.3f seconds", delay)
                self.sleep(delay)
        self.last[:] = [self.clock()]


@frozen
class GitHub:
    """
    Own authenticated GitHub CLI calls with bounded, payload-free diagnostics.

    Attributes:
        repository (str): Explicit owner/repository on github.com.
        limiter (RateLimit): Shared pacing across reads and writes.
    """

    repository: str
    limiter: RateLimit

    def request(self, endpoint: str, payload: dict[str, object] | None = None) -> dict[str, object]:
        """
        Execute one API request without automatic retries.

        Args:
            endpoint (str): GitHub API route or graphql.
            payload (dict[str, object] | None): JSON request body; None selects GET.

        Returns:
            dict[str, object]: Parsed JSON object with provider fields retained at this boundary.

        Raises:
            ValueError: If the request fails or the response is not an object.
        """
        self.limiter.wait()
        arguments = ["gh", "api", "--hostname", "github.com", "--include", "--method", "POST" if payload is not None else "GET", endpoint]
        if payload is not None:
            arguments.extend(["--input", "-"])
        result = subprocess.run(
            arguments,
            input=json.dumps(payload) if payload is not None else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
            env=env,
        )
        # Never echo provider bodies or stderr, which can contain reflected inputs.
        headers, separator, body = result.stdout.replace("\r\n", "\n").partition("\n\n")
        if result.returncode:
            status = re.search(r"HTTP/\S+ (\d{3})", headers)
            retry = re.search(r"(?im)^retry-after: (\d+)\s*$", headers)
            reset = re.search(r"(?im)^x-ratelimit-reset: (\d+)\s*$", headers)
            raise ValueError(
                f"GitHub request failed (HTTP {status[1] if status else 'unknown'}); stopped without retry. "
                f"Retry-After seconds: {retry[1] if retry else 'unavailable'}; rate-reset epoch: {reset[1] if reset else 'unavailable'}"
            )
        value: object = json.loads(body if separator else result.stdout)
        if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
            raise ValueError("GitHub returned an invalid object")
        return dict(value)

    def access(self) -> RepositoryAccess:
        """
        Normalize the destination metadata before operational decisions.

        Returns:
            RepositoryAccess: Verified field types from the authenticated repository response.

        Raises:
            ValueError: If required metadata or permission fields are missing or malformed.
        """
        metadata = self.request(f"repos/{self.repository}")
        permissions = metadata.get("permissions")
        if (
            not isinstance(metadata.get("full_name"), str)
            or not isinstance(metadata.get("visibility"), str)
            or not isinstance(permissions, dict)
            or not isinstance(permissions.get("push"), bool)
        ):
            raise ValueError("Cannot establish destination visibility and push permission")
        return _CONVERTER.structure(
            {"full_name": metadata["full_name"], "visibility": metadata["visibility"], "push": permissions["push"]}, RepositoryAccess
        )

    def object(self, endpoint: str, payload: dict[str, object] | None = None) -> GitObject:
        """
        Normalize a Git database response before comparing object identities.

        Args:
            endpoint (str): Explicit Git database route.
            payload (dict[str, object] | None): Optional creation request, or None for a read.

        Returns:
            GitObject: Typed identity and signature verification evidence.

        Raises:
            ValueError: If object or verification fields are malformed.
        """
        response = self.request(endpoint, payload)
        identifier = response.get("sha")
        if not isinstance(identifier, str) or _SHA.fullmatch(identifier) is None:
            raise ValueError("GitHub returned an invalid object identity")
        verification = response.get("verification")
        if verification is None:
            return GitObject(identifier)
        if (
            not isinstance(verification, dict)
            or not isinstance(verification.get("verified"), bool)
            or not isinstance(verification.get("reason"), str)
        ):
            raise ValueError("GitHub returned invalid signature verification evidence")
        return _CONVERTER.structure({"sha": identifier, "verified": verification["verified"], "reason": verification["reason"]}, GitObject)

    def inventory(self, identifiers: list[str]) -> set[str]:
        """
        Revalidate existing blobs in this repository, including after an interrupted run.

        Args:
            identifiers (list[str]): Unique requested blob identities.

        Returns:
            set[str]: Identities actually returned by the current authenticated API.

        Raises:
            ValueError: If inventory is inaccessible, ambiguous or inconsistent.
        """
        owner, name = self.repository.split("/")
        present: set[str] = set()
        for offset in range(0, len(identifiers), 50):
            batch = identifiers[offset : offset + 50]
            selections = " ".join(f'b{index}: object(oid: "{identifier}") {{ oid }}' for index, identifier in enumerate(batch))
            query = f"query {{ repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{ {selections} }} }}"
            response = self.request("graphql", {"query": query})
            data = response.get("data")
            repository = data.get("repository") if isinstance(data, dict) else None
            if response.get("errors") or not isinstance(repository, dict) or len(repository) != len(batch):
                raise ValueError("Cannot establish current repository object inventory")
            for index, identifier in enumerate(batch):
                item = repository.get(f"b{index}")
                if item is not None:
                    if not isinstance(item, dict) or item.get("oid") != identifier:
                        raise ValueError("Remote inventory returned an unexpected object")
                    present.add(identifier)
        return present


def git(checkout: Path, *arguments: str) -> bytes:
    """
    Read exact local Git objects without printing their payloads.

    Args:
        checkout (Path): Existing selected checkout.
        *arguments (str): Explicit Git arguments.

    Returns:
        bytes: Exact stdout; checked subprocess failures propagate.
    """
    return subprocess.check_output(["git", "-C", str(checkout), *arguments], stderr=subprocess.PIPE, env=env)


def actor(value: str) -> Actor:
    """
    Parse one original Git identity with its timestamp and timezone.

    Args:
        value (str): Raw author or committer header value.

    Returns:
        Actor: Losslessly representable GitHub metadata.

    Raises:
        ValueError: If the header is malformed.
    """
    match = re.fullmatch(r"(.+) <([^<>]+)> (\d+) ([+-]\d{4})", value)
    if match is None:
        raise ValueError("Unsupported Git actor header")
    name, email, epoch, offset = match.groups()
    minutes = int(offset[1:3]) * 60 + int(offset[3:])
    zone = datetime.timezone(datetime.timedelta(minutes=minutes if offset[0] == "+" else -minutes))
    return Actor(name, email, datetime.datetime.fromtimestamp(int(epoch), zone).isoformat())


def signed_commit(raw: bytes, parent: str) -> SignedCommit:
    """
    Preserve supported signed commit headers and reject unrepresentable extensions.

    Args:
        raw (bytes): Original UTF-8 Git commit object.
        parent (str): Reviewed sole parent identity.

    Returns:
        SignedCommit: Original GitHub commit payload, without adding signature bytes.

    Raises:
        ValueError: If headers, parent or PGP signature are unsupported.
    """
    headers, message = raw.decode("utf-8").split("\n\n", 1)
    values: dict[str, str] = {}
    key = ""
    for line in headers.split("\n"):
        if line.startswith(" ") and key == "gpgsig":
            values[key] += "\n" + line[1:]
            continue
        key, value = line.split(" ", 1)
        if key not in {"tree", "parent", "author", "committer", "gpgsig"} or key in values:
            raise ValueError("Require supported single-parent commit headers")
        values[key] = value
    if (
        set(values) != {"tree", "parent", "author", "committer", "gpgsig"}
        or values["parent"] != parent
        or _SHA.fullmatch(values["tree"]) is None
        or not values["gpgsig"].startswith("-----BEGIN PGP SIGNATURE-----\n")
        or not values["gpgsig"].endswith("-----END PGP SIGNATURE-----")
    ):
        raise ValueError("Require the original single-parent PGP-signed commit")
    return SignedCommit(values["tree"], [parent], message, actor(values["author"]), actor(values["committer"]), values["gpgsig"])


def changed_entries(checkout: Path, parent: str, commit: str) -> tuple[list[TreeEntry], dict[str, int]]:
    """
    Inventory regular-file changes and unique blob sizes before any remote writes.

    Args:
        checkout (Path): Existing selected checkout.
        parent (str): Reviewed parent identity.
        commit (str): Reviewed commit identity.

    Returns:
        tuple[list[TreeEntry], dict[str, int]]: Exact tree delta and unique blob byte counts.

    Raises:
        ValueError: If a source or destination mode is a symlink, submodule or unsupported type.
    """
    entries: list[TreeEntry] = []
    sizes: dict[str, int] = {}
    records = git(checkout, "diff-tree", "--no-commit-id", "--raw", "--no-renames", "-r", "-z", parent, commit).split(b"\0")
    for index in range(0, len(records) - 1, 2):
        fields = records[index].decode("ascii").split()
        old_mode, mode, identifier, status = fields[0][1:], fields[1], fields[3], fields[4]
        if old_mode not in {"000000", "100644", "100755"} or mode not in {"000000", "100644", "100755"}:
            raise ValueError("Symlink and submodule changes require another transport")
        entries.append(
            TreeEntry(records[index + 1].decode("utf-8"), old_mode if status == "D" else mode, None if status == "D" else identifier)
        )
        if status != "D":
            sizes[identifier] = int(git(checkout, "cat-file", "-s", identifier))
    return entries, sizes


def save_receipt(output: Path, repository: str, commit: str, present: set[str], *, complete: bool) -> None:
    """
    Atomically retain bounded progress without copying file contents or credentials.

    Args:
        output (Path): Owned local receipt destination outside tracked source.
        repository (str): Exact selected public repository.
        commit (str): Exact candidate identity.
        present (set[str]): Remotely confirmed blobs.
        complete (bool): Whether exact tree, commit and hosted signature passed.

    Returns:
        None: Replaces the receipt with private permissions after each accepted object.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        temporary.chmod(0o600)
        json.dump(
            {"repository": repository, "commit": commit, "present": sorted(present), "complete": complete, "refs_moved": False},
            stream,
            indent=2,
        )
        stream.write("\n")
    temporary.replace(output)


def transport(checkout: Path, repository: str, commit: str, parent: str, output: Path, rate: float, maximum: int, *, apply: bool) -> None:
    """
    Plan locally or explicitly upload exact signed objects to the matching public origin.

    Args:
        checkout (Path): Existing clean checkout at the reviewed commit.
        repository (str): Explicit github.com owner/repository matching origin.
        commit (str): Exact reviewed commit SHA-1.
        parent (str): Exact single parent, which must already exist remotely when applying.
        output (Path): Ignored local progress receipt.
        rate (float): Serial request ceiling per minute.
        maximum (int): Conservative maximum individual blob bytes.
        apply (bool): Whether authenticated API object creation is authorized.

    Returns:
        None: Logs the plan or verifies uploaded objects; no remote ref is ever updated.

    Raises:
        ValueError: If candidate, destination, bounds, permissions or hosted identities disagree.
    """
    limiter = RateLimit(rate)
    if (
        re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) is None
        or any(_SHA.fullmatch(value) is None for value in (commit, parent))
        or maximum <= 0
    ):
        raise ValueError("Require explicit repository, exact SHA-1 identities and a positive blob limit")
    origin = git(checkout, "remote", "get-url", "origin").decode().strip()
    allowed = {f"git@github.com:{repository}.git", f"https://github.com/{repository}.git", f"https://github.com/{repository}"}
    if origin not in allowed:
        raise ValueError("The explicit repository must match the existing github.com origin")
    if git(checkout, "status", "--porcelain").strip() or git(checkout, "rev-parse", "HEAD").decode().strip() != commit:
        raise ValueError("Require a clean reviewed checkout at the exact commit")
    git(checkout, "verify-commit", commit)
    payload = signed_commit(git(checkout, "cat-file", "commit", commit), parent)
    entries, sizes = changed_entries(checkout, parent, commit)
    if any(size > maximum for size in sizes.values()):
        raise ValueError("A blob exceeds --max-blob-bytes; use normal Git transport or review a deliberate limit change")
    ordered = sorted(sizes, key=lambda identifier: (sizes[identifier], identifier))
    _LOGGER.info("Validated %d changed paths and %d unique blobs; API ceiling %.2f requests/minute", len(entries), len(ordered), rate)
    if not apply:
        _LOGGER.info("Dry run complete; no API calls or remote writes performed")
        return

    # Validate visibility and permission in the same authenticated surface used for writes.
    client = GitHub(repository, limiter)
    metadata = client.access()
    if metadata.full_name != repository or metadata.visibility != "public" or not metadata.push:
        raise ValueError("Require verified public visibility and push permission for the exact destination")
    if client.object(f"repos/{repository}/git/commits/{parent}").sha != parent:
        raise ValueError("The reviewed parent is unavailable in the destination")
    present = client.inventory(ordered)
    save_receipt(output, repository, commit, present, complete=False)
    missing = [identifier for identifier in ordered if identifier not in present]
    _LOGGER.info("Reusing %d remotely confirmed blobs; %d missing blobs", len(present), len(missing))
    for count, identifier in enumerate(missing, start=1):
        content = base64.b64encode(git(checkout, "cat-file", "blob", identifier)).decode("ascii")
        response = client.object(f"repos/{repository}/git/blobs", {"content": content, "encoding": "base64"})
        if response.sha != identifier:
            raise ValueError("A transported blob has a different identity")
        present.add(identifier)
        save_receipt(output, repository, commit, present, complete=False)
        _LOGGER.info("Accepted blob %d/%d (%d bytes)", count, len(missing), sizes[identifier])
    base_tree = git(checkout, "rev-parse", f"{parent}^{{tree}}").decode().strip()
    tree = client.object(
        f"repos/{repository}/git/trees", {"base_tree": base_tree, "tree": [_CONVERTER.unstructure(item) for item in entries]}
    )
    if tree.sha != payload.tree:
        raise ValueError("Transported tree differs from the reviewed tree")
    response = client.object(f"repos/{repository}/git/commits", _CONVERTER.unstructure(payload))
    if response.sha != commit or not response.verified or response.reason != "valid":
        raise ValueError("Require exact commit identity and a valid hosted signature")
    save_receipt(output, repository, commit, present, complete=True)
    _LOGGER.info("Exact signed objects accepted; no remote ref moved")


def main() -> int:
    """
    Parse one local plan or explicitly authorized GitHub object transport.

    Returns:
        int: Zero on success, or one for a bounded operational diagnostic.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--repo", required=True, help="Explicit public github.com owner/repository matching origin")
    parser.add_argument("--commit", required=True, help="Reviewed signed commit SHA-1 at HEAD")
    parser.add_argument("--parent", required=True, help="Exact sole parent SHA-1 already present remotely")
    parser.add_argument("--output", type=Path, required=True, help="Ignored local JSON progress receipt")
    parser.add_argument("--requests-per-minute", type=float, default=30, help="Serial API ceiling from 1 to 60 (default: 30)")
    parser.add_argument("--max-blob-bytes", type=int, default=16 * 1024 * 1024, help="Conservative per-blob guard (default: 16 MiB)")
    parser.add_argument("--apply", action="store_true", help="Create remote Git objects; never update a branch or tag")
    parser.add_argument("--debug", action="store_true", help="Enable payload-free DEBUG audit logging")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting signed-object transport (%s)", "apply" if args.apply else "dry run")
    try:
        transport(
            args.checkout.resolve(strict=True),
            args.repo,
            args.commit,
            args.parent,
            args.output,
            args.requests_per_minute,
            args.max_blob_bytes,
            apply=args.apply,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        _LOGGER.error("Transport stopped: %s", str(error) if isinstance(error, ValueError) else type(error).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
