"""
Sign immutable release payloads, verify downloaded drafts, and publish the verified GitHub attachment set.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import re
import shutil
import tarfile
import tempfile
from pathlib import Path

from bouncemarket import env
from packaging.version import Version

from scripts.release import artifact_manifest, verify_tag
from scripts.setup_release import command, object_value, records

_LOGGER = logging.getLogger(__name__)
_BUNDLE = ".sigstore.json"


def digest(path: Path) -> str:
    """
    Hash a bounded regular release file without accepting redirected inputs.

    Args:
        path (Path): Owned artifact, at most 256 MiB.

    Returns:
        str: SHA-256 digest of its exact bytes.

    Raises:
        ValueError: If the file is redirected or exceeds the artifact budget.
    """
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("Release artifacts must be bounded regular files")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def study_archive(destination: Path) -> None:
    """
    Archive the committed study inventory separately from the installable Python package.

    Args:
        destination (Path): New deterministic gzip/tar attachment.

    Returns:
        None: Preserves every tracked study's relative path and bytes with normalized archive metadata.

    Raises:
        ValueError: If no studies are tracked or a source is redirected or oversized.
    """
    names = command(["git", "ls-files", "-z", "--", "studies/"]).decode().strip("\0").split("\0")
    if not names or not names[0]:
        raise ValueError("Release study archive requires committed study inputs")
    with destination.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as archive:
            for name in sorted(names):
                path = Path(name)
                digest(path)
                info = tarfile.TarInfo(path.as_posix())
                info.size, info.mode = path.stat().st_size, 0o644
                with path.open("rb") as stream:
                    archive.addfile(info, stream)
    _LOGGER.info("Archived %d committed study files separately from the package", len(names))


def verify_payload(directory: Path, fingerprint: str) -> dict[str, object]:
    """
    Verify the independent public-key fingerprint, complete checksums, signatures and source manifest.

    Args:
        directory (Path): Local or downloaded complete attachment set.
        fingerprint (str): Independently trusted SHA-256 of the exact PEM public-key bytes.

    Returns:
        dict[str, object]: Verified immutable source and payload identity.

    Raises:
        ValueError: If the key, attachment inventory, hashes or source contract differ.
    """
    public = directory / "cosign.pub"
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint) or digest(public) != fingerprint:
        raise ValueError("Release key does not match the independently trusted fingerprint")
    if (directory / "cosign.pub.sha256").read_text() != fingerprint + "  cosign.pub\n":
        raise ValueError("Bundled key fingerprint differs from the independently trusted value")
    checksums = directory / "SHA256SUMS"
    command(["cosign", "verify-blob", "--key", str(public), "--bundle", str(checksums) + _BUNDLE, str(checksums)])
    expected: dict[str, str] = {}
    for line in checksums.read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line)
        if match is None or match[2] in expected:
            raise ValueError("Checksum manifest contains an invalid, redirected or repeated filename")
        expected[match[2]] = match[1]
    actual = {path.name for path in directory.iterdir()}
    if actual != set(expected) | {"SHA256SUMS", "SHA256SUMS" + _BUNDLE}:
        raise ValueError("Release attachment set is incomplete or contains unexpected files")
    for name, checksum in expected.items():
        if digest(directory / name) != checksum:
            raise ValueError(f"Release artifact digest differs: {name}")
    manifest = object_value(json.loads((directory / "release-manifest.json").read_bytes()))
    files = object_value(manifest.get("files"))
    required = {*files, "studies.tar.gz", "release-manifest.json", "provenance.json"}
    if set(expected) != required | {name + _BUNDLE for name in required} | {"cosign.pub", "cosign.pub.sha256"}:
        raise ValueError("Release manifest does not describe the complete signed payload contract")
    for name in required:
        command(["cosign", "verify-blob", "--key", str(public), "--bundle", str(directory / name) + _BUNDLE, str(directory / name)])
    with tempfile.TemporaryDirectory(prefix="release-pair-") as temporary:
        packages = Path(temporary)
        for name in files:
            shutil.copyfile(directory / name, packages / name)
        if artifact_manifest(packages, str(manifest["version"]), str(manifest["source_revision"])) != manifest:
            raise ValueError("Signed package pair does not match its tag/source manifest")
    provenance = object_value(json.loads((directory / "provenance.json").read_bytes()))
    if (
        provenance.get("source_revision") != manifest["source_revision"]
        or provenance.get("tag") != "v" + str(manifest["version"])
        or provenance.get("public_key_sha256") != fingerprint
        or not isinstance(provenance.get("repository"), str)
    ):
        raise ValueError("Signed provenance differs from the package source, tag or trusted key")
    _LOGGER.info("Verified the complete attachment set with its independently trusted key")
    return provenance


def sign_payload(root: Path, fingerprint: str) -> None:
    """
    Finalize all artifact bytes, sign each payload, then sign the complete checksum inventory.

    Args:
        root (Path): Build producer directory containing packages and their immutable manifest.
        fingerprint (str): Independent repository variable for the reviewed signing identity.

    Returns:
        None: Creates and verifies an exclusive complete attachments directory using the authorized public transparency log.

    Raises:
        ValueError: If signing inputs do not match the reviewed key, source revision or tag.
    """
    destination = root / "attachments"
    destination.mkdir()
    public = Path(".github/signing/cosign.pub")
    if digest(public) != fingerprint:
        raise ValueError("Source public key differs from the repository's independent trust configuration")
    manifest = object_value(json.loads((root / "release-manifest.json").read_bytes()))
    if (
        manifest.get("source_revision") != env.get("GITHUB_SHA")
        or "v" + str(manifest.get("version")) != env.get("GITHUB_REF_NAME")
        or artifact_manifest(root / "packages", str(manifest["version"]), str(manifest["source_revision"])) != manifest
    ):
        raise ValueError("Signing inputs differ from this immutable tag build")
    # Reuse a completed published attachment set, since fresh signature bundles need not be byte-identical.
    existing = published_release(env.get("GITHUB_REPOSITORY", ""), env.get("GITHUB_REF_NAME", ""))
    if existing is not None and existing.get("draft") is False:
        command(
            [
                "gh",
                "release",
                "download",
                env.get("GITHUB_REF_NAME", ""),
                "--repo",
                env.get("GITHUB_REPOSITORY", ""),
                "--dir",
                str(destination),
            ]
        )
        verified = verify_payload(destination, fingerprint)
        if (
            verified.get("source_revision") != manifest["source_revision"]
            or (destination / "release-manifest.json").read_bytes() != (root / "release-manifest.json").read_bytes()
        ):
            raise ValueError("Published release differs from this exact package build")
        _LOGGER.info("Reused the complete verified published attachment set without resigning or replacing assets")
        return
    for path in sorted((root / "packages").iterdir()):
        shutil.copyfile(path, destination / path.name)
    shutil.copyfile(root / "release-manifest.json", destination / "release-manifest.json")
    shutil.copyfile(public, destination / "cosign.pub")
    (destination / "cosign.pub.sha256").write_text(fingerprint + "  cosign.pub\n")
    study_archive(destination / "studies.tar.gz")
    provenance = {
        "repository": env.get("GITHUB_REPOSITORY", ""),
        "tag": env.get("GITHUB_REF_NAME", ""),
        "source_revision": manifest["source_revision"],
        "public_key_sha256": fingerprint,
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    payloads = sorted(path for path in destination.iterdir() if path.name not in {"cosign.pub", "cosign.pub.sha256"})
    for path in payloads:
        _LOGGER.info("Signing public release artifact %s", path.name)
        command(["cosign", "sign-blob", "--yes", "--key", "env://COSIGN_PRIVATE_KEY", "--bundle", str(path) + _BUNDLE, str(path)])
    checksums = destination / "SHA256SUMS"
    checksums.write_text("".join(f"{digest(path)}  {path.name}\n" for path in sorted(destination.iterdir())))
    command(["cosign", "sign-blob", "--yes", "--key", "env://COSIGN_PRIVATE_KEY", "--bundle", str(checksums) + _BUNDLE, str(checksums)])
    verify_payload(destination, fingerprint)


def release_notes(directory: Path, provenance: dict[str, object]) -> str:
    """
    Link exact source, artifacts and Sigstore verification bundles in release notes.

    Args:
        directory (Path): Verified complete attachment set.
        provenance (dict[str, object]): Its signed source and public-key binding.

    Returns:
        str: Human-readable Markdown with actual transparency-log identities and entry indices.
    """
    repository, tag = str(provenance["repository"]), str(provenance["tag"])
    base = f"https://github.com/{repository}/releases/download/{tag}/"
    lines = [
        f"Source: [{str(provenance['source_revision'])[:12]}](https://github.com/{repository}/commit/{provenance['source_revision']}).",
        "",
        f"Public-key SHA-256: `{provenance['public_key_sha256']}`. Compare it with the separately trusted project fingerprint.",
        "",
        "Installable packages and the complete study archive have signed [Sigstore bundles](https://docs.sigstore.dev/about/bundle/).",
        "[Rekor](https://docs.sigstore.dev/logging/overview/) records are linked through these bundles, including their inclusion proofs.",
        "",
        "| Artifact | Sigstore bundle | Log ID | Entry index |",
        "| --- | --- | --- | --- |",
    ]
    for path in sorted(directory.glob("*" + _BUNDLE)):
        bundle = object_value(json.loads(path.read_bytes()))
        material = object_value(bundle.get("verificationMaterial"))
        for entry in records(material.get("tlogEntries")):
            identity = object_value(entry.get("logId")).get("keyId")
            name = path.name.removesuffix(_BUNDLE)
            lines.append(
                f"| [{name}]({base}{name}) | [verification bundle]({base}{path.name}) | `{identity}` | `{entry.get('logIndex')}` |"
            )
    lines.extend(
        [
            "",
            "Verify downloads with Cosign 3.1.6 or compatible and an independently trusted fingerprint:",
            "",
            "```bash",
            "sha256sum cosign.pub",
            "cosign verify-blob --key cosign.pub --bundle SHA256SUMS.sigstore.json SHA256SUMS",
            "sha256sum --check SHA256SUMS",
            "```",
            "",
            "The bundled fingerprint alone is not an independent trust source. See [release verification]"
            f"(https://github.com/{repository}/blob/{tag}/docs/publishing.md).",
            "",
        ]
    )
    return "\n".join(lines)


def published_release(repository: str, tag: str) -> dict[str, object] | None:
    """
    Locate an exact tagged release without interpreting an ambiguous API failure as absence.

    Args:
        repository (str): Explicit authenticated GitHub destination.
        tag (str): Exact signed version tag.

    Returns:
        dict[str, object] | None: Existing release, or None only after successful bounded inventory retrieval.

    Raises:
        ValueError: If release selection is ambiguous or the inventory exceeds its supported bound.
    """
    inventory = records(json.loads(command(["gh", "api", f"repos/{repository}/releases?per_page=100"])))
    if len(inventory) == 100:
        raise ValueError("Release inventory reached its bound; select an explicit paginated lookup before publishing")
    selected = [item for item in inventory if item.get("tag_name") == tag]
    if len(selected) > 1:
        raise ValueError("Release tag has ambiguous provider metadata")
    return selected[0] if selected else None


def github_release(directory: Path, fingerprint: str, operation: str) -> None:
    """
    Assemble an identical retryable draft and verify downloads before final immutable publication.

    Args:
        directory (Path): Complete locally verified signed attachments.
        fingerprint (str): Independently trusted public-key SHA-256.
        operation (str): draft, finalize or verify; only finalize makes the assembled release public.

    Returns:
        None: Confirms the requested provider state and exact downloaded attachment bytes/signatures.

    Raises:
        ValueError: If provider state, source binding or an existing artifact differs.
    """
    provenance = verify_payload(directory, fingerprint)
    repository, tag = str(provenance["repository"]), str(provenance["tag"])
    if (
        repository != env.get("GITHUB_REPOSITORY")
        or tag != env.get("GITHUB_REF_NAME")
        or provenance["source_revision"] != env.get("GITHUB_SHA")
    ):
        raise ValueError("GitHub release payload differs from the current repository, tag or immutable revision")
    verify_tag(tag, repository, str(provenance["source_revision"]))
    existing = published_release(repository, tag)
    if existing is None:
        if operation != "draft":
            raise ValueError("The complete intended GitHub release is absent")
        with tempfile.TemporaryDirectory(prefix="release-notes-") as temporary:
            notes = Path(temporary) / "notes.md"
            notes.write_text(release_notes(directory, provenance))
            flags = ["--prerelease"] if Version(tag.removeprefix("v")).is_prerelease else []
            command(
                [
                    "gh",
                    "release",
                    "create",
                    tag,
                    "--repo",
                    repository,
                    "--draft",
                    "--verify-tag",
                    "--title",
                    tag,
                    "--notes-file",
                    str(notes),
                    *flags,
                ]
            )
        existing = published_release(repository, tag)
    if existing is None:
        raise ValueError("GitHub did not confirm release creation")
    expected = {path.name: digest(path) for path in directory.iterdir()}
    assets = records(existing.get("assets"))
    remote_names = {str(item.get("name")) for item in assets}
    if not remote_names <= set(expected) or len(remote_names) != len(assets):
        raise ValueError("Existing release contains unexpected or repeated attachments; preserve it for review")
    if existing.get("draft") is not True and remote_names != set(expected):
        raise ValueError("Published release is incomplete; immutable assets cannot be replaced")
    with tempfile.TemporaryDirectory(prefix="release-download-") as temporary:
        downloaded = Path(temporary)
        if remote_names:
            command(["gh", "release", "download", tag, "--repo", repository, "--dir", str(downloaded)])
            changed = {name for name in remote_names if digest(downloaded / name) != expected[name]}
            replaceable = {name for name in expected if name.endswith(_BUNDLE) or name == "SHA256SUMS"}
            if changed and (operation != "draft" or existing.get("draft") is not True or not changed <= replaceable):
                raise ValueError("Existing release payload bytes differ; no artifact was overwritten")
            if changed:
                _LOGGER.info("Refreshing %d draft-only signature/checksum files for the identical source payload", len(changed))
                command(
                    [
                        "gh",
                        "release",
                        "upload",
                        tag,
                        "--repo",
                        repository,
                        "--clobber",
                        *(str(directory / name) for name in sorted(changed)),
                    ]
                )
                for name in changed:
                    (downloaded / name).unlink()
                    shutil.copyfile(directory / name, downloaded / name)
        missing = sorted(set(expected) - remote_names)
        if missing:
            if operation != "draft":
                raise ValueError("Release attachments remain incomplete")
            command(["gh", "release", "upload", tag, "--repo", repository, *(str(directory / name) for name in missing)])
            for path in downloaded.iterdir():
                path.unlink()
            command(["gh", "release", "download", tag, "--repo", repository, "--dir", str(downloaded)])
        if {path.name: digest(path) for path in downloaded.iterdir()} != expected:
            raise ValueError("Downloaded release does not match the complete intended attachment set")
        verify_payload(downloaded, fingerprint)
    if operation == "draft" and existing.get("draft") is True:
        with tempfile.TemporaryDirectory(prefix="release-notes-") as temporary:
            notes = Path(temporary) / "notes.md"
            notes.write_text(release_notes(directory, provenance))
            command(["gh", "release", "edit", tag, "--repo", repository, "--notes-file", str(notes)])
    if operation == "finalize" and existing.get("draft") is True:
        verify_tag(tag, repository, str(provenance["source_revision"]))
        command(["gh", "release", "edit", tag, "--repo", repository, "--draft=false"])
    if operation in {"finalize", "verify"}:
        published = published_release(repository, tag)
        if published is None or published.get("draft") is not False or published.get("immutable") is not True:
            raise ValueError("GitHub did not confirm a public immutable release")
    _LOGGER.info("Completed %s GitHub release operation with verified attachment bytes", operation)


def main() -> int:
    """
    Select bounded signing, draft assembly, final publication or terminal verification.

    Returns:
        int: Zero after the selected operation and its verification succeed.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("sign", "draft", "finalize", "verify"))
    parser.add_argument("--directory", type=Path, default=Path("build/release"))
    parser.add_argument("--fingerprint", default=env.get("COSIGN_PUBLIC_KEY_SHA256", ""))
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting %s signed release operation", arguments.operation)
    if arguments.operation == "sign":
        sign_payload(arguments.directory, arguments.fingerprint)
    else:
        github_release(arguments.directory / "attachments", arguments.fingerprint, arguments.operation)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
