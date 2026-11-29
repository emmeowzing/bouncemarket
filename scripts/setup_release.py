"""
Create or recover project-scoped Cosign keys, verify 1Password custody, and project values to protected GitHub secrets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import secrets
import subprocess
from pathlib import Path

import yaml
from attrs import field, frozen
from bouncemarket import env

_LOGGER = logging.getLogger(__name__)


@frozen
class SigningMaterial:
    """
    Own one signing generation without exposing its secret-bearing fields in diagnostics.

    Attributes:
        private_key (bytes): Password-encrypted Cosign private key.
        password (bytes): Private key decryption password, kept in memory.
        public_key (bytes): Exact PEM trust-anchor bytes.
    """

    private_key: bytes = field(repr=False)
    password: bytes = field(repr=False)
    public_key: bytes

    @property
    def fingerprint(self) -> str:
        """
        Hash the public PEM bytes used by both source and release verification.

        Returns:
            str: Lowercase SHA-256 public-key fingerprint.
        """
        return hashlib.sha256(self.public_key).hexdigest()


def command(arguments: list[str], *, payload: bytes | None = None, environment: dict[str, str] | None = None) -> bytes:
    """
    Execute a bounded credential-aware operation without logging inputs, values or captured output.

    Args:
        arguments (list[str]): Supported CLI arguments; secret values must be supplied through stdin or environment.
        payload (bytes | None): Optional stdin JSON or secret value.
        environment (dict[str, str] | None): Explicit child configuration; None copies the shared process snapshot.

    Returns:
        bytes: Caller-owned captured stdout, potentially secret-bearing.

    Raises:
        RuntimeError: If the command fails; its captured sensitive output remains undisclosed.
    """
    result = subprocess.run(
        arguments, input=payload, env=dict(env) if environment is None else environment, capture_output=True, check=False, timeout=180
    )
    if result.returncode:
        raise RuntimeError(f"{Path(arguments[0]).name} operation failed with exit status {result.returncode}")
    return result.stdout


def object_value(value: object) -> dict[str, object]:
    """
    Validate an external JSON object at the CLI boundary.

    Args:
        value (object): Decoded external data.

    Returns:
        dict[str, object]: Newly owned string-keyed mapping.

    Raises:
        ValueError: If the value is not an object.
    """
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Expected a structured CLI response")
    return dict(value)


def records(value: object) -> list[dict[str, object]]:
    """
    Validate an external JSON record list without coercing unknown shapes.

    Args:
        value (object): Decoded list.

    Returns:
        list[dict[str, object]]: Validated objects.

    Raises:
        ValueError: If the value is not a list.
    """
    if not isinstance(value, list):
        raise ValueError("Expected a structured CLI record list")
    return [object_value(item) for item in value]


def github(arguments: list[str], *, payload: bytes | None = None) -> bytes:
    """
    Use the existing authenticated official GitHub CLI with bounded private output capture.

    Args:
        arguments (list[str]): Explicit gh operation.
        payload (bytes | None): Optional secret or API JSON input on stdin.

    Returns:
        bytes: Captured response for validation, never printed by this wrapper.
    """
    return command(["gh", *arguments], payload=payload)


def validate_repository(repository: str) -> None:
    """
    Bind setup to the existing public checkout and an eligible administrator.

    Args:
        repository (str): Explicit owner/name selected by the operator.

    Returns:
        None: Confirms checkout ownership before any secret or provider mutation.

    Raises:
        ValueError: If the repository is ambiguous, private, mismatched or not administrable.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("Use an explicit OWNER/REPO")
    origin = command(["git", "remote", "get-url", "origin"]).decode().strip().removesuffix(".git")
    if origin not in {f"git@github.com:{repository}", f"https://github.com/{repository}", f"ssh://git@github.com/{repository}"}:
        raise ValueError("Selected repository does not match this existing checkout's origin")
    metadata = object_value(json.loads(github(["api", f"repos/{repository}"])))
    permissions = object_value(metadata.get("permissions"))
    if metadata.get("private") is not False or permissions.get("admin") is not True:
        raise ValueError("Public PyPI setup requires the selected public repository and administrator eligibility")


def recovery_item(vault: str, title: str) -> tuple[str, SigningMaterial | None]:
    """
    Read only the selected vault's metadata and exact project recovery item.

    Args:
        vault (str): Explicit existing vault name, never created implicitly.
        title (str): Exact project-scoped recovery item title.

    Returns:
        tuple[str, SigningMaterial | None]: Resolved vault identity and existing signing generation if present.

    Raises:
        ValueError: If vault/item selection is ambiguous or existing recovery fields are incomplete.
    """
    available = records(json.loads(command(["op", "vault", "list", "--format=json"])))
    matches = [item for item in available if item.get("name") == vault]
    if len(matches) != 1 or not isinstance(matches[0].get("id"), str):
        raise ValueError("Select one existing accessible recovery vault")
    vault_id = str(matches[0]["id"])
    items = records(json.loads(command(["op", "item", "list", f"--vault={vault_id}", "--format=json"])))
    selected = [item for item in items if item.get("title") == title]
    if len(selected) > 1:
        raise ValueError("Recovery item title is ambiguous; preserve all generations and resolve it explicitly")
    if not selected:
        return vault_id, None
    document = object_value(json.loads(command(["op", "item", "get", str(selected[0]["id"]), f"--vault={vault_id}", "--format=json"])))
    values = {str(item.get("label")): item.get("value") for item in records(document.get("fields"))}
    names = ("COSIGN_PRIVATE_KEY", "COSIGN_PASSWORD", "COSIGN_PUBLIC_KEY")
    if any(not isinstance(values.get(name), str) or not values[name] for name in names):
        raise ValueError("Existing recovery item lacks the complete signing generation")
    material = SigningMaterial(*(str(values[name]).encode() for name in names))
    if values.get("COSIGN_PUBLIC_KEY_SHA256") != material.fingerprint:
        raise ValueError("Existing recovery fingerprint does not match its public key")
    return vault_id, material


def local_material(directory: Path, recipient: str, recovered: SigningMaterial | None) -> SigningMaterial:
    """
    Reuse or recover encrypted local state without rotating an existing signing generation.

    Args:
        directory (Path): Private key directory, preserved across retries.
        recipient (str): Existing GnuPG public recipient for the local password recovery envelope.
        recovered (SigningMaterial | None): Previously verified vault generation, if available.

    Returns:
        SigningMaterial: One complete local generation, cryptographically checked against its public key.

    Raises:
        ValueError: If state is unsafe, inconsistent or would require implicit key replacement.
    """
    if directory.is_symlink():
        raise ValueError("Signing recovery directory must not be a symlink")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    directory.chmod(0o700)
    private, public, envelope = (directory / name for name in ("cosign.key", "cosign.pub", "password.gpg"))
    if any(path.is_symlink() for path in (private, public, envelope)):
        raise ValueError("Signing recovery files must not cross symlink boundaries")
    if recovered is None and public.exists() and not private.exists():
        raise ValueError("A public signing identity exists without its private key; restore it instead of generating a replacement")
    if recovered is not None:
        for path, content in ((private, recovered.private_key), (public, recovered.public_key)):
            if path.exists() and path.read_bytes() != content:
                raise ValueError("Local and vault signing generations differ; explicit recovery or rotation is required")
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(content)
                path.chmod(0o600)
    password = (
        command(["gpg", "--batch", "--decrypt", str(envelope)])
        if envelope.exists()
        else (recovered.password if recovered is not None else secrets.token_urlsafe(48).encode())
    )
    if recovered is not None and password != recovered.password:
        raise ValueError("Local password envelope differs from the vault generation")
    if not envelope.exists():
        encrypted = command(["gpg", "--batch", "--encrypt", "--recipient", recipient], payload=password)
        with envelope.open("xb") as stream:
            stream.write(encrypted)
        envelope.chmod(0o600)
    child = dict(env, COSIGN_PASSWORD=password.decode())
    if not private.exists():
        if public.exists():
            raise ValueError("A public signing identity exists without its private key; restore it instead of generating a replacement")
        _LOGGER.info("Generating a new project-scoped Cosign signing generation")
        command(["cosign", "generate-key-pair", "--output-key-prefix", str(directory / "cosign")], environment=child)
    derived = command(["cosign", "public-key", "--key", str(private)], environment=child)
    if public.exists() and public.read_bytes() != derived:
        raise ValueError("Local private key does not match the retained public identity")
    if not public.exists():
        with public.open("xb") as stream:
            stream.write(derived)
    private.chmod(0o600)
    public.chmod(0o600)
    material = SigningMaterial(private.read_bytes(), password, derived)
    _LOGGER.info("Validated the encrypted local signing generation and recovery envelope")
    return material


def validate_key_directory(directory: Path) -> None:
    """
    Require ignored temporary custody inside this checkout before writing secret-bearing files.

    Args:
        directory (Path): Explicit temporary encrypted signing directory.

    Returns:
        None: Confirms every signing file is ignored and no ancestor redirects through a symlink.

    Raises:
        ValueError: If the directory is outside this checkout or crosses a symlink.
    """
    root = Path(command(["git", "rev-parse", "--show-toplevel"]).decode().strip())
    absolute = directory.absolute()
    if not absolute.is_relative_to(root) or any(path.is_symlink() for path in (absolute, *absolute.parents)):
        raise ValueError("Use an ignored key directory inside this checkout without symlink ancestors")
    for name in ("cosign.key", "cosign.pub", "password.gpg"):
        command(["git", "check-ignore", "--quiet", "--no-index", str(absolute / name)])


def store_recovery(vault_id: str, title: str, material: SigningMaterial, existing: SigningMaterial | None) -> None:
    """
    Create an exact concealed-field backup and require read-after-write equality before secret projection.

    Args:
        vault_id (str): Explicit resolved existing vault.
        title (str): Exact project recovery item title.
        material (SigningMaterial): Local complete generation.
        existing (SigningMaterial | None): Existing vault generation; never overwritten with a different key.

    Returns:
        None: Confirms exact recovery of all private and public values.

    Raises:
        ValueError: If an existing item or read-after-write result differs from the local generation.
    """
    if existing is not None:
        if existing != material:
            raise ValueError("Existing recovery generation differs; automatic replacement is forbidden")
        _LOGGER.info("Verified existing project signing recovery in the selected vault")
        return
    values = {
        "COSIGN_PRIVATE_KEY": material.private_key.decode(),
        "COSIGN_PASSWORD": material.password.decode(),
        "COSIGN_PUBLIC_KEY": material.public_key.decode(),
        "COSIGN_PUBLIC_KEY_SHA256": material.fingerprint,
    }
    document = {
        "title": title,
        "category": "SECURE_NOTE",
        "vault": {"id": vault_id},
        "fields": [
            {
                "id": name.lower(),
                "label": name,
                "type": "CONCEALED" if name in {"COSIGN_PRIVATE_KEY", "COSIGN_PASSWORD"} else "STRING",
                "value": value,
            }
            for name, value in values.items()
        ],
    }
    created = object_value(json.loads(command(["op", "item", "create", "--format=json", "-"], payload=json.dumps(document).encode())))
    stored = object_value(json.loads(command(["op", "item", "get", str(created["id"]), f"--vault={vault_id}", "--format=json"])))
    observed = {str(item.get("label")): item.get("value") for item in records(stored.get("fields"))}
    if any(observed.get(name) != value for name, value in values.items()):
        raise ValueError("Signing-key recovery verification failed; retain the local encrypted originals")
    _LOGGER.info("Stored and retrieved the complete signing generation in the selected 1Password vault")


def configure_environment(repository: str, name: str) -> None:
    """
    Create a tag-only environment or preserve and validate its existing policy.

    Args:
        repository (str): Verified selected repository.
        name (str): Project-owned release or PyPI environment name.

    Returns:
        None: Ensures version-tag admission without removing existing reviewers or other protections.

    Raises:
        ValueError: If existing policy would require an unreviewed security change.
    """
    listing = object_value(json.loads(github(["api", f"repos/{repository}/environments"])))
    selected = [item for item in records(listing.get("environments")) if item.get("name") == name]
    if not selected:
        github(
            ["api", "--method", "PUT", f"repos/{repository}/environments/{name}", "--input", "-"],
            payload=json.dumps({"deployment_branch_policy": {"protected_branches": False, "custom_branch_policies": True}}).encode(),
        )
    else:
        policy = object_value(selected[0].get("deployment_branch_policy"))
        if policy != {"protected_branches": False, "custom_branch_policies": True}:
            raise ValueError("Existing environment admission differs; preserve it and reconcile explicitly")
    policies = object_value(json.loads(github(["api", f"repos/{repository}/environments/{name}/deployment-branch-policies"])))
    admitted = records(policies.get("branch_policies"))
    if not admitted:
        github(
            ["api", "--method", "POST", f"repos/{repository}/environments/{name}/deployment-branch-policies", "--input", "-"],
            payload=json.dumps({"name": "v*", "type": "tag"}).encode(),
        )
    elif any(item.get("name") != "v*" or item.get("type") != "tag" for item in admitted):
        raise ValueError("Environment admits additional refs; no existing policy was silently removed")


def project_secrets(repository: str, material: SigningMaterial) -> None:
    """
    Project the existing generation through stdin into release-scoped secrets after identity checks.

    Args:
        repository (str): Verified repository matching this checkout.
        material (SigningMaterial): Vault-backed local generation.

    Returns:
        None: Uploads secrets, binds the public fingerprint and verifies their configured names.

    Raises:
        ValueError: If fingerprint ownership is missing or inconsistent with existing signing secrets.
    """
    variables = records(json.loads(github(["variable", "list", "--repo", repository, "--json", "name"])))
    names = {str(item["name"]) for item in variables}
    configured = (
        github(["variable", "get", "COSIGN_PUBLIC_KEY_SHA256", "--repo", repository]).decode().strip()
        if ("COSIGN_PUBLIC_KEY_SHA256" in names)
        else None
    )
    existing = records(json.loads(github(["secret", "list", "--repo", repository, "--env", "release", "--json", "name"])))
    signing_names = {"COSIGN_PRIVATE_KEY", "COSIGN_PASSWORD"}
    existing_signing = {str(item["name"]) for item in existing} & signing_names
    if configured is not None and configured != material.fingerprint or configured is None and existing_signing:
        raise ValueError("Existing signing secrets have another or unbound identity; explicit recovery is required")
    github(["variable", "set", "COSIGN_PUBLIC_KEY_SHA256", "--repo", repository], payload=material.fingerprint.encode())
    for name, value in (("COSIGN_PRIVATE_KEY", material.private_key), ("COSIGN_PASSWORD", material.password)):
        github(["secret", "set", name, "--repo", repository, "--env", "release"], payload=value)
    uploaded = records(json.loads(github(["secret", "list", "--repo", repository, "--env", "release", "--json", "name"])))
    if not {"COSIGN_PRIVATE_KEY", "COSIGN_PASSWORD"}.issubset({str(item["name"]) for item in uploaded}):
        raise ValueError("Pipeline secret projection is incomplete; retry with the same local key directory")
    _LOGGER.info("Projected vault-verified values to protected release secrets and the public fingerprint variable")


def verify_signer(material: SigningMaterial) -> None:
    """
    Sign and verify a public synthetic setup probe with vault-retrieved values held only in memory.

    Args:
        material (SigningMaterial): Complete vault generation matching the separately retained source public key.

    Returns:
        None: Retains only the public fixture and Sigstore bundle under ignored build output.

    Raises:
        ValueError: If vault recovery differs from the independently retained public identity.
    """
    directory = Path("build/signing-check")
    directory.mkdir(parents=True, exist_ok=True)
    payload = directory / "setup-probe.txt"
    payload.write_text("Bounce Market release signing setup verification.\n")
    public = Path(".github/signing/cosign.pub")
    if public.read_bytes() != material.public_key:
        raise ValueError("Vault generation differs from the separately retained public signing identity")
    child = dict(env, COSIGN_PRIVATE_KEY=material.private_key.decode(), COSIGN_PASSWORD=material.password.decode())
    bundle = str(payload) + ".sigstore.json"
    command(["cosign", "sign-blob", "--yes", "--key", "env://COSIGN_PRIVATE_KEY", "--bundle", bundle, str(payload)], environment=child)
    command(["cosign", "verify-blob", "--key", str(public), "--bundle", bundle, str(payload)])
    _LOGGER.info("Signed and verified a public setup probe with the vault-backed key and Sigstore inclusion proof")


def main() -> int:
    """
    Configure the existing repository, durable recovery and project-scoped signing pipeline.

    Returns:
        int: Zero after custody, public trust anchor and pipeline projection are verified.

    Raises:
        ValueError: If the existing signing identity or source trust anchor cannot be preserved.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--vault", required=True, help="existing 1Password recovery vault; no vault is created")
    parser.add_argument("--key-dir", type=Path, default=Path(".config/local/release-keys"))
    parser.add_argument("--gpg-recipient", help="existing recipient; defaults to the effective Git user.signingkey")
    parser.add_argument(
        "--verify-only", action="store_true", help="retrieve existing vault keys and verify a public signing probe without secret writes"
    )
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if arguments.debug else logging.INFO, format="%(levelname)s %(message)s")
    _LOGGER.info("Starting scoped repository and release signing setup")
    validate_repository(arguments.repo)
    validate_key_directory(arguments.key_dir)
    title = arguments.repo + " release signing"
    vault_id, recovered = recovery_item(arguments.vault, title)
    if arguments.verify_only:
        if recovered is None:
            raise ValueError("No existing project signing generation is available for verification")
        configured = github(["variable", "get", "COSIGN_PUBLIC_KEY_SHA256", "--repo", arguments.repo]).decode().strip()
        if configured != recovered.fingerprint:
            raise ValueError("Vault generation differs from the independently configured repository fingerprint")
        verify_signer(recovered)
        return 0
    recipient = arguments.gpg_recipient or command(["git", "config", "user.signingkey"]).decode().strip()
    public = Path(".github/signing/cosign.pub")
    if public.exists() and recovered is None and not (arguments.key_dir / "cosign.key").exists():
        raise ValueError("Restore the existing project signing generation before running setup")
    material = local_material(arguments.key_dir, recipient, recovered)
    if public.is_symlink() or public.exists() and public.read_bytes() != material.public_key:
        raise ValueError("Reviewed source trust anchor differs from this signing generation")
    store_recovery(vault_id, title, material, recovered)
    for name in ("release", "pypi"):
        configure_environment(arguments.repo, name)
    project_secrets(arguments.repo, material)
    github(["api", "--method", "PUT", f"repos/{arguments.repo}/immutable-releases"])
    immutable = object_value(json.loads(github(["api", f"repos/{arguments.repo}/immutable-releases"])))
    if immutable.get("enabled") is not True:
        raise ValueError("Provider did not confirm immutable release protection")
    settings = object_value(yaml.safe_load(Path(".github/settings.yml").read_text()))
    metadata = object_value(settings.get("repository"))
    github(["repo", "edit", arguments.repo, "--description", str(metadata["description"]), "--homepage", str(metadata["homepage"])])
    public.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = public.with_suffix(".pub.sha256")
    for path, content in ((public, material.public_key), (fingerprint, (material.fingerprint + "  cosign.pub\n").encode())):
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Reviewed source trust anchor differs from this signing generation")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
    _LOGGER.info("Completed scoped setup with verified recovery, immutable releases and the preserved public signing identity")
    # The vault owns recovery after exact retrieval and secret projection, rather than a persistent local cache.
    for name in ("cosign.key", "cosign.pub", "password.gpg"):
        (arguments.key_dir / name).unlink()
    if not any(arguments.key_dir.iterdir()):
        arguments.key_dir.rmdir()
    _LOGGER.info("Removed temporary encrypted local signing files after verified vault custody")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
