# Security

This unreleased research project accepts fixes against its current default-branch source.
No released version has an independent support promise.

Use the repository's **Security > Report a vulnerability** control for private reports. Private vulnerability reporting is enabled.
Do not post player UUIDs, secret-manager values, captured private messages, or account details in public issues.
If the private report control is absent, request a private reporting channel without disclosing the vulnerability.

A useful report identifies the affected revision, command, expected and actual behavior,
and a minimal synthetic reproduction. Include logs only after removing credentials and private payloads.
Coordinate disclosure with the maintainer before publishing exploit details. No response-time guarantee is stated.

Player UUIDs act as bearer credentials. The CLI reads them from the process environment,
transmits them to the explicitly selected game origin, and retains them only in process memory.
The operator receives the credential on game requests. HTTP diagnostics and private SSE event types are excluded from CLI output.
Public projections written by the caller remain plaintext; the CLI neither encrypts them nor manages their retention.
Deleting local files cannot remove copies already made elsewhere. Use synthetic fixtures in Git.
