# Complete-drop datasets

The independent collector under `pkg/bouncemarket-collector/` generates training drops directly with the reviewed upstream game
functions. Prediction and learning consume its validated archives. A dataset example is one complete launch-to-landing path with
its outcome, rather than one frame or repeated prefix.

## Generate 10000 drops offline

From the repository root with the locked environment installed, choose an unused dataset destination:

```bash
poetry sync
poetry run bouncemarket-collector source fetch
./scripts/local/collect-drops --records 10000 --workers 4 --output datasets/upstream-10000
```

Source fetch downloads only the two pure board and physics modules pinned in the packaged lock. Their SHA-256 digests must match
before execution. Downloaded source remains under ignored `.cache/collector/upstream/`; it is excluded from Git and packages.
The generation command performs no HTTP requests, starts no server and skips countdown and playback waits. Its CPU workers call
the upstream `simulate_drop` and `positions` functions directly. Only the board import is routed into an isolated module namespace.

The pinned [upstream physics](https://github.com/Minh-Anh/bouncemarket/blob/358d740e0eda35a06c280d2407e7735265223e81/bouncemarket/game/physics.py)
integrates at 240 Hz, records positions at 60 Hz and rounds to tenths of a pixel. The public defaults are gravity 400, restitution 0.85
and pin-bounce nudge 0.003. Local independent seeded launches preserve the published launch precision and hidden-nudge distribution.
The receipt records exact source, settings and runtime file hashes. These defaults do not establish the deployed server's configuration.
Every resulting record has `source=synthetic`.

`--records` accepts a positive requested count; work continues until that many unique complete drops are cached. `--seed` selects
independent reproducible substreams. `--workers` accepts 1-32 CPU processes. A candidate deadline terminates stalled upstream work;
cancellation terminates and reaps all owned workers. Successful records survive under `.cache/collector/generated.sqlite3`.
Use the same source/settings to resume that cache and a new `--output` directory to publish another snapshot. A different source or
physical setting requires its own cache. `--gravity`, `--bounce` and `--nudge` explicitly override the retained public defaults.

INFO audit logs use stderr. Put `--debug` before the collector subcommand for diagnostics; JSON results use stdout.

## Storage and verification

Reviewed datasets belong under `datasets/`. Each `history-NNNN.tar.gz` is an independently valid archive with one SQLite database.
Paths and records are complete within a shard; archives are not arbitrary binary fragments. The default maximum is 104857600 bytes,
matching [GitHub's 100 MiB file limit](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
`--max-shard-bytes` may lower this cap. A single record that cannot fit fails explicitly.

SQLite stores lossless compressed numerical JSON and deduplicates motion across card aliases. Conflicting round identities,
motion labels or schema definitions fail. The archive manifest binds actual/requested counts, compressed and expanded sizes,
SHA-256 digests and writer SQLite version. Reads validate these before admitting complete records to learning; member names,
decompression, per-record allocations and aggregate dataset bytes are bounded. No plaintext record files or working cache databases
are committed. Fixed ordering and zero archive timestamps make identical inputs deterministic on the same SQLite runtime.

Query a bounded page without network access or source refresh:

```bash
poetry run bouncemarket-collector history info --source datasets/upstream-10000 --limit 20 --offset 0 --prefix generated-
poetry run bouncemarket-collector history info --source .cache/collector/generated.sqlite3 --limit 20
```

The existing training commands accept archive directories as `--dataset` inputs. Their aggregate byte budget covers expanded
record payloads and database members. For a large dataset, set an explicit budget beside the command:

```bash
poetry run bouncemarket --device mps --dataset-byte-budget 2147483648 architecture-study \
  --output build/local-receptive-fields run --family board-resolution \
  --dataset datasets/upstream-10000 --seeds 7 --epochs 200
```

This compares the current cascade with the local receptive-field candidate on disjoint whole-drop partitions. See
[the architecture guide](architecture-studies.md#local-receptive-field-comparison).

## Known public replay cards

Historical import remains separate from generation. The public server exposes replay cards for supplied random share IDs,
without a public paginated history index. Its internal database page size is not a public download cap or evidence of a total history size.

```bash
./scripts/local/pull-history --base-url https://bouncemarket.minhanhday.com \
  --records 10000 --manifest datasets/public-share-ids.json --output datasets/public-history
```

`--page-size` pages the supplied ID inventory locally. The SQLite cache avoids repeated successful requests; only transient
GET failures use bounded exponential backoff. Player names, accounts and trade metadata are discarded by the existing public
replay projection. If supplied IDs yield fewer complete unique drops than requested, available records and an explicit partial
manifest are retained and the command returns status one. This does not identify a global maximum. More published IDs or an
owner-provided export are needed for more observed historical records.

Archive an explicitly selected retained local dataset without network access:

```bash
poetry run bouncemarket-collector history pack --dataset studies/development/data/2026-11-28 \
  --output datasets/retained-development
```

SQLite provides local structured storage and exact queries. No vector-search workload or managed database is involved;
[SQLite's intended uses](https://www.sqlite.org/whentouse.html) include local data analysis and portable application files.
