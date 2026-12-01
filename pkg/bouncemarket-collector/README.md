# Bounce Market collector

This separate Python package owns offline drop generation and public replay acquisition.
It shares the research distribution's validated trajectory and archive contracts and never imports model fitting.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Contracts](#contracts)

<!-- mdformat-toc end -->

```bash
poetry run bouncemarket-collector source fetch
poetry run bouncemarket-collector generate --records 10000 --output datasets/upstream-10000
```

Run from the repository root after `poetry sync`. The first command downloads the two hash-pinned public game modules
into ignored `.cache/collector/upstream/`. Generation then runs offline, without a server, countdown, browser or HTTP.
The package ships source identities and a namespace adapter; downloaded upstream application code is excluded from Git and distributions.

## Contracts

The direct upstream drop function integrates at 240 Hz, retains 60 Hz positions and rounds coordinates to tenths of a pixel.
Generation preserves the reviewed public defaults, including seeded random pin-bounce nudges. Independent local seeds make
datasets reproducible. These records are generated examples, with `source=synthetic`, rather than observed remote rounds.

Complete independent drops are cached in SQLite and deduplicated by motion. Published records live only in independently valid
SQLite tar.gz shards under `datasets/`, each at most 100 MiB, with counts, expanded-size bounds and SHA-256 manifests.
Read [the dataset guide](../../docs/datasets.md) for resume, bounded queries, source provenance and training inputs.

INFO audit logs use stderr; `--debug` enables diagnostic logging. JSON results use stdout.
