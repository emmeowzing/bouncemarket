# Generated upstream drops

This dataset contains 10000 complete unique served-resolution paths generated directly with the pinned public game engine.
Its ten independent SQLite tarballs total 48856324 bytes; the largest shard is 4973346 bytes, below the 104857600-byte limit.
Every trajectory has `source=synthetic`.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Provenance](#provenance)
- [Admission and scope](#admission-and-scope)

<!-- mdformat-toc end -->

From the repository root after `poetry sync`:

```bash
poetry run bouncemarket-collector history info --source datasets/upstream-10000 --limit 20
```

## Provenance

[generation.json](generation.json) records the exact upstream commit, file digests, physical settings, source implementation,
worker count and elapsed generation time. [manifest.json](manifest.json) binds each shard's digest, counts and compressed/expanded
sizes. The archive reader verified all 10000 records and every shard before training.

The engine is upstream commit `358d740e0eda35a06c280d2407e7735265223e81`, with gravity 400, restitution 0.85 and seeded pin-bounce
nudge 0.003. Physics integrates at 240 Hz; stored positions retain the served 60 Hz cadence and tenth-pixel rounding.
The collector ran from implementation `506d8da86eabc56e0825718da05ae92f863f9cff` with seed 7 and four CPU workers.
Generation and caching took 164.312 seconds, followed by archive packing. The admitted paths contain 4849972 frames, representing
80832.867 seconds of motion. No live collection, countdown wait, order or default-model change occurred.

## Admission and scope

The collector attempted 10025 seeded drops to retain 10000 complete unique paths. There were no duplicate complete paths;
25 paths failed the existing stored-record bottom-contact evidence check at the served cadence. The upstream simulation returned
a landing outcome for these paths, but their last retained positions did not observe or bracket bottom contact under that check.
They were excluded before model partitions or fitting. [admission.json](admission.json) retains the observed counts and criterion.

Results using these records describe this admitted generating distribution. They do not establish performance on all unfiltered
upstream paths, the deployed server's configuration or live games. The cache remains local and is not part of this archive.

Use [the collector guide](../../docs/datasets.md) to reproduce with the pinned source and an unused output/cache destination.
