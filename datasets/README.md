# Training datasets

Complete-drop datasets are stored as independently readable SQLite tar.gz shards, with counts and SHA-256 manifests.
Working caches and downloaded upstream code stay outside Git. Generated and observed data retain distinct source labels.

<!-- mdformat-toc start --slug=github --no-anchors --maxlevel=3 --minlevel=2 -->

- [Available data](#available-data)

<!-- mdformat-toc end -->

From the repository root after `poetry sync`, inspect the retained generated dataset:

```bash
poetry run bouncemarket-collector history info --source datasets/upstream-10000 --limit 20
```

## Available data

| Dataset                                    | Complete unique drops | Source                                 | Storage                  |
| ------------------------------------------ | --------------------: | -------------------------------------- | ------------------------ |
| [Upstream 10000](upstream-10000/README.md) |                 10000 | Generated from pinned upstream physics | Ten SQLite tar.gz shards |

Use [dataset operations](../docs/datasets.md) for generation, resume, archive limits, known public replay cards and training inputs.
`public-share-ids.json` is an explicit list of already published replay cards, rather than a remote history index.
