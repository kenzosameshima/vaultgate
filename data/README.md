# `data/`: local, never committed

Everything in this directory except this file is ignored by git. It holds
material that is either large, licensed separately, or biometric:

| Path              | Contents                                             | Created by              |
| ----------------- | ---------------------------------------------------- | ----------------------- |
| `data/models/`    | Downloaded model weights, verified by SHA-256        | `uv run tasks.py fetch-models` |
| `data/datasets/`  | Public evaluation datasets (for example LFW)         | `uv run tasks.py eval`  |
| `data/db/`        | SQLite databases: encrypted templates, audit log     | the `vaultgate` CLI     |
| `data/keys/`      | Local encryption key for the template store          | `uv run tasks.py setup` |
| `data/cache/`     | Cached embeddings and intermediate evaluation output | evaluation harness      |
| `data/calibration*/` | Face landmarks and times of consenting participants, under random codes; to be erased within 90 days | `vaultgate.evaluation.calibration` ([protocol](../docs/liveness-calibration.md)) |

Never copy photos of real people into the repository. Enrolment keeps only
encrypted embeddings, and they live here, outside version control.
