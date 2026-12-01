"""
Keep portable classifier and cumulative-lineage resource bounds in one shared owner.
"""

from __future__ import annotations

__all__ = [
    "MAX_HIDDEN_LAYERS",
    "MAX_NETWORK_PARAMETERS",
    "MAX_MODEL_BYTES",
    "MAX_COHORT_BYTES",
    "MAX_TRAINING_ROUNDS",
    "MAX_VALIDATION_ROUNDS",
    "MAX_TRAINING_REQUEST_BYTES",
    "MAX_LINEAGE_BYTES",
    "MAX_LINEAGE_ENTRIES",
]

# Twelve widening pin rows fit these finite limits without changing the small packaged default.
MAX_HIDDEN_LAYERS = 16
MAX_NETWORK_PARAMETERS = 262144
MAX_MODEL_BYTES = 8 * 1024 * 1024
# Preserve the promoted synthetic cohort, including expanded per-round restart files, within explicit finite budgets.
MAX_COHORT_BYTES = 2 * 1024 * 1024 * 1024
MAX_TRAINING_ROUNDS = 10000
MAX_VALIDATION_ROUNDS = 2500

# Control envelopes contain both owned file references and pinned anchor identities, independently of cohort data bytes.
MAX_TRAINING_REQUEST_BYTES = 4 * 1024 * 1024

# Cumulative exclusions are stored once rather than repeated in every candidate's weight file.
MAX_LINEAGE_BYTES = 256 * 1024 * 1024
MAX_LINEAGE_ENTRIES = 2_000_000
