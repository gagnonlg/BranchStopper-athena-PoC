"""Constants mirroring athena's src/detail/BranchDumpRecords.h (schema_version 1).

Keep in sync with the C++ enums. The reader refuses files with another schema version.
"""

SCHEMA_VERSION = 1
NO_INDEX = -1

# StopResult
CONTINUE, DROP, KEEP = 0, 1, 2

# StopReason
REASON_NONE, REASON_MIN_PT, REASON_MAX_ETA, REASON_HOLES, REASON_OUTLIERS, REASON_HOLES_AND_OUTLIERS = range(6)

# EndType (first_tracks.end_type)
END_KEEP, END_NATURAL = 1, 2

# SeedStatus
SEED_OK, SEED_DUPLICATE, SEED_NO_PARAMS, SEED_PT_REJECTED, SEED_CKF_ERROR = range(5)

# CandidateStatus
CAND_SMOOTH_FAIL, CAND_NO_FIRST_MEAS, CAND_EXTRAP_FAIL, CAND_SELECTION_FAIL, CAND_SHARED_REJECT, CAND_ACCEPTED = range(6)

# AmbiMode (meta "ambi_strategy")
AMBI_OUTSIDE_TF, AMBI_END_OF_TF, AMBI_DURING_TF = 0, 1, 2

# How a terminal branch ended, as used by the label builder (per state row).
# NONE: the state is not the end of a branch.
# LOST: a leaf that is neither dropped nor returned by CKF; only legal in CKF-error seeds,
#       where CKF threw the branches away.
TERM_NONE, TERM_DROP, TERM_KEEP, TERM_NATURAL, TERM_LOST = 0, 1, 2, 3, 4

SEED_KEY = ["run", "event", "seed_type", "seed_index"]

TREES = ["seeds", "seed_measurements", "states", "first_tracks", "candidates", "event_info"]
