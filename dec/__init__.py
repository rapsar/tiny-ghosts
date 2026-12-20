"""Decisions API detection stage (v2 stage 2).

Probabilistic image-level firefly detection using OpenAI's Decisions API
(POST /v1/decisions, model gpt-6-luna).  Builds on the tgpre preprocessing
database: selects target images, constructs spatial + temporal context,
submits grouped questions, and persists probabilities in SQLite.

Modules:
  config          TOML configuration + detection identity hashing
  client          stdlib HTTP client for /v1/decisions (retries, backoff)
  representations image representations (original / contrast / dilated / ...)
  questions       request payload construction (predicate / choice / both)
  context         shared input + per-target temporal context construction
  references      daylight / twilight reference selection
  persistence     SQLite schema migration + detection storage
  runner          selection, grouping, execution, dry-run, resume, budget
  usage           cost estimation and reporting
"""

__version__ = "0.1.0"
