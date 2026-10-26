"""Common interface that every detector in this project implements.

Both the experiments (Track A) and the LiteLLM gateway guardrail (Track B) talk to
detectors only through this interface, so the same detector code runs in both places.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Alert:
    """A suspicious-traffic report raised by a detector for one API key."""

    key: str            # API key / user id
    detector: str       # e.g. "mmd", "rate"
    score: float
    threshold: float
    n_queries: int      # queries seen for this key so far
    timestamp: float


class Detector:
    """Base class for streaming, per-key detectors (detect-only: never blocks requests)."""

    name: str = "base"

    def observe(self, key: str, query: str) -> Optional[Alert]:
        """Consume one query for one key. Return Alert if suspicious, else None."""
        raise NotImplementedError

    def reset(self, key: str) -> None:
        """Clear state for one key."""
        raise NotImplementedError
