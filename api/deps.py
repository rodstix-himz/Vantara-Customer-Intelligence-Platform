"""Shared state: lazily-loaded Scorer so the API can start (and report 'degraded') before models exist."""

from __future__ import annotations

from fastapi import HTTPException

from src.serving.scorer import ArtifactsMissing, Scorer
from src.utils.config import load_config

_scorer: Scorer | None = None
_error: str | None = None


def get_scorer() -> Scorer:
    global _scorer, _error
    if _scorer is None:
        try:
            _scorer = Scorer(load_config())
            _error = None
        except ArtifactsMissing as exc:
            _error = str(exc)
            raise HTTPException(status_code=503, detail=_error) from exc
    return _scorer


def reset() -> None:
    global _scorer, _error
    _scorer, _error = None, None


def last_error() -> str | None:
    return _error
