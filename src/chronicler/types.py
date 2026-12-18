"""Shared identifier type used by source and search schemas."""

from __future__ import annotations

from typing import Annotated

from pydantic import StringConstraints

SLUG_PATTERN = r"^[a-z][a-z0-9_]{2,39}$"
Slug = Annotated[str, StringConstraints(pattern=SLUG_PATTERN)]
