from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def parse_iso8601(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def to_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso8601(dt: datetime | None) -> str:
    """Format a timestamp as UTC ISO-8601 with milliseconds and a Z suffix."""
    if dt is None:
        dt = datetime.now(timezone.utc)
    dt = to_utc(dt)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def derive_title_from_text(text: str, max_len: int = 60) -> str:
    flat = " ".join(text.split())
    if not flat:
        return "(untitled)"
    return (flat[:max_len] + "…") if len(flat) > max_len else flat


@dataclass(frozen=True)
class ConversationMeta:
    tool_id: str
    session_id: str
    title: str
    project_path: str
    created_at: datetime | None
    updated_at: datetime | None
    message_count: int
    primary_file: Path
    sidecar_paths: tuple[Path, ...] = ()
    extra: dict = field(default_factory=dict)

    @property
    def iid(self) -> str:
        return f"{self.tool_id}:{self.session_id}"


@dataclass(frozen=True)
class Message:
    role: str
    timestamp: datetime | None
    text: str
    has_tool_call: bool
    raw: dict


@dataclass(frozen=True)
class ConversationDraft:
    """Tool-agnostic transcript handed to an adapter's importer."""

    title: str
    project_path: str
    created_at: datetime | None
    updated_at: datetime | None
    messages: tuple[Message, ...]
    model: str | None = None
