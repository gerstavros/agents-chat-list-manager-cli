from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from ..models import ConversationDraft, ConversationMeta, Message


class ToolAdapter(ABC):
    tool_id: str
    display_name_key: str
    env_var: str | None = None

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir if base_dir is not None else self.default_base_dir()

    @classmethod
    @abstractmethod
    def default_base_dir(cls) -> Path:
        ...

    def is_available(self) -> bool:
        return self.base_dir.exists()

    @abstractmethod
    def list_conversations(self) -> Iterator[ConversationMeta]:
        """Yield lightweight metadata for every conversation. Must never raise,
        even if base_dir is missing or unreadable — yield nothing instead."""

    @abstractmethod
    def load_conversation(self, meta: ConversationMeta) -> list[Message]:
        ...

    @abstractmethod
    def delete_conversation(self, meta: ConversationMeta) -> None:
        ...

    def supports_rename(self) -> bool:
        """Whether this tool's storage has a native/durable title to rewrite."""
        return True

    def rename_conversation(self, meta: ConversationMeta, new_title: str) -> None:
        """Set the conversation's display title in the tool's own storage.

        Adapters override this when possible; the default keeps a future
        read-only adapter usable by returning supports_rename() == False.
        """
        raise NotImplementedError

    def supports_import(self) -> bool:
        """Whether this tool can accept a conversation created from another tool."""
        return False

    def import_conversation(self, draft: ConversationDraft) -> ConversationMeta:
        """Create a new native conversation in this tool from a draft.

        Must write a conversation the owning tool itself can list/resume (not
        only this app) and return its freshly scanned metadata.
        """
        raise NotImplementedError
