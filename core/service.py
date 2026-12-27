from __future__ import annotations

import logging
from dataclasses import replace

from .adapters.base import ToolAdapter
from .models import ConversationMeta, Message

logger = logging.getLogger(__name__)


class ConversationService:
    def __init__(self, adapters: list[ToolAdapter]):
        self._adapters = {a.tool_id: a for a in adapters}

    def adapters(self) -> list[ToolAdapter]:
        return list(self._adapters.values())

    def list_all(self) -> list[ConversationMeta]:
        results: list[ConversationMeta] = []
        for adapter in self._adapters.values():
            try:
                results.extend(adapter.list_conversations())
            except Exception:
                logger.exception("Adapter %s failed to list conversations", adapter.tool_id)
                continue
        return results

    def load(self, meta: ConversationMeta) -> list[Message]:
        return self._adapters[meta.tool_id].load_conversation(meta)

    def delete(self, meta: ConversationMeta) -> None:
        self._adapters[meta.tool_id].delete_conversation(meta)

    def supports_rename(self, meta: ConversationMeta) -> bool:
        adapter = self._adapters.get(meta.tool_id)
        return bool(adapter is not None and adapter.supports_rename())

    def rename(self, meta: ConversationMeta, new_title: str) -> ConversationMeta:
        title = new_title.strip()
        if not title:
            raise ValueError("title must not be empty")
        adapter = self._adapters.get(meta.tool_id)
        if adapter is None:
            raise ValueError(f"unknown tool: {meta.tool_id}")
        if not adapter.supports_rename():
            raise ValueError(f"renaming is not supported for {meta.tool_id}")
        adapter.rename_conversation(meta, title)
        return replace(meta, title=title)
