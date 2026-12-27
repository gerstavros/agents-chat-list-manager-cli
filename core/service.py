from __future__ import annotations

import logging
from dataclasses import replace

from .adapters.base import ToolAdapter
from .models import ConversationDraft, ConversationMeta, Message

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

    def import_targets(self) -> list[ToolAdapter]:
        """Adapters that can receive a conversation copied from another tool."""
        return [a for a in self._adapters.values() if a.supports_import()]

    def convert(
        self,
        meta: ConversationMeta,
        target_tool_id: str,
        *,
        title: str | None = None,
        project_path: str | None = None,
    ) -> ConversationMeta:
        """Copy a conversation into another tool's native storage.

        The source conversation is left untouched. The new conversation is
        verified by re-reading it through the target adapter; if that fails it
        is deleted again (best-effort rollback) and an OSError is raised.
        """
        source = self._adapters.get(meta.tool_id)
        if source is None:
            raise ValueError(f"unknown source tool: {meta.tool_id}")
        target = self._adapters.get(target_tool_id)
        if target is None:
            raise ValueError(f"unknown target tool: {target_tool_id}")
        if not target.supports_import():
            raise ValueError(f"copying to {target_tool_id} is not supported")

        new_title = (title if title is not None else meta.title).strip()
        if not new_title:
            raise ValueError("title must not be empty")
        new_project = meta.project_path if project_path is None else project_path.strip()

        messages = source.load_conversation(meta)
        model = meta.extra.get("model") if isinstance(meta.extra, dict) else None
        draft = ConversationDraft(
            title=new_title,
            project_path=new_project,
            created_at=meta.created_at,
            updated_at=meta.updated_at,
            messages=tuple(messages),
            model=model if isinstance(model, str) else None,
        )

        created = target.import_conversation(draft)
        try:
            reloaded = target.load_conversation(created)
            if len(reloaded) != len(messages):
                raise OSError(
                    f"verification failed: wrote {len(messages)} messages, "
                    f"target returned {len(reloaded)}"
                )
            expected_texts = [m.text for m in messages]
            actual_texts = [m.text for m in reloaded]
            if expected_texts != actual_texts:
                raise OSError("verification failed: transcript text does not match")
        except Exception:
            try:
                target.delete_conversation(created)
            except Exception:
                logger.warning(
                    "Could not roll back failed %s import %s",
                    target_tool_id,
                    created.session_id,
                    exc_info=True,
                )
            raise
        return created
