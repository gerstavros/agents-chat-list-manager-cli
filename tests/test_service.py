from __future__ import annotations

import unittest
from pathlib import Path

from core.adapters.base import ToolAdapter
from core.models import ConversationMeta
from core.service import ConversationService


class _FakeAdapter(ToolAdapter):
    tool_id = "fake"
    display_name_key = "tool.fake"

    def __init__(self, can_rename: bool = True):
        super().__init__(base_dir=Path("/nonexistent"))
        self._can_rename = can_rename
        self.renamed: list[str] = []

    @classmethod
    def default_base_dir(cls) -> Path:
        return Path("/nonexistent")

    def supports_rename(self) -> bool:
        return self._can_rename

    def list_conversations(self):
        return iter(())

    def load_conversation(self, meta: ConversationMeta):
        return []

    def delete_conversation(self, meta: ConversationMeta) -> None:
        pass

    def rename_conversation(self, meta: ConversationMeta, new_title: str) -> None:
        self.renamed.append(new_title)


def _meta() -> ConversationMeta:
    return ConversationMeta(
        tool_id="fake",
        session_id="s1",
        title="Old title",
        project_path="/tmp",
        created_at=None,
        updated_at=None,
        message_count=1,
        primary_file=Path("/tmp/x"),
    )


class ServiceRenameTest(unittest.TestCase):
    def test_rename_strips_title_and_returns_updated_meta(self):
        adapter = _FakeAdapter()
        service = ConversationService([adapter])
        updated = service.rename(_meta(), "  New title  ")
        self.assertEqual(adapter.renamed, ["New title"])
        self.assertEqual(updated.title, "New title")
        self.assertEqual(updated.session_id, "s1")

    def test_rename_rejects_empty_title_without_calling_adapter(self):
        adapter = _FakeAdapter()
        service = ConversationService([adapter])
        with self.assertRaises(ValueError):
            service.rename(_meta(), "   ")
        self.assertEqual(adapter.renamed, [])

    def test_rename_unsupported_adapter_raises(self):
        adapter = _FakeAdapter(can_rename=False)
        service = ConversationService([adapter])
        self.assertFalse(service.supports_rename(_meta()))
        with self.assertRaises(ValueError):
            service.rename(_meta(), "New title")
        self.assertEqual(adapter.renamed, [])


if __name__ == "__main__":
    unittest.main()
