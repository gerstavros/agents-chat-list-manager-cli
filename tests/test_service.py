from __future__ import annotations

import unittest
from datetime import datetime, timezone
from pathlib import Path

from core.adapters.base import ToolAdapter
from core.models import ConversationDraft, ConversationMeta, Message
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


class _SourceAdapter(_FakeAdapter):
    tool_id = "source"

    def __init__(self, messages: list[Message]):
        super().__init__()
        self.messages = messages

    def load_conversation(self, meta: ConversationMeta):
        return list(self.messages)


class _TargetAdapter(_FakeAdapter):
    tool_id = "target"

    def __init__(self, returned_messages: list[Message] | None = None):
        super().__init__()
        self.imported: list[ConversationDraft] = []
        self.deleted: list[str] = []
        self._returned = returned_messages

    @classmethod
    def default_base_dir(cls) -> Path:
        return Path("/nonexistent")

    def supports_import(self) -> bool:
        return True

    def import_conversation(self, draft: ConversationDraft) -> ConversationMeta:
        self.imported.append(draft)
        if self._returned is None:
            self._returned = list(draft.messages)
        return ConversationMeta(
            tool_id=self.tool_id,
            session_id="new-session",
            title=draft.title,
            project_path=draft.project_path,
            created_at=draft.created_at,
            updated_at=draft.updated_at,
            message_count=len(self._returned),
            primary_file=Path("/tmp/new-session"),
        )

    def load_conversation(self, meta: ConversationMeta):
        return list(self._returned or [])

    def delete_conversation(self, meta: ConversationMeta) -> None:
        self.deleted.append(meta.session_id)


class ServiceConvertTest(unittest.TestCase):
    def _messages(self):
        return [
            Message("user", None, "γεια", False, {}),
            Message("assistant", None, "έτοιμο", True, {}),
        ]

    def _source_meta(self) -> ConversationMeta:
        created = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        updated = datetime(2026, 1, 2, 3, 5, 0, tzinfo=timezone.utc)
        return ConversationMeta(
            tool_id="source",
            session_id="src1",
            title="Source title",
            project_path="/tmp/workspace",
            created_at=created,
            updated_at=updated,
            message_count=2,
            primary_file=Path("/tmp/src"),
            extra={"model": "model-x"},
        )

    def test_convert_passes_transcript_workspace_and_metadata_to_target(self):
        source = _SourceAdapter(self._messages())
        target = _TargetAdapter()
        service = ConversationService([source, target])
        meta = self._source_meta()
        created = service.convert(meta, "target")
        self.assertEqual(created.tool_id, "target")
        self.assertEqual(created.title, "Source title")
        self.assertEqual(created.project_path, "/tmp/workspace")
        self.assertEqual(created.session_id, "new-session")
        self.assertEqual(len(target.imported), 1)
        draft = target.imported[0]
        self.assertEqual(draft.title, "Source title")
        self.assertEqual(draft.project_path, "/tmp/workspace")
        self.assertEqual(draft.messages, tuple(self._messages()))
        self.assertEqual(draft.created_at, meta.created_at)
        self.assertEqual(draft.updated_at, meta.updated_at)
        self.assertEqual(draft.model, "model-x")
        self.assertEqual(target.deleted, [])

    def test_convert_allows_title_and_project_overrides(self):
        source = _SourceAdapter(self._messages())
        target = _TargetAdapter()
        service = ConversationService([source, target])
        created = service.convert(
            self._source_meta(), "target", title="  New title  ", project_path="/tmp/other"
        )
        self.assertEqual(created.title, "New title")
        self.assertEqual(created.project_path, "/tmp/other")
        self.assertEqual(target.imported[0].title, "New title")
        self.assertEqual(target.imported[0].project_path, "/tmp/other")

    def test_convert_rejects_empty_title_and_unsupported_target(self):
        source = _SourceAdapter(self._messages())
        service = ConversationService([source])
        with self.assertRaises(ValueError):
            service.convert(self._source_meta(), "missing")
        unsupported = _FakeAdapter()
        service = ConversationService([source, unsupported])
        with self.assertRaises(ValueError):
            service.convert(self._source_meta(), "fake")
        with self.assertRaises(ValueError):
            service.convert(self._source_meta(), "fake", title="   ")

    def test_convert_rolls_back_when_verification_fails(self):
        source = _SourceAdapter(self._messages())
        target = _TargetAdapter(returned_messages=[Message("user", None, "γεια", False, {})])
        service = ConversationService([source, target])
        with self.assertRaises(OSError):
            service.convert(self._source_meta(), "target")
        self.assertEqual(target.deleted, ["new-session"])

    def test_import_targets_lists_only_capable_adapters(self):
        source = _SourceAdapter(self._messages())
        target = _TargetAdapter()
        service = ConversationService([source, target])
        self.assertEqual([a.tool_id for a in service.import_targets()], ["target"])


if __name__ == "__main__":
    unittest.main()
