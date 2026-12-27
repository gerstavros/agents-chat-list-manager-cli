from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from core.adapters.codewhale_tui import CodewhaleTuiAdapter
from core.models import ConversationDraft, Message

FIXTURES = Path(__file__).parent / "fixtures"


class CodewhaleTuiAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        sessions_dir = self.tmp / "sessions"
        sessions_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "codewhale_sample.json", sessions_dir / "codewhale-sample-session.json")
        artifacts_dir = sessions_dir / "codewhale-sample-session" / "artifacts"
        artifacts_dir.mkdir(parents=True)
        (artifacts_dir / "note.txt").write_text("artifact placeholder", encoding="utf-8")
        self.adapter = CodewhaleTuiAdapter(base_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_list_conversations_reads_metadata_without_messages(self):
        convs = list(self.adapter.list_conversations())
        self.assertEqual(len(convs), 1)
        meta = convs[0]
        self.assertEqual(meta.title, "Sample codewhale session")
        self.assertEqual(meta.message_count, 2)
        self.assertEqual(meta.project_path, "/tmp/codewhale-sample-project")
        self.assertEqual(len(meta.sidecar_paths), 1)

    def test_load_conversation_has_no_per_message_timestamp(self):
        meta = next(iter(self.adapter.list_conversations()))
        messages = self.adapter.load_conversation(meta)
        self.assertEqual(len(messages), 2)
        self.assertTrue(all(m.timestamp is None for m in messages))
        self.assertTrue(messages[1].has_tool_call)
        self.assertIn("thinking", messages[1].text)

    def test_corrupt_session_file_is_listed_not_raised(self):
        shutil.copy(FIXTURES / "codewhale_corrupt.json", self.tmp / "sessions" / "broken-session.json")
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        self.assertIn("broken-session", convs)
        self.assertTrue(convs["broken-session"].extra.get("corrupt"))

    def test_delete_conversation_removes_file_and_artifacts_sidecar(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.delete_conversation(meta)
        self.assertFalse(meta.primary_file.exists())
        for sidecar in meta.sidecar_paths:
            self.assertFalse(sidecar.exists())

    def test_rename_updates_metadata_title_and_keeps_messages(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.rename_conversation(meta, "Νέο όνομα codewhale")
        updated = next(iter(self.adapter.list_conversations()))
        self.assertEqual(updated.title, "Νέο όνομα codewhale")
        self.assertEqual(updated.message_count, meta.message_count)
        doc = json.loads(meta.primary_file.read_text(encoding="utf-8"))
        self.assertEqual(doc["metadata"]["title"], "Νέο όνομα codewhale")
        self.assertEqual(len(doc.get("messages", [])), 2)

    def test_rename_on_corrupt_file_raises_oserror(self):
        shutil.copy(FIXTURES / "codewhale_corrupt.json", self.tmp / "sessions" / "broken-session.json")
        broken = next(c for c in self.adapter.list_conversations() if c.session_id == "broken-session")
        with self.assertRaises(OSError):
            self.adapter.rename_conversation(broken, "δεν γίνεται")

    def test_import_conversation_creates_native_session(self):
        now = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        draft = ConversationDraft(
            title="Copied από Codex",
            project_path="/tmp/workspace",
            created_at=now,
            updated_at=now,
            messages=(
                Message("user", now, "γεια", False, {}),
                Message("assistant", now, "έτοιμο [tool_call: shell]", True, {}),
            ),
            model="gpt-6-sol",
        )
        meta = self.adapter.import_conversation(draft)
        self.assertEqual(meta.tool_id, "codewhale_tui")
        self.assertEqual(meta.title, "Copied από Codex")
        self.assertEqual(meta.project_path, "/tmp/workspace")
        self.assertEqual(meta.message_count, 2)
        self.assertTrue(meta.primary_file.exists())
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        self.assertIn(meta.session_id, convs)
        messages = self.adapter.load_conversation(convs[meta.session_id])
        self.assertEqual([m.role for m in messages], ["user", "assistant"])
        self.assertEqual([m.text for m in messages], ["γεια", "έτοιμο [tool_call: shell]"])
        doc = json.loads(meta.primary_file.read_text(encoding="utf-8"))
        self.assertEqual(doc["metadata"]["workspace"], "/tmp/workspace")
        self.assertEqual(doc["metadata"]["model"], "gpt-6-sol")
        self.assertEqual(doc["metadata"]["title"], "Copied από Codex")


if __name__ == "__main__":
    unittest.main()
