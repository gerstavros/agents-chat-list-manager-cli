from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from core.adapters.claude_code import ClaudeCodeAdapter
from core.models import ConversationDraft, Message

FIXTURES = Path(__file__).parent / "fixtures"


class ClaudeCodeAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.project_dir = self.tmp / "projects" / "-tmp-sample-project"
        self.project_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "claude_sample.jsonl", self.project_dir / "claude-sample-session.jsonl")
        self.adapter = ClaudeCodeAdapter(base_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _copy_fixture(self, fixture_name: str, session_id: str):
        project_dir = self.tmp / "projects" / f"-tmp-{session_id}-project"
        project_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / fixture_name, project_dir / f"{session_id}.jsonl")

    def test_list_conversations_skips_corrupt_line_and_counts_only_chat_messages(self):
        convs = list(self.adapter.list_conversations())
        self.assertEqual(len(convs), 1)
        meta = convs[0]
        # 3 user (incl. the scaffolding caveat line) + 1 assistant, corrupt line skipped
        self.assertEqual(meta.message_count, 4)
        self.assertEqual(meta.project_path, "/tmp/sample-project")

    def test_ai_title_line_is_used_as_display_title(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.assertEqual(meta.title, "Sample Claude session about greetings")

    def test_load_conversation_flattens_tool_use_and_marks_has_tool_call(self):
        meta = next(iter(self.adapter.list_conversations()))
        messages = self.adapter.load_conversation(meta)
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[0].role, "user")  # the scaffolding caveat line
        self.assertFalse(messages[0].has_tool_call)
        self.assertTrue(messages[2].has_tool_call)  # the assistant tool_use message
        self.assertIn("tool_use", messages[2].text)

    def test_missing_base_dir_yields_nothing(self):
        adapter = ClaudeCodeAdapter(base_dir=self.tmp / "does-not-exist")
        self.assertEqual(list(adapter.list_conversations()), [])

    def test_delete_conversation_removes_file(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.assertTrue(meta.primary_file.exists())
        self.adapter.delete_conversation(meta)
        self.assertFalse(meta.primary_file.exists())

    def test_custom_title_takes_priority_over_ai_title(self):
        self._copy_fixture("claude_custom_title_sample.jsonl", "custom-title-session")
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        self.assertEqual(convs["custom-title-session"].title, "my-renamed-session")

    def test_scaffolding_only_session_falls_back_to_untitled(self):
        self._copy_fixture("claude_untitled_sample.jsonl", "untitled-session")
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        meta = convs["untitled-session"]
        # No ai-title/custom-title, and every "user" line is CLI scaffolding
        # (caveat/command-name/local-command-stdout) rather than typed text.
        self.assertEqual(meta.title, "(untitled)")

    def test_rename_appends_custom_title_record_and_updates_listing(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.rename_conversation(meta, "Νέο όνομα Claude")
        updated = next(iter(self.adapter.list_conversations()))
        self.assertEqual(updated.title, "Νέο όνομα Claude")
        self.assertEqual(updated.message_count, meta.message_count)
        last = json.loads(meta.primary_file.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(
            last,
            {"type": "custom-title", "customTitle": "Νέο όνομα Claude", "sessionId": meta.session_id},
        )

    def test_rename_handles_file_without_trailing_newline(self):
        meta = next(iter(self.adapter.list_conversations()))
        meta.primary_file.write_bytes(meta.primary_file.read_bytes().rstrip(b"\n"))
        self.adapter.rename_conversation(meta, "Χωρίς newline")
        updated = next(iter(self.adapter.list_conversations()))
        self.assertEqual(updated.title, "Χωρίς newline")
        self.assertEqual(updated.message_count, meta.message_count)

    def test_import_conversation_creates_native_claude_session(self):
        created = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 27, 10, 0, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 27, 10, 0, 2, tzinfo=timezone.utc)
        draft = ConversationDraft(
            title="Copied to Claude",
            project_path="/tmp/import-workspace",
            created_at=created,
            updated_at=t2,
            messages=(
                Message("user", t1, "γεια από codex", False, {}),
                Message("assistant", t2, "απάντηση [tool_call: shell]", True, {}),
            ),
            model="claude-sonnet-4-6",
        )
        meta = self.adapter.import_conversation(draft)
        self.assertEqual(meta.tool_id, "claude_code")
        self.assertEqual(meta.title, "Copied to Claude")
        self.assertEqual(meta.project_path, "/tmp/import-workspace")
        self.assertEqual(meta.message_count, 2)
        self.assertEqual(
            meta.primary_file.parent,
            self.tmp / "projects" / "-tmp-import-workspace",
        )
        self.assertEqual(meta.primary_file.name, f"{meta.session_id}.jsonl")
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        self.assertIn(meta.session_id, convs)
        loaded = self.adapter.load_conversation(convs[meta.session_id])
        self.assertEqual([m.role for m in loaded], ["user", "assistant"])
        self.assertEqual([m.text for m in loaded], ["γεια από codex", "απάντηση [tool_call: shell]"])
        records = [
            json.loads(line)
            for line in meta.primary_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chat = [r for r in records if r.get("type") in ("user", "assistant")]
        self.assertEqual(chat[0]["sessionId"], meta.session_id)
        self.assertEqual(chat[0]["cwd"], "/tmp/import-workspace")
        self.assertIsNone(chat[0]["parentUuid"])
        self.assertEqual(chat[1]["parentUuid"], chat[0]["uuid"])
        self.assertEqual(chat[1]["cwd"], "/tmp/import-workspace")


if __name__ == "__main__":
    unittest.main()
