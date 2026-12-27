from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from core.adapters.qwen_code import QwenCodeAdapter
from core.models import ConversationDraft, Message

FIXTURES = Path(__file__).parent / "fixtures"


class QwenCodeAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        chats_dir = self.tmp / "projects" / "-tmp-qwen-sample-project" / "chats"
        chats_dir.mkdir(parents=True)
        shutil.copy(FIXTURES / "qwen_sample.jsonl", chats_dir / "qwen-sample-session.jsonl")
        self.adapter = QwenCodeAdapter(base_dir=self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_list_conversations_skips_system_telemetry_and_corrupt_line(self):
        convs = list(self.adapter.list_conversations())
        self.assertEqual(len(convs), 1)
        meta = convs[0]
        self.assertEqual(meta.message_count, 3)  # 2 user + 1 assistant, system+corrupt excluded
        self.assertEqual(meta.project_path, "/tmp/qwen-sample-project")

    def test_load_conversation_normalizes_model_role_and_detects_tool_call(self):
        meta = next(iter(self.adapter.list_conversations()))
        messages = self.adapter.load_conversation(meta)
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[1].role, "assistant")  # "model" normalized to "assistant"
        self.assertTrue(messages[1].has_tool_call)
        self.assertIn("thinking", messages[1].text)

    def test_missing_chats_subdir_is_skipped_gracefully(self):
        empty_project = self.tmp / "projects" / "-tmp-no-chats-project"
        empty_project.mkdir(parents=True)
        convs = list(self.adapter.list_conversations())
        self.assertEqual(len(convs), 1)  # unaffected by the project with no chats/ dir

    def test_delete_conversation_removes_file(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.delete_conversation(meta)
        self.assertFalse(meta.primary_file.exists())

    def test_rename_appends_custom_title_record_and_sidecar(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.rename_conversation(meta, "Νέο όνομα Qwen")
        updated = next(iter(self.adapter.list_conversations()))
        self.assertEqual(updated.title, "Νέο όνομα Qwen")
        self.assertEqual(updated.message_count, meta.message_count)

        sidecar = meta.primary_file.with_name(meta.primary_file.stem + ".title.json")
        self.assertTrue(sidecar.exists())
        doc = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(doc["displayName"], "Νέο όνομα Qwen")
        self.assertEqual(doc["source"], "manual")

        records = []
        for line in meta.primary_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # the fixture deliberately contains one corrupt line
        title_records = [r for r in records if r.get("subtype") == "custom_title"]
        self.assertEqual(len(title_records), 1)
        self.assertEqual(title_records[0]["type"], "system")
        self.assertEqual(title_records[0]["sessionId"], meta.session_id)
        self.assertEqual(title_records[0]["systemPayload"]["customTitle"], "Νέο όνομα Qwen")
        self.assertEqual(title_records[0]["systemPayload"]["titleSource"], "manual")

        # A second rename supersedes the first (latest record wins, like qwen).
        self.adapter.rename_conversation(updated, "Δεύτερο όνομα")
        final = next(iter(self.adapter.list_conversations()))
        self.assertEqual(final.title, "Δεύτερο όνομα")

    def test_title_sidecar_is_used_when_transcript_has_no_custom_title(self):
        meta = next(iter(self.adapter.list_conversations()))
        sidecar = meta.primary_file.with_name(meta.primary_file.stem + ".title.json")
        sidecar.write_text(
            json.dumps(
                {"version": 1, "displayName": "Τίτλος από sidecar", "source": "manual", "updatedAt": "2026-01-01T00:00:00Z"}
            ),
            encoding="utf-8",
        )
        refreshed = next(iter(self.adapter.list_conversations()))
        self.assertEqual(refreshed.title, "Τίτλος από sidecar")

    def test_delete_conversation_also_removes_title_sidecar(self):
        meta = next(iter(self.adapter.list_conversations()))
        self.adapter.rename_conversation(meta, "Προς διαγραφή")
        sidecar = meta.primary_file.with_name(meta.primary_file.stem + ".title.json")
        self.assertTrue(sidecar.exists())
        self.adapter.delete_conversation(meta)
        self.assertFalse(meta.primary_file.exists())
        self.assertFalse(sidecar.exists())

    def test_import_conversation_creates_native_session_and_title_sidecar(self):
        created = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        t1 = datetime(2026, 12, 27, 10, 0, 1, tzinfo=timezone.utc)
        t2 = datetime(2026, 12, 27, 10, 0, 2, tzinfo=timezone.utc)
        draft = ConversationDraft(
            title="Copied to Qwen",
            project_path="/tmp/import-qwen-workspace",
            created_at=created,
            updated_at=t2,
            messages=(
                Message("user", t1, "γεια qwen", False, {}),
                Message("assistant", t2, "απάντηση [tool_call: read_file]", True, {}),
            ),
            model="qwen3-coder-plus",
        )
        meta = self.adapter.import_conversation(draft)
        self.assertEqual(meta.tool_id, "qwen_code")
        self.assertEqual(meta.title, "Copied to Qwen")
        self.assertEqual(meta.project_path, "/tmp/import-qwen-workspace")
        self.assertEqual(meta.message_count, 2)
        self.assertEqual(
            meta.primary_file.parent,
            self.tmp / "projects" / "-tmp-import-qwen-workspace" / "chats",
        )
        self.assertEqual(meta.primary_file.name, f"{meta.session_id}.jsonl")
        convs = {c.session_id: c for c in self.adapter.list_conversations()}
        self.assertIn(meta.session_id, convs)
        loaded = self.adapter.load_conversation(convs[meta.session_id])
        self.assertEqual([m.role for m in loaded], ["user", "assistant"])
        self.assertEqual([m.text for m in loaded], ["γεια qwen", "απάντηση [tool_call: read_file]"])
        sidecar = meta.primary_file.with_name(meta.primary_file.stem + ".title.json")
        self.assertTrue(sidecar.exists())
        self.assertEqual(json.loads(sidecar.read_text(encoding="utf-8"))["displayName"], "Copied to Qwen")
        records = [
            json.loads(line)
            for line in meta.primary_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        chat = [r for r in records if r.get("type") in ("user", "assistant")]
        self.assertEqual(chat[0]["sessionId"], meta.session_id)
        self.assertEqual(chat[0]["cwd"], "/tmp/import-qwen-workspace")
        self.assertIsNone(chat[0]["parentUuid"])
        self.assertEqual(chat[1]["parentUuid"], chat[0]["uuid"])
        title_record = next(r for r in records if r.get("subtype") == "custom_title")
        self.assertEqual(title_record["systemPayload"]["customTitle"], "Copied to Qwen")


if __name__ == "__main__":
    unittest.main()
