from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from core.adapters.qwen_code import QwenCodeAdapter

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


if __name__ == "__main__":
    unittest.main()
