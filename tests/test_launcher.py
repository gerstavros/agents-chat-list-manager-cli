from __future__ import annotations

import unittest
from pathlib import Path

from core.launcher import agent_command, zed_thread_url
from core.models import ConversationMeta


def _meta(tool_id: str, session_id: str = "sid-123", project: str = "/tmp/project") -> ConversationMeta:
    return ConversationMeta(
        tool_id=tool_id,
        session_id=session_id,
        title="T",
        project_path=project,
        created_at=None,
        updated_at=None,
        message_count=1,
        primary_file=Path("/tmp/file"),
    )


class LauncherCommandsTest(unittest.TestCase):
    def test_cli_agent_commands_resume_the_session_id(self):
        cases = {
            "claude_code": ["claude", "--resume", "sid-123"],
            "codex": ["codex", "resume", "sid-123"],
            "qwen_code": ["qwen", "--resume", "sid-123"],
            "codewhale_tui": ["codewhale", "resume", "sid-123"],
            "opencode": ["opencode", "--session", "sid-123"],
        }
        for tool_id, expected in cases.items():
            with self.subTest(tool_id=tool_id):
                self.assertEqual(agent_command(_meta(tool_id)), expected)

    def test_zed_uses_thread_url_and_agent_command_rejects_zed(self):
        self.assertEqual(zed_thread_url("thread-1"), "zed://agent/thread/thread-1")
        with self.assertRaises(ValueError):
            agent_command(_meta("zed"))

    def test_unknown_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            agent_command(_meta("unknown"))


if __name__ == "__main__":
    unittest.main()
