from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest import mock

from core.launcher import _child_env, _shell_script, _terminal_argv, agent_command, zed_thread_url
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

    def test_child_env_strips_pyinstaller_bundle_variables(self):
        fake = {
            "PATH": "/usr/bin",
            "LD_LIBRARY_PATH": "/tmp/_MEI123",
            "TCL_LIBRARY": "/tmp/_MEI123/_tcl_data",
            "TK_LIBRARY": "/tmp/_MEI123/_tk_data",
            "_PYI_APPLICATION_HOME_DIR": "/tmp/_MEI123",
            "_PYI_ARCHIVE_FILE": "/x/app",
            "PYINSTALLER_RESET_ENVIRONMENT": "1",
            "PYTHONPATH": "/weird",
            "HOME": "/home/user",
        }
        with mock.patch.dict(os.environ, fake, clear=True):
            env = _child_env()
        self.assertEqual(env.get("PATH"), "/usr/bin")
        self.assertEqual(env.get("HOME"), "/home/user")
        for key in (
            "LD_LIBRARY_PATH",
            "TCL_LIBRARY",
            "TK_LIBRARY",
            "_PYI_APPLICATION_HOME_DIR",
            "_PYI_ARCHIVE_FILE",
            "PYINSTALLER_RESET_ENVIRONMENT",
            "PYTHONPATH",
        ):
            self.assertNotIn(key, env)

    def test_child_env_restores_original_library_path_when_present(self):
        fake = {
            "LD_LIBRARY_PATH": "/tmp/_MEI123",
            "LD_LIBRARY_PATH_ORIG": "/opt/lib",
        }
        with mock.patch.dict(os.environ, fake, clear=True):
            env = _child_env()
        self.assertEqual(env.get("LD_LIBRARY_PATH"), "/opt/lib")
        self.assertNotIn("LD_LIBRARY_PATH_ORIG", env)

    def test_terminal_command_embeds_tool_flags_in_one_shell_script_arg(self):
        cwd = Path("/tmp/ws with space")
        argv = ["/usr/bin/opencode", "--session", "ses_123"]
        script = _shell_script(cwd, argv)
        self.assertIn("cd '/tmp/ws with space' && exec /usr/bin/opencode --session ses_123", script)
        cmd = _terminal_argv("konsole", cwd, argv)
        self.assertEqual(cmd[:6], ["konsole", "--workdir", str(cwd), "-e", "sh", "-c"])
        self.assertEqual(cmd[6], script)
        # no separate '--session' argv item that konsole's parser could see
        self.assertNotIn("--session", cmd)
        self.assertNotIn("ses_123", cmd)


if __name__ == "__main__":
    unittest.main()
