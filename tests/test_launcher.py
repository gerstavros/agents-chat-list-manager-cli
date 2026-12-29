from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.launcher import (
    _child_env,
    _kde_default_terminal,
    _normalize_terminal_name,
    _shell_script,
    _terminal_argv,
    _terminal_candidates,
    agent_command,
    run_conversation,
    zed_thread_url,
)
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

    def test_normalize_terminal_names_from_env_gsettings_and_desktop_ids(self):
        self.assertEqual(_normalize_terminal_name("'kgx'"), "kgx")
        self.assertEqual(_normalize_terminal_name('"gnome-terminal"'), "gnome-terminal")
        self.assertEqual(_normalize_terminal_name("org.gnome.Ptyxis.desktop"), "ptyxis")
        self.assertEqual(_normalize_terminal_name("org.kde.konsole"), "konsole")
        self.assertEqual(_normalize_terminal_name("/usr/bin/kitty --single-instance"), "kitty")
        self.assertEqual(_normalize_terminal_name("gnome-terminal.wrapper"), "gnome-terminal")
        self.assertIsNone(_normalize_terminal_name(""))

    def test_terminal_candidates_prefer_env_then_desktop_default(self):
        with (
            mock.patch.dict(os.environ, {"TERMINAL": "kitty", "XDG_CURRENT_DESKTOP": "KDE"}, clear=True),
            mock.patch("core.launcher._kde_default_terminal", return_value="org.kde.konsole"),
            mock.patch("core.launcher._gsettings_default_terminal", return_value=None),
        ):
            names = _terminal_candidates()
        self.assertEqual(names[0], "kitty")
        self.assertEqual(names[1], "konsole")
        self.assertIn("x-terminal-emulator", names)

    def test_kde_default_terminal_parsed_from_kdeglobals_when_tools_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "kdeglobals"
            cfg.write_text("[General]\nTerminalApplication=xfce4-terminal\n", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}, clear=True),
                mock.patch("core.launcher.shutil.which", return_value=None),
            ):
                self.assertEqual(_kde_default_terminal(), "xfce4-terminal")

    def test_run_conversation_runs_agent_in_current_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta = _meta("claude_code", session_id="abc", project=tmp)
            with (
                mock.patch("core.launcher.shutil.which", return_value="/usr/bin/claude"),
                mock.patch("core.launcher.subprocess.call", return_value=7) as call,
            ):
                rc = run_conversation(meta)
        self.assertEqual(rc, 7)
        call.assert_called_once_with(["/usr/bin/claude", "--resume", "abc"], cwd=tmp)


if __name__ == "__main__":
    unittest.main()
