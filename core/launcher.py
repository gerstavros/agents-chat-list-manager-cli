"""Open a conversation in the tool that owns it.

CLI/TUI agents are launched in a new terminal window, in the conversation's
workspace directory; Zed is opened via its ``zed://agent/thread/<id>`` URL.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from .models import ConversationMeta

_CLI_COMMANDS = {
    "claude_code": ("claude", "--resume"),
    "codex": ("codex", "resume"),
    "qwen_code": ("qwen", "--resume"),
    "codewhale_tui": ("codewhale", "resume"),
    "opencode": ("opencode", "--session"),
}


def zed_thread_url(session_id: str) -> str:
    return f"zed://agent/thread/{session_id}"


def agent_command(meta: ConversationMeta) -> list[str]:
    """Argv used to resume a CLI/TUI conversation in its own agent."""
    prefix = _CLI_COMMANDS.get(meta.tool_id)
    if prefix is None:
        raise ValueError(f"opening in agent is not supported for {meta.tool_id}")
    return [*prefix, meta.session_id]


def _child_env() -> dict[str, str]:
    """Environment for a spawned app, stripped of PyInstaller's runtime hooks.

    A frozen PyInstaller app exports LD_LIBRARY_PATH/TCL_LIBRARY/TK_LIBRARY and
    _PYI_* pointing into its temporary _MEI bundle. Passing those to an
    external GUI app (e.g. konsole) makes it load the bundle's old Qt/libs and
    fail silently, so the terminal window never appears. Restore the saved
    *_ORIG values when present, otherwise drop them.
    """
    env = dict(os.environ)
    for var in (
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "TCL_LIBRARY",
        "TK_LIBRARY",
        "PYTHONHOME",
        "PYTHONPATH",
    ):
        orig_key = f"{var}_ORIG"
        if orig_key in env:
            env[var] = env.pop(orig_key)
        else:
            env.pop(var, None)
    for key in list(env):
        if key.startswith("_PYI") or key.startswith("PYINSTALLER"):
            env.pop(key, None)
    return env


def _spawn(argv: list[str], cwd: Path | None = None) -> None:
    try:
        subprocess.Popen(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=_child_env(),
            start_new_session=(os.name == "posix"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise OSError(str(exc)) from exc


def _working_dir(meta: ConversationMeta) -> Path:
    if meta.project_path:
        candidate = Path(meta.project_path).expanduser()
        if candidate.is_dir():
            return candidate
    return Path.home()


def _shell_script(cwd: Path, argv: list[str]) -> str:
    """Single shell argument holding cd + exec + full argv.

    Passing the agent's flags (e.g. ``--session <id>``) as separate argv items
    after konsole's ``-e`` makes konsole's option parser swallow/derail on
    them (the window appears to hang with no child process). Embedding the
    whole command in one ``sh -c`` script argument avoids that completely.
    """
    return f"cd {shlex.quote(str(cwd))} && exec {shlex.join(argv)}"


def _terminal_argv(name: str, cwd: Path, argv: list[str]) -> list[str]:
    script = _shell_script(cwd, argv)
    if name == "konsole":
        return ["konsole", "--workdir", str(cwd), "-e", "sh", "-c", script]
    if name == "gnome-terminal":
        return ["gnome-terminal", f"--working-directory={cwd}", "--", "sh", "-c", script]
    if name == "kgx":
        return ["kgx", f"--working-directory={cwd}", "--", "sh", "-c", script]
    if name == "xfce4-terminal":
        return ["xfce4-terminal", f"--working-directory={cwd}", "-x", "sh", "-c", script]
    if name == "alacritty":
        return ["alacritty", "--working-directory", str(cwd), "-e", "sh", "-c", script]
    if name == "kitty":
        return ["kitty", "--directory", str(cwd), "sh", "-c", script]
    if name == "wezterm":
        return ["wezterm", "start", "--cwd", str(cwd), "--", "sh", "-c", script]
    if name == "foot":
        return ["foot", f"--working-directory={cwd}", "sh", "-c", script]
    # xterm & misc wrappers have no working-directory flag; the script cd's.
    return [name, "-e", "sh", "-c", script]


def _launch_in_terminal(cwd: Path, argv: list[str]) -> None:
    if sys.platform == "darwin":
        osascript = shutil.which("osascript")
        if osascript is None:
            raise OSError("osascript not found; cannot open Terminal")
        script = f"cd {shlex.quote(str(cwd))} && exec {shlex.join(argv)}"
        escaped = script.replace("\\", "\\\\").replace('"', '\\"')
        _spawn(
            [
                osascript,
                "-e",
                f'tell application "Terminal" to do script "{escaped}"',
                "-e",
                'tell application "Terminal" to activate',
            ]
        )
        return
    if sys.platform == "win32":
        _spawn(["cmd", "/c", "start", "cmd", "/k", *argv], cwd=cwd)
        return

    order = [
        "konsole",
        "gnome-terminal",
        "kgx",
        "xfce4-terminal",
        "alacritty",
        "kitty",
        "wezterm",
        "foot",
        "xterm",
        "x-terminal-emulator",
    ]
    for name in order:
        exe = shutil.which(name)
        if exe is None:
            continue
        cmd = _terminal_argv(name, cwd, argv)
        cmd[0] = exe
        _spawn(cmd, cwd=cwd)
        return
    raise OSError(
        "No terminal emulator found (install one of: "
        "konsole, gnome-terminal, xfce4-terminal, alacritty, kitty, wezterm, foot, xterm)"
    )


def _open_zed_thread(session_id: str) -> None:
    url = zed_thread_url(session_id)
    if sys.platform == "win32":
        try:
            os.startfile(url)  # type: ignore[attr-defined]
        except OSError as exc:
            raise OSError(str(exc)) from exc
        return
    if sys.platform == "darwin":
        opener = shutil.which("open")
        _spawn([opener or "open", url])
        return
    opener = shutil.which("xdg-open")
    if opener is not None:
        _spawn([opener, url])
        return
    for candidate in ("zed", "zeditor"):
        exe = shutil.which(candidate)
        if exe is not None:
            _spawn([exe, url])
            return
    raise OSError("xdg-open (or zed/zeditor) not found; cannot open Zed thread")


def open_conversation(meta: ConversationMeta) -> None:
    """Open the given conversation in its owning agent (terminal or GUI)."""
    if meta.tool_id == "zed":
        _open_zed_thread(meta.session_id)
        return
    argv = agent_command(meta)
    exe = shutil.which(argv[0])
    if exe is None:
        raise OSError(f"command not found in PATH: {argv[0]}")
    _launch_in_terminal(_working_dir(meta), [exe, *argv[1:]])
