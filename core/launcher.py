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

# Known Linux terminal emulator names / .desktop application IDs -> builder key.
_TERMINAL_ALIASES = {
    "konsole": "konsole",
    "org.kde.konsole": "konsole",
    "gnome-terminal": "gnome-terminal",
    "gnome-terminal-server": "gnome-terminal",
    "org.gnome.terminal": "gnome-terminal",
    "kgx": "kgx",
    "gnome-console": "kgx",
    "org.gnome.console": "kgx",
    "ptyxis": "ptyxis",
    "org.gnome.ptyxis": "ptyxis",
    "xfce4-terminal": "xfce4-terminal",
    "mate-terminal": "mate-terminal",
    "org.mate.terminal": "mate-terminal",
    "tilix": "tilix",
    "terminator": "terminator",
    "qterminal": "qterminal",
    "lxterminal": "lxterminal",
    "alacritty": "alacritty",
    "kitty": "kitty",
    "wezterm": "wezterm",
    "foot": "foot",
    "urxvt": "urxvt",
    "rxvt-unicode": "urxvt",
    "st": "st",
    "sakura": "sakura",
    "terminology": "terminology",
    "xterm": "xterm",
    "x-terminal-emulator": "x-terminal-emulator",
}

_LINUX_TERMINAL_FALLBACKS = [
    "ptyxis",
    "kgx",
    "gnome-terminal",
    "konsole",
    "xfce4-terminal",
    "mate-terminal",
    "tilix",
    "terminator",
    "qterminal",
    "lxterminal",
    "alacritty",
    "kitty",
    "wezterm",
    "foot",
    "urxvt",
    "st",
    "sakura",
    "terminology",
    "xterm",
    "x-terminal-emulator",
]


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


def _normalize_terminal_name(value: str | None) -> str | None:
    """Turn a $TERMINAL / gsettings / .desktop value into a builder key."""
    if not value:
        return None
    text = value.strip().strip("\"'")
    if not text:
        return None
    try:
        parts = shlex.split(text)
    except ValueError:
        parts = text.split()
    if not parts:
        return None
    token = parts[0]
    if token.startswith("-"):
        return None
    if token.endswith(".desktop"):
        token = token[: -len(".desktop")]
    token = token.rsplit("/", 1)[-1]
    key = token.lower()
    if key.endswith(".wrapper"):
        key = key[: -len(".wrapper")]
    return _TERMINAL_ALIASES.get(key, token)


def _kde_default_terminal() -> str | None:
    for tool in ("kreadconfig6", "kreadconfig5"):
        exe = shutil.which(tool)
        if exe is None:
            continue
        try:
            result = subprocess.run(
                [exe, "--file", "kdeglobals", "--group", "General", "--key", "TerminalApplication"],
                capture_output=True,
                text=True,
                timeout=3,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    try:
        lines = (config_home / "kdeglobals").read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    in_general = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_general = stripped[1:-1].strip() == "General"
        elif in_general and stripped.startswith("TerminalApplication"):
            _, _, value = stripped.partition("=")
            if value.strip():
                return value.strip()
    return None


def _gsettings_default_terminal() -> str | None:
    exe = shutil.which("gsettings")
    if exe is None:
        return None
    for schema in (
        "org.gnome.desktop.default-applications.terminal",
        "org.mate.desktop.default-applications.terminal",
    ):
        try:
            result = subprocess.run(
                [exe, "get", schema, "exec"],
                capture_output=True,
                text=True,
                timeout=3,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return None


def _desktop_preferred_terminals() -> list[str]:
    desktop = (
        os.environ.get("XDG_CURRENT_DESKTOP") or os.environ.get("XDG_SESSION_DESKTOP") or ""
    ).lower()
    if "kde" in desktop:
        return ["konsole"]
    if "gnome" in desktop or "unity" in desktop:
        return ["ptyxis", "kgx", "gnome-terminal"]
    if "xfce" in desktop:
        return ["xfce4-terminal"]
    if "mate" in desktop:
        return ["mate-terminal"]
    if "cinnamon" in desktop:
        return ["gnome-terminal"]
    if "lxqt" in desktop:
        return ["qterminal"]
    if "lxde" in desktop:
        return ["lxterminal"]
    return []


def _terminal_candidates() -> list[str]:
    names: list[str] = []

    def add(value: str | None) -> None:
        name = _normalize_terminal_name(value)
        if name and name not in names:
            names.append(name)

    add(os.environ.get("TERMINAL"))
    add(_kde_default_terminal())
    add(_gsettings_default_terminal())
    for name in _desktop_preferred_terminals():
        add(name)
    for name in _LINUX_TERMINAL_FALLBACKS:
        add(name)
    return names


def _terminal_argv(name: str, cwd: Path, argv: list[str]) -> list[str]:
    script = _shell_script(cwd, argv)
    if name == "konsole":
        return ["konsole", "--workdir", str(cwd), "-e", "sh", "-c", script]
    if name == "gnome-terminal":
        return ["gnome-terminal", f"--working-directory={cwd}", "--", "sh", "-c", script]
    if name == "kgx":
        return ["kgx", f"--working-directory={cwd}", "--", "sh", "-c", script]
    if name == "ptyxis":
        return ["ptyxis", "--new-window", f"--working-directory={cwd}", "--", "sh", "-c", script]
    if name == "xfce4-terminal":
        return ["xfce4-terminal", f"--working-directory={cwd}", "-x", "sh", "-c", script]
    if name == "mate-terminal":
        return ["mate-terminal", f"--working-directory={cwd}", "-x", "sh", "-c", script]
    if name == "tilix":
        return ["tilix", f"--working-directory={cwd}", "-x", "sh", "-c", script]
    if name == "terminator":
        return ["terminator", "-x", "sh", "-c", script]
    if name == "qterminal":
        return ["qterminal", "--workdir", str(cwd), "-e", "sh", "-c", script]
    if name == "lxterminal":
        return ["lxterminal", f"--working-directory={cwd}", "-e", "sh", "-c", script]
    if name == "alacritty":
        return ["alacritty", "--working-directory", str(cwd), "-e", "sh", "-c", script]
    if name == "kitty":
        return ["kitty", "--directory", str(cwd), "sh", "-c", script]
    if name == "wezterm":
        return ["wezterm", "start", "--cwd", str(cwd), "--", "sh", "-c", script]
    if name == "foot":
        return ["foot", f"--working-directory={cwd}", "sh", "-c", script]
    if name == "urxvt":
        return ["urxvt", "-cd", str(cwd), "-e", "sh", "-c", script]
    if name in ("st", "sakura", "terminology"):
        return [name, "-e", "sh", "-c", script]
    # xterm, x-terminal-emulator & unknown terminals: the script cd's itself.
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

    for name in _terminal_candidates():
        exe = shutil.which(name)
        if exe is None:
            continue
        cmd = _terminal_argv(name, cwd, argv)
        cmd[0] = exe
        _spawn(cmd, cwd=cwd)
        return
    raise OSError(
        "No terminal emulator found (install one of: "
        "ptyxis, kgx, gnome-terminal, konsole, xfce4-terminal, mate-terminal, "
        "tilix, terminator, qterminal, lxterminal, alacritty, kitty, wezterm, "
        "foot, urxvt, st, sakura, terminology, xterm)"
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


def is_interactive_tty() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def run_conversation(meta: ConversationMeta) -> int:
    """Run the owning agent in the *current* terminal (blocking, for CLI/SSH).

    Returns the agent's exit code. Zed has no terminal mode, so it falls back
    to opening the GUI thread URL.
    """
    if meta.tool_id == "zed":
        _open_zed_thread(meta.session_id)
        return 0
    argv = agent_command(meta)
    exe = shutil.which(argv[0])
    if exe is None:
        raise OSError(f"command not found in PATH: {argv[0]}")
    try:
        return subprocess.call([exe, *argv[1:]], cwd=str(_working_dir(meta)))
    except OSError as exc:
        raise OSError(str(exc)) from exc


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
