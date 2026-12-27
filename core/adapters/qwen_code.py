from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from ..models import (
    ConversationDraft,
    ConversationMeta,
    Message,
    derive_title_from_text,
    format_iso8601,
    parse_iso8601,
    to_utc,
)
from ..registry import register
from .base import ToolAdapter

logger = logging.getLogger(__name__)

# qwen-code appends a `type=system, subtype=custom_title` record to the
# transcript on rename and mirrors it to this sidecar for fast listing.
TITLE_SIDECAR_SUFFIX = ".title.json"


def _read_title_sidecar(session_path: Path) -> str | None:
    sidecar = session_path.with_name(session_path.stem + TITLE_SIDECAR_SUFFIX)
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("source") == "prompt":
        return None
    display = data.get("displayName")
    return display.strip() if isinstance(display, str) and display.strip() else None


def _flatten_parts(parts) -> tuple[str, bool]:
    if not isinstance(parts, list):
        return "", False
    text_parts: list[str] = []
    has_tool_call = False
    for part in parts:
        if not isinstance(part, dict):
            continue
        if "functionCall" in part:
            has_tool_call = True
            name = part.get("functionCall", {}).get("name", "?")
            text_parts.append(f"[tool_call: {name}]")
        elif part.get("thought"):
            thought_text = part.get("text", "")
            if thought_text:
                text_parts.append(f"[thinking] {thought_text}")
        elif "text" in part:
            text_parts.append(part.get("text", ""))
    return "\n".join(p for p in text_parts if p), has_tool_call


@register
class QwenCodeAdapter(ToolAdapter):
    tool_id = "qwen_code"
    display_name_key = "tool.qwen_code"
    env_var = "QWEN_HOME"

    @classmethod
    def default_base_dir(cls) -> Path:
        env = os.environ.get("QWEN_HOME")
        if env:
            return Path(env)
        home = Path.home() if os.path.expanduser("~") != "~" else Path(tempfile.gettempdir())
        return home / ".qwen"

    def list_conversations(self) -> Iterator[ConversationMeta]:
        projects_dir = self.base_dir / "projects"
        if not projects_dir.exists():
            return
        for project_dir in projects_dir.iterdir():
            chats_dir = project_dir / "chats"
            if not chats_dir.is_dir():
                continue
            for jsonl_path in chats_dir.glob("*.jsonl"):
                meta = self._scan_file(jsonl_path)
                if meta is not None:
                    yield meta

    def _scan_file(self, path: Path) -> ConversationMeta | None:
        count = 0
        first_ts = last_ts = None
        cwd = None
        first_user_text = None
        custom_title = None
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    obj_type = obj.get("type")
                    if obj_type == "system" and obj.get("subtype") == "custom_title":
                        payload = obj.get("systemPayload")
                        if isinstance(payload, dict):
                            title_value = payload.get("customTitle")
                            if isinstance(title_value, str) and title_value.strip():
                                custom_title = title_value.strip()
                        continue
                    if obj_type not in ("user", "assistant"):
                        continue
                    count += 1
                    ts = parse_iso8601(obj.get("timestamp"))
                    if ts:
                        first_ts = first_ts or ts
                        last_ts = ts
                    cwd = cwd or obj.get("cwd")
                    if obj_type == "user" and first_user_text is None:
                        text, _ = _flatten_parts(obj.get("message", {}).get("parts"))
                        if text:
                            first_user_text = text
        except OSError:
            logger.warning("Could not read %s", path, exc_info=True)
            return None

        if count == 0:
            return None

        # Same precedence as qwen-code: latest custom_title record in the
        # transcript, then the title sidecar, then the first user prompt.
        title = custom_title or _read_title_sidecar(path) or derive_title_from_text(first_user_text or "")
        return ConversationMeta(
            tool_id=self.tool_id,
            session_id=path.stem,
            title=title,
            project_path=cwd or str(path.parent.parent),
            created_at=first_ts,
            updated_at=last_ts,
            message_count=count,
            primary_file=path,
        )

    def load_conversation(self, meta: ConversationMeta) -> list[Message]:
        messages: list[Message] = []
        try:
            with meta.primary_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    obj_type = obj.get("type")
                    if obj_type not in ("user", "assistant"):
                        continue
                    message = obj.get("message", {})
                    role = "assistant" if message.get("role") == "model" else message.get("role", obj_type)
                    text, has_tool_call = _flatten_parts(message.get("parts"))
                    messages.append(
                        Message(
                            role=role,
                            timestamp=parse_iso8601(obj.get("timestamp")),
                            text=text,
                            has_tool_call=has_tool_call,
                            raw=obj,
                        )
                    )
        except OSError:
            logger.warning("Could not load %s", meta.primary_file, exc_info=True)
        return messages

    def delete_conversation(self, meta: ConversationMeta) -> None:
        meta.primary_file.unlink(missing_ok=True)
        meta.primary_file.with_name(
            meta.primary_file.stem + TITLE_SIDECAR_SUFFIX
        ).unlink(missing_ok=True)

    def rename_conversation(self, meta: ConversationMeta, new_title: str) -> None:
        """Append a `custom_title` record and mirror it to the `.title.json` sidecar.

        Matches qwen-code's own SessionService.renameSession: the transcript
        record (latest wins) is authoritative, the sidecar lets qwen's session
        list show the title without re-reading the whole JSONL.
        """
        path = meta.primary_file
        records: list[dict] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    records.append(obj)

        head = records[0] if records else {}
        parent_uuid = None
        for obj in reversed(records):
            candidate = obj.get("uuid")
            if isinstance(candidate, str) and candidate:
                parent_uuid = candidate
                break
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        record = {
            "uuid": str(uuid.uuid4()),
            "parentUuid": parent_uuid,
            "sessionId": meta.session_id,
            "timestamp": now,
            "type": "system",
            "subtype": "custom_title",
            "cwd": head.get("cwd", ""),
            "version": head.get("version"),
            "systemPayload": {"customTitle": new_title, "titleSource": "manual"},
        }
        line_bytes = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with path.open("r+b") as fh:
            fh.seek(0, 2)
            if fh.tell() > 0:
                fh.seek(-1, 2)
                if fh.read(1) != b"\n":
                    fh.write(b"\n")
            fh.write(line_bytes)

        sidecar = path.with_name(path.stem + TITLE_SIDECAR_SUFFIX)
        sidecar_tmp = sidecar.with_name(sidecar.name + ".tmp")
        sidecar_tmp.write_text(
            json.dumps(
                {
                    "version": 1,
                    "displayName": new_title,
                    "source": "manual",
                    "updatedAt": now,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(sidecar_tmp, sidecar)

    def supports_import(self) -> bool:
        return True

    @staticmethod
    def _encode_project_dir(cwd: str) -> str:
        cleaned = cwd.rstrip("/\\") or cwd
        return re.sub(r"[^A-Za-z0-9]", "-", cleaned)

    def import_conversation(self, draft: ConversationDraft) -> ConversationMeta:
        """Write a qwen-code session JSONL + title sidecar (listable/resumable)."""
        session_id = str(uuid.uuid4())
        cwd = draft.project_path.rstrip("/\\") or draft.project_path or str(Path.home())
        now = datetime.now(timezone.utc)
        created = to_utc(draft.created_at) or now
        project_dir = self.base_dir / "projects" / self._encode_project_dir(cwd)
        chats_dir = project_dir / "chats"
        chats_dir.mkdir(parents=True, exist_ok=True)
        path = chats_dir / f"{session_id}.jsonl"

        version = "0.32.0"
        lines: list[str] = []
        last_uuid: str | None = None
        for index, msg in enumerate(draft.messages):
            ts = to_utc(msg.timestamp) or (created + timedelta(seconds=index + 1))
            msg_uuid = str(uuid.uuid4())
            record = {
                "uuid": msg_uuid,
                "parentUuid": last_uuid,
                "sessionId": session_id,
                "timestamp": format_iso8601(ts),
                "type": "user" if msg.role == "user" else "assistant",
                "cwd": cwd,
                "version": version,
            }
            if msg.role == "user":
                record["message"] = {
                    "role": "user",
                    "parts": [{"text": msg.text}],
                }
            else:
                record["model"] = draft.model or "qwen3-coder-plus"
                record["message"] = {
                    "role": "model",
                    "parts": [{"text": msg.text}],
                }
            lines.append(json.dumps(record, ensure_ascii=False))
            last_uuid = msg_uuid

        title_ts = format_iso8601(now)
        title_record = {
            "uuid": str(uuid.uuid4()),
            "parentUuid": last_uuid,
            "sessionId": session_id,
            "timestamp": title_ts,
            "type": "system",
            "subtype": "custom_title",
            "cwd": cwd,
            "version": version,
            "systemPayload": {"customTitle": draft.title, "titleSource": "manual"},
        }
        lines.append(json.dumps(title_record, ensure_ascii=False))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        sidecar = path.with_name(path.stem + TITLE_SIDECAR_SUFFIX)
        sidecar_tmp = sidecar.with_name(sidecar.name + ".tmp")
        sidecar_tmp.write_text(
            json.dumps(
                {
                    "version": 1,
                    "displayName": draft.title,
                    "source": "manual",
                    "updatedAt": title_ts,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(sidecar_tmp, sidecar)

        meta = self._scan_file(path)
        if meta is None:
            raise OSError(f"could not create qwen-code session at {path}")
        return meta
