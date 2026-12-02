"""Чтение локального JSON-экспорта Telegram Desktop."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath


_MEDIA_TYPES = ("voice_message", "video_message")
_VOICE_SUFFIXES = {".ogg", ".oga", ".opus", ".m4a", ".aac", ".wav", ".mp3"}
_ROUND_SUFFIXES = {".mp4", ".webm", ".m4v", ".mov"}
_PEER_TYPES = {
    "personal_chat": "user",
    "bot_chat": "user",
    "private_group": "group",
    "private_supergroup": "channel",
    "public_supergroup": "channel",
    "private_channel": "channel",
    "public_channel": "channel",
}


@dataclass(frozen=True, slots=True)
class Chat:
    key: str
    id: int | str | None
    name: str | None
    messages: list[dict]


def load_export(source: Path) -> list[Chat]:
    """Открывает экспорт одного чата или полный экспорт аккаунта."""
    try:
        with source.open(encoding="utf-8-sig") as file:
            document = json.load(file)
    except OSError as error:
        raise ValueError(f"Не удалось открыть файл экспорта Telegram: {source}") from error
    except UnicodeError as error:
        raise ValueError("Экспорт Telegram должен быть в кодировке UTF-8") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Некорректный JSON: строка {error.lineno}, столбец {error.colno}") from error

    used_keys: dict[str, int] = {}
    chats = []
    for number, record in enumerate(_chat_records(document), 1):
        if not isinstance(record, dict):
            raise ValueError(f"Чат №{number}: ожидался объект Telegram")
        messages = record.get("messages")
        if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
            raise ValueError(f"Чат №{number}: ожидался список объектов сообщений")
        identifier = record.get("id")
        if identifier is not None and type(identifier) not in (int, str):
            raise ValueError(f"Чат №{number}: ID должен быть числом или строкой")
        name = record.get("name")
        if name is not None and not isinstance(name, str):
            raise ValueError(f"Чат №{number}: название должно быть строкой")

        kind = record.get("type")
        peer = _PEER_TYPES.get(kind, kind) if isinstance(kind, str) else None
        identity = ["id", peer, str(identifier)] if identifier is not None else ["name", peer, name]
        payload = json.dumps(identity, separators=(",", ":")).encode("ascii")
        fingerprint = hashlib.sha256(payload).hexdigest()
        occurrence = used_keys.get(fingerprint, 0) + 1
        used_keys[fingerprint] = occurrence
        key = fingerprint if occurrence == 1 else f"{fingerprint}:{occurrence}"
        chats.append(Chat(key, identifier, name, messages))
    return chats


def _chat_records(document: object) -> list:
    if not isinstance(document, dict):
        raise ValueError("Экспорт Telegram должен содержать объект JSON")
    if "messages" in document:
        return [document]

    result = []
    found_section = False
    for name in ("chats", "left_chats"):
        if name not in document:
            continue
        section = document[name]
        if not isinstance(section, dict) or not isinstance(section.get("list"), list):
            raise ValueError(f"В экспорте Telegram ожидался список {name}.list")
        found_section = True
        result.extend(section["list"])
    if not found_section:
        raise ValueError("Экспорт Telegram должен содержать messages или chats.list")
    return result


def flatten_text(value: object) -> str:
    """Собирает видимый текст, сохраняя символы и пробелы исходного сообщения."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(flatten_text(part) for part in value)
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, (str, list)):
            return flatten_text(text)
        # У ссылки с подписью берём только видимый текст, если он был в экспорте.
        href = value.get("href")
        if value.get("type") == "link" and isinstance(href, str):
            return href
    return ""


def media_kind(message: dict) -> str | None:
    """Определяет только голосовое сообщение или видеокружок."""
    explicit = message.get("media_type")
    if explicit in _MEDIA_TYPES:
        return explicit
    if explicit is not None and explicit != "":
        return None

    relative = _relative_path(message.get("file"))
    if relative is None:
        return None
    folders = {part.casefold() for part in relative.parts[:-1]}
    suffix = relative.suffix.casefold()
    if "voice_messages" in folders and suffix in _VOICE_SUFFIXES:
        return "voice_message"
    if folders & {"round_video_messages", "video_messages"} and suffix in _ROUND_SUFFIXES:
        return "video_message"
    return None


def _relative_path(value: object) -> PureWindowsPath | None:
    if not isinstance(value, str) or not value or ":" in value or "\x00" in value:
        return None
    relative = PureWindowsPath(value)
    if relative.anchor or not relative.parts or any(part.endswith((" ", ".")) for part in relative.parts):
        return None
    return relative


def resolve_media(root: Path, relative: object) -> Path | None:
    """Возвращает существующий файл только внутри каталога экспорта."""
    path = _relative_path(relative)
    if path is None:
        return None
    try:
        directory = root.resolve(strict=True)
        if not directory.is_dir():
            return None
        file = directory.joinpath(*path.parts).resolve(strict=True)
        # Проверяем реальный путь после раскрытия символических ссылок и junction.
        return file if file.is_relative_to(directory) and file.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None
