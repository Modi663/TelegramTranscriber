"""Обработка архива с контрольными точками и запись двух выгрузок."""

from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from .archive import Chat, flatten_text, load_export, media_kind, resolve_media
from .recognizer import FasterWhisper, ModelUnavailable, NoAudioError, UNINTELLIGIBLE


VOICE_JSON = "voice_transcriptions.json"
MESSAGES_JSON = "messages.json"
STATE_DIR = ".transcription-state"
FAILURES = {"missing", "no_audio", "error"}


@dataclass(frozen=True)
class Config:
    source: Path
    output: Path | None = None
    model: str = "large-v3-turbo"
    device: str = "cpu"
    language: str | None = None
    offline: bool = False
    limit: int | None = None


@dataclass(frozen=True)
class Progress:
    done: int
    total: int
    reused: int
    failed: int


@dataclass(frozen=True)
class Report:
    output_dir: Path
    done: int
    total: int
    reused: int
    failed: int
    stopped: bool


@dataclass(frozen=True)
class Transcription:
    status: str
    text: str | None = None


@contextmanager
def lock_output(state: Path):
    # Блокировка освобождается ОС даже после аварийного завершения процесса.
    with (state / "run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            acquire = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            acquire = lambda: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(lock, fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as error:
            raise ValueError("Эта папка уже используется запущенной расшифровкой.") from error
        try:
            yield
        finally:
            release()


def prepare_database(database: sqlite3.Connection, source: Path, output: Path) -> None:
    with database:
        database.execute("CREATE TABLE IF NOT EXISTS export (id INTEGER PRIMARY KEY CHECK(id = 1), source TEXT NOT NULL)")
        database.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, status TEXT NOT NULL, text TEXT)")
        binding = database.execute("SELECT source FROM export WHERE id = 1").fetchone()
        canonical = os.path.normcase(str(source))
        if binding is not None and binding[0] == canonical:
            return
        if binding is not None or any((output / name).exists() for name in (VOICE_JSON, MESSAGES_JSON)):
            raise ValueError("Выходная папка содержит другую выгрузку. Выберите новую папку.")
        database.execute("INSERT INTO export (id, source) VALUES (1, ?)", (canonical,))


def cache_key(chat: Chat, message: dict, kind: str, path: Path, config: Config) -> str:
    info = path.stat()
    identity = [chat.key, message.get("id"), kind, str(path), info.st_size, info.st_mtime_ns,
                config.model, config.language]
    return sha256(json.dumps(identity, ensure_ascii=True).encode("utf-8")).hexdigest()


def compact_message(message: dict, kind: str | None, result: Transcription | None) -> dict:
    entry = {
        "id": message.get("id"),
        "type": kind or message.get("media_type") or message.get("type") or "message",
    }
    for key in ("date", "reply_to_message_id", "action"):
        if message.get(key) is not None:
            entry[key] = message[key]
    if author := message.get("from") or message.get("actor"):
        entry["from"] = author
    original = flatten_text(message.get("text", message.get("text_entities")))
    if result is None:
        entry["text"] = original
    else:
        entry.update(text=result.text, status=result.status)
        if original:
            entry["caption"] = original
    return entry


def collect(chats: list[Chat], results: dict, *, voice_only: bool) -> dict:
    sections = []
    for chat in chats:
        messages = []
        for position, message in enumerate(chat.messages):
            kind = media_kind(message)
            if not voice_only or kind == "voice_message":
                messages.append(compact_message(message, kind, results.get((chat.key, position))))
        if messages or not voice_only:
            section = {"messages": messages}
            if chat.id is not None:
                section["id"] = chat.id
            if chat.name is not None:
                section["name"] = chat.name
            sections.append(section)
    return {"chats": sections}


def write_json(path: Path, payload: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", prefix=".transcription-",
                                suffix=".tmp", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recognize_clip(recognize: Callable[[Path], str], path: Path) -> Transcription:
    try:
        text = recognize(path).strip()
    except NoAudioError:
        return Transcription("no_audio")
    except (OSError, ValueError, IndexError):
        return Transcription("error")
    if not text or text == UNINTELLIGIBLE:
        return Transcription("unintelligible", UNINTELLIGIBLE)
    return Transcription("ok", text)


def run(config: Config, *, progress: Callable[[Progress], None] | None = None,
        should_stop: Callable[[], bool] | None = None, recognizer: Callable[[Path], str] | None = None) -> Report:
    source = config.source.expanduser().resolve()
    if source.is_dir():
        source = (source / "result.json").resolve()
    output = config.output.expanduser().resolve() if config.output is not None else source.parent / "transcription"
    if config.device not in {"cpu", "cuda"} or not config.model.strip() or (config.limit is not None and config.limit < 1):
        raise ValueError("Укажите модель, устройство CPU или CUDA и положительный лимит при необходимости.")
    if any((output / name).resolve() == source for name in (VOICE_JSON, MESSAGES_JSON)):
        raise ValueError("Имя выходного файла совпадает с исходным JSON.")

    chats = load_export(source)
    jobs = [(chat, position, message, kind) for chat in chats for position, message in enumerate(chat.messages)
            if (kind := media_kind(message)) is not None]
    state = output / STATE_DIR
    state.mkdir(parents=True, exist_ok=True)
    recognize = recognizer or FasterWhisper(config.model, device=config.device, language=config.language, offline=config.offline)
    total = len(jobs)
    results = {}
    done = reused = failed = attempted = 0
    fatal = None
    if progress is not None:
        progress(Progress(done, total, reused, failed))

    with lock_output(state), closing(sqlite3.connect(state / "cache.sqlite3")) as database:
        prepare_database(database, source, output)
        for chat, position, message, kind in jobs:
            media = resolve_media(source.parent, message.get("file"))
            result = Transcription("missing")
            if media is not None:
                try:
                    key = cache_key(chat, message, kind, media, config)
                except OSError:
                    key = None
                if key is not None:
                    cached = database.execute("SELECT status, text FROM cache WHERE key = ?", (key,)).fetchone()
                    if cached is not None:
                        result = Transcription(*cached)
                        reused += 1
                    elif fatal or (should_stop is not None and should_stop()) or (
                        config.limit is not None and attempted >= config.limit
                    ):
                        result = Transcription("pending")
                    else:
                        attempted += 1
                        try:
                            result = recognize_clip(recognize, media)
                        except (ModelUnavailable, KeyboardInterrupt) as error:
                            fatal = error
                            result = Transcription("pending")
                        if result.status in {"ok", "unintelligible", "no_audio"}:
                            with database:
                                database.execute("INSERT INTO cache VALUES (?, ?, ?)", (key, result.status, result.text))
            results[chat.key, position] = result
            if result.status != "pending":
                done += 1
                failed += result.status in FAILURES
                if progress is not None:
                    progress(Progress(done, total, reused, failed))

        write_json(output / VOICE_JSON, collect(chats, results, voice_only=True))
        write_json(output / MESSAGES_JSON, collect(chats, results, voice_only=False))

    if isinstance(fatal, ModelUnavailable):
        raise fatal
    return Report(output, done, total, reused, failed, done < total)
