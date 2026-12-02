"""Окно приложения и аргументы командной строки."""

import argparse
from pathlib import Path
import signal
import sqlite3
import sys
from threading import Event

from .pipeline import Config, Progress, run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Расшифровка голосовых и кружков из экспорта Telegram Desktop.")
    parser.add_argument("source", nargs="?", type=Path, help="Путь к result.json или каталогу экспорта. Без пути откроется окно.")
    parser.add_argument("--output", type=Path, help="Выходной каталог. По умолчанию transcription рядом с result.json.")
    parser.add_argument("--model", default="large-v3-turbo", help="Модель faster-whisper или путь к её локальной папке.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Устройство распознавания.")
    parser.add_argument("--language", help="Код языка, например ru. По умолчанию определяется автоматически.")
    parser.add_argument("--offline", action="store_true", help="Использовать только доступные локально веса модели.")
    parser.add_argument("--limit", type=int, help="Обработать не более N новых файлов за запуск.")
    options = parser.parse_args(argv)
    if options.source is None:
        from .gui import launch

        launch()
        return 0

    stop = Event()

    def stop_after_file(_signum, _frame):
        if not stop.is_set():
            print("Остановка после текущего файла…", file=sys.stderr, flush=True)
        stop.set()

    def show(progress: Progress):
        if progress.done in (0, progress.total) or progress.done % 10 == 0:
            print(f"{progress.done}/{progress.total} · из кэша {progress.reused} · с проблемами {progress.failed}",
                  file=sys.stderr, flush=True)

    previous = signal.signal(signal.SIGINT, stop_after_file)
    try:
        report = run(Config(**vars(options)), progress=show, should_stop=stop.is_set)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        print(f"Расшифровка остановлена: {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    print(f"{report.done}/{report.total} · из кэша {report.reused} · с проблемами {report.failed}")
    if report.stopped:
        print("Частичная выгрузка сохранена. Повторите команду, чтобы продолжить.")
    print(report.output_dir)
    return 130 if stop.is_set() else 0


if __name__ == "__main__":
    raise SystemExit(main())
