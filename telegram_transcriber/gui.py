"""Окно локальной расшифровки экспорта Telegram."""

import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, messagebox, ttk

from .pipeline import Config, Progress, Report, run


def _transcribe(config: Config, events: Queue[Progress | Report | Exception], stop: Event) -> None:
    try:
        report = run(config, progress=events.put, should_stop=stop.is_set)
    except Exception as error:
        events.put(error)
    else:
        events.put(report)


class TranscriberWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.worker: Thread | None = None
        self.stop_requested = Event()
        self.events: Queue[Progress | Report | Exception] = Queue()
        self.output_dir: Path | None = None
        self.closing = False

        self.source = tk.StringVar(master=root)
        self.output = tk.StringVar(master=root)
        self.model = tk.StringVar(master=root, value="large-v3-turbo")
        self.device = tk.StringVar(master=root, value="cpu")
        self.language = tk.StringVar(master=root, value="Авто")
        self.offline = tk.BooleanVar(master=root)
        self.status = tk.StringVar(master=root, value="Выберите экспорт Telegram.")
        self.counters = tk.StringVar(master=root)
        self.inputs: list[ttk.Widget] = []

        root.title("Расшифровка Telegram")
        root.geometry("760x450")
        root.minsize(620, 420)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        root.protocol("WM_DELETE_WINDOW", self.close)

        content = ttk.Frame(root, padding=20)
        content.grid(row=0, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.rowconfigure(2, weight=1)

        ttk.Label(content, text="Расшифровка Telegram", font=("Segoe UI", 18, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 12)
        )
        form = ttk.Frame(content)
        form.grid(row=1, column=0, sticky="ew")
        form.columnconfigure(1, weight=1)

        self._path_row(form, 0, "Экспорт", self.source, [
            ("Файл…", self._browse_file),
            ("Папка…", lambda: self._browse_folder(self.source, "Папка экспорта Telegram")),
        ])
        self._path_row(form, 1, "Сохранить в", self.output, [
            ("Папка…", lambda: self._browse_folder(self.output, "Папка для результатов")),
        ])
        ttk.Label(form, text="По умолчанию — папка transcription рядом с result.json.").grid(
            row=2, column=1, columnspan=3, sticky="w", pady=(0, 4)
        )
        self._path_row(form, 3, "Модель", self.model, [
            ("Папка…", lambda: self._browse_folder(self.model, "Папка локальной модели")),
        ])

        ttk.Label(form, text="Устройство").grid(row=4, column=0, sticky="w", padx=(0, 12), pady=4)
        options = ttk.Frame(form)
        options.grid(row=4, column=1, columnspan=3, sticky="ew", pady=4)
        for title, value in (("CPU", "cpu"), ("CUDA", "cuda")):
            control = ttk.Radiobutton(options, text=title, value=value, variable=self.device)
            control.pack(side="left", padx=(0, 12))
            self.inputs.append(control)
        ttk.Label(options, text="Язык").pack(side="left", padx=(8, 6))
        language = ttk.Combobox(options, textvariable=self.language, values=("Авто", "ru", "en", "uk", "ro"), width=9)
        language.pack(side="left")
        self.inputs.append(language)

        offline = ttk.Checkbutton(form, text="Работать без сети", variable=self.offline)
        offline.grid(row=5, column=1, columnspan=3, sticky="w", pady=(4, 0))
        self.inputs.append(offline)

        progress_area = ttk.Frame(content)
        progress_area.grid(row=3, column=0, sticky="ew", pady=(16, 10))
        progress_area.columnconfigure(0, weight=1)
        self.bar = ttk.Progressbar(progress_area, mode="determinate", maximum=1)
        self.bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(progress_area, textvariable=self.counters).grid(row=1, column=0, sticky="w", pady=(5, 2))
        status = ttk.Label(progress_area, textvariable=self.status)
        status.grid(row=2, column=0, sticky="ew")
        progress_area.bind("<Configure>", lambda event: status.configure(wraplength=event.width))
        self._show_counts(0, 0, 0, 0)

        actions = ttk.Frame(content)
        actions.grid(row=4, column=0, sticky="ew")
        actions.columnconfigure(2, weight=1)
        self.start_button = ttk.Button(actions, text="Начать", command=self._start)
        self.start_button.grid(row=0, column=0, padx=(0, 8))
        self.stop_button = ttk.Button(actions, text="Остановить", command=self._request_stop, state="disabled")
        self.stop_button.grid(row=0, column=1)
        self.open_button = ttk.Button(actions, text="Открыть папку с результатами", command=self._open_output, state="disabled")
        self.open_button.grid(row=0, column=2, sticky="e")

    def _path_row(self, form, row, label, variable, buttons) -> None:
        ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=4)
        entry = ttk.Entry(form, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=4)
        self.inputs.append(entry)
        for column, (title, command) in enumerate(buttons, start=2):
            button = ttk.Button(form, text=title, command=command)
            button.grid(row=row, column=column, padx=(8, 0), pady=4)
            self.inputs.append(button)

    def _browse_file(self) -> None:
        value = filedialog.askopenfilename(
            parent=self.root,
            title="Открыть result.json",
            initialdir=self._browse_base(self.source),
            filetypes=(("Экспорт Telegram", "result.json"), ("Файлы JSON", "*.json")),
        )
        if value:
            self.source.set(value)

    def _browse_folder(self, variable: tk.StringVar, title: str) -> None:
        value = filedialog.askdirectory(parent=self.root, title=title, initialdir=self._browse_base(variable))
        if value:
            variable.set(value)

    def _browse_base(self, variable: tk.StringVar) -> str:
        for value in (variable.get(), self.source.get()):
            try:
                path = Path(value.strip().strip('"')).expanduser()
                directory = path if path.is_dir() else path.parent
                if value and directory.is_dir():
                    return str(directory)
            except (OSError, RuntimeError):
                continue
        return str(Path.home())

    def _config(self) -> Config:
        value = self.source.get().strip().strip('"')
        if not value:
            raise ValueError("Выберите result.json или папку экспорта Telegram.")
        source = Path(value).expanduser()
        result = source / "result.json" if source.is_dir() else source
        if not result.is_file():
            raise ValueError("Файл экспорта не найден. Проверьте путь к result.json.")
        model = self.model.get().strip().strip('"')
        if not model:
            raise ValueError("Укажите имя модели или выберите папку с ней.")
        output = self.output.get().strip().strip('"')
        language = self.language.get().strip().lower()
        return Config(
            source=source,
            output=Path(output).expanduser() if output else None,
            model=model,
            device=self.device.get(),
            language=None if language in ("", "авто", "auto") else language,
            offline=self.offline.get(),
        )

    def _start(self) -> None:
        if self.worker is not None:
            return
        try:
            config = self._config()
        except (OSError, RuntimeError, ValueError) as error:
            messagebox.showerror("Проверьте параметры", str(error), parent=self.root)
            return

        self.output_dir = None
        self.stop_requested.clear()
        self._set_running(True)
        self.status.set("Подготавливаю расшифровку…")
        self.counters.set("")
        self.bar.configure(mode="indeterminate")
        self.bar.start()
        self.worker = Thread(target=_transcribe, args=(config, self.events, self.stop_requested))
        self.worker.start()
        self.root.after(75, self._poll)

    def _set_running(self, running: bool) -> None:
        for control in (*self.inputs, self.start_button):
            control.state(["disabled" if running else "!disabled"])
        self.stop_button.state(["!disabled" if running else "disabled"])
        self.open_button.state(["!disabled" if self.output_dir else "disabled"])

    def _request_stop(self) -> None:
        if self.worker is not None:
            self.stop_requested.set()
            self.stop_button.state(["disabled"])
            self.status.set("Остановлюсь после текущего файла…")

    def _poll(self) -> None:
        progress = None
        result = None
        while True:
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            if isinstance(event, Progress):
                progress = event
            else:
                result = event

        if progress is not None:
            self._show_counts(progress.done, progress.total, progress.reused, progress.failed)
            if not self.stop_requested.is_set():
                self.status.set("Идёт расшифровка…")
        if result is None:
            self.root.after(75, self._poll)
            return
        self._finish(result)

    def _show_counts(self, done: int, total: int, reused: int, failed: int) -> None:
        self.bar.stop()
        self.bar.configure(mode="determinate", maximum=max(total, 1), value=done)
        self.counters.set(f"Обработано {done} из {total}  ·  Повторно использовано {reused}  ·  Ошибок {failed}")

    def _finish(self, result: Report | Exception) -> None:
        if self.worker is not None:
            self.worker.join()
            self.worker = None
        self.bar.stop()
        if self.closing:
            self.root.destroy()
            return
        if isinstance(result, Exception):
            self.bar.configure(mode="determinate", value=0)
            self.status.set("Не удалось завершить расшифровку.")
            self._set_running(False)
            messagebox.showerror("Ошибка расшифровки", str(result) or type(result).__name__, parent=self.root)
            return
        self.output_dir = result.output_dir
        self._show_counts(result.done, result.total, result.reused, result.failed)
        self.status.set("Остановлено. Готовые результаты сохранены." if result.stopped else "Расшифровка завершена.")
        self._set_running(False)

    def _open_output(self) -> None:
        if self.output_dir is None:
            return
        try:
            if os.name == "nt":
                os.startfile(str(self.output_dir))
            else:
                command = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.Popen([command, str(self.output_dir)])
        except OSError as error:
            messagebox.showerror("Не удалось открыть папку", str(error), parent=self.root)

    def close(self) -> None:
        if self.worker is None:
            self.root.destroy()
        else:
            self.closing = True
            self._request_stop()
            self.status.set("Завершаю текущий файл перед выходом…")


def launch() -> None:
    root = tk.Tk()
    TranscriberWindow(root)
    root.mainloop()
