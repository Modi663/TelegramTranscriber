from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from telegram_transcriber.pipeline import Config, MESSAGES_JSON, VOICE_JSON, run
from telegram_transcriber.recognizer import ModelUnavailable, NoAudioError


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "result.json"
        self.output = self.root / "transcription"
        self.original = {
            "id": 50, "name": "Пример", "messages": [
                {"id": 1, "text": ["Обычный ", {"type": "bold", "text": "текст"}]},
                {"id": 2, "media_type": "voice_message", "file": "voice_messages/a.ogg", "text": "Подпись",
                 "from": "Автор", "date": "2026-01-01", "reply_to_message_id": 1},
                {"id": 3, "media_type": "video_message", "file": "round_video_messages/b.mp4", "text": ""},
                {"id": 4, "media_type": "voice_message", "file": "voice_messages/missing.ogg"},
                {"id": 5, "type": "service", "action": "pin_message", "actor": "Автор"},
            ],
        }
        self.source.write_text(json.dumps(self.original, ensure_ascii=False), encoding="utf-8")
        for relative in ("voice_messages/a.ogg", "round_video_messages/b.mp4"):
            file = self.root / relative
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(b"fixture")

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))["chats"][0]["messages"]

    def test_exports_use_original_ids_and_order_and_leave_source_untouched(self):
        before = self.source.read_bytes()
        report = run(Config(self.root), recognizer=lambda media: f"Речь {media.stem}")
        self.assertEqual((report.done, report.total, report.failed), (3, 3, 1))
        voices = self.read(VOICE_JSON)
        self.assertEqual([row["id"] for row in voices], [2, 4])
        self.assertEqual(voices[0], {"id": 2, "type": "voice_message", "text": "Речь a", "caption": "Подпись",
                                     "status": "ok", "from": "Автор", "date": "2026-01-01",
                                     "reply_to_message_id": 1})
        messages = self.read(MESSAGES_JSON)
        self.assertEqual([row["id"] for row in messages], [1, 2, 3, 4, 5])
        self.assertEqual(messages[0]["text"], "Обычный текст")
        self.assertEqual(messages[2], {"id": 3, "type": "video_message", "text": "Речь b", "status": "ok"})
        self.assertEqual(messages[3]["status"], "missing")
        self.assertEqual(messages[4]["action"], "pin_message")
        self.assertEqual(self.source.read_bytes(), before)

    def test_limit_and_stop_keep_previous_progress_and_resume_only_missing_work(self):
        calls = []

        def recognize(path):
            calls.append(path.name)
            return "Готово"

        config = Config(self.source, limit=1)
        report = run(config, recognizer=recognize)
        self.assertTrue(report.stopped)
        self.assertEqual(self.read(MESSAGES_JSON)[2]["status"], "pending")
        self.assertEqual(calls, ["a.ogg"])
        report = run(replace(config, limit=None), recognizer=recognize, should_stop=lambda: True)
        self.assertEqual((report.reused, report.stopped), (1, True))
        self.assertEqual(calls, ["a.ogg"])
        report = run(config, recognizer=recognize)
        self.assertEqual((report.reused, report.stopped), (1, False))
        self.assertEqual(calls, ["a.ogg", "b.mp4"])
        self.assertEqual(run(config, recognizer=recognize).reused, 2)

    def test_changed_media_replaces_its_checkpoint(self):
        run(Config(self.source), recognizer=lambda _: "Первый вариант")
        (self.root / "voice_messages/a.ogg").write_bytes(b"longer fixture")
        report = run(Config(self.source), recognizer=lambda _: "Второй вариант")
        self.assertEqual(report.reused, 1)
        self.assertEqual(self.read(VOICE_JSON)[0]["text"], "Второй вариант")
        self.assertEqual(self.read(MESSAGES_JSON)[2]["text"], "Первый вариант")

    def test_failed_files_can_be_retried_and_no_audio_is_recorded(self):
        def broken(media):
            if media.suffix == ".mp4":
                raise NoAudioError()
            raise ValueError("Повреждено")

        run(Config(self.source), recognizer=broken)
        self.assertEqual([row.get("status") for row in self.read(MESSAGES_JSON)],
                         [None, "error", "no_audio", "missing", None])
        report = run(Config(self.source), recognizer=lambda _: "Восстановлено")
        self.assertEqual(report.reused, 1)
        self.assertEqual(self.read(VOICE_JSON)[0]["status"], "ok")

    def test_fatal_model_error_writes_partial_json_and_does_not_poison_cache(self):
        def recognize(media):
            if media.suffix == ".mp4":
                raise ModelUnavailable("Недоступна модель")
            return "Речь"

        with self.assertRaises(ModelUnavailable):
            run(Config(self.source), recognizer=recognize)
        self.assertEqual(self.read(MESSAGES_JSON)[2]["status"], "pending")
        report = run(Config(self.source), recognizer=lambda _: "Новая дорожка")
        self.assertEqual(report.reused, 1)
        self.assertEqual(self.read(MESSAGES_JSON)[2]["text"], "Новая дорожка")

    def test_an_output_directory_cannot_overwrite_a_different_export(self):
        config = Config(self.source)
        run(config, recognizer=lambda _: "Речь")
        before = (self.output / MESSAGES_JSON).read_bytes()
        another = self.root / "another.json"
        another.write_bytes(self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "другую выгрузку"):
            run(Config(another, self.output), recognizer=lambda _: "Другая речь")
        self.assertEqual((self.output / MESSAGES_JSON).read_bytes(), before)

    def test_plain_text_export_does_not_load_asr(self):
        self.source.write_text('{"messages": [{"id": 1, "text": "Привет"}]}', encoding="utf-8")
        report = run(Config(self.source), recognizer=lambda _: self.fail("Распознавание вызвано для текста"))
        self.assertEqual(report.total, 0)
        self.assertEqual(self.read(MESSAGES_JSON)[0]["text"], "Привет")
        self.assertEqual(json.loads((self.output / VOICE_JSON).read_text(encoding="utf-8")), {"chats": []})
