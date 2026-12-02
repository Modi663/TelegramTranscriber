import json
from pathlib import Path
import tempfile
import unittest

from telegram_transcriber.archive import flatten_text, load_export, media_kind, resolve_media


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "result.json"

    def write_export(self, value):
        self.source.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8-sig")

    def test_single_chat_keeps_array_order_and_original_text_entities(self):
        rich = [" Первая\n", {"type": "bold", "text": "строка"}, "  ",
                {"type": "link", "text": "https://example.org/path"},
                {"type": "text_link", "text": " (справка)", "href": "https://example.org/help"}]
        messages = [{"id": 42, "text": rich}, {"id": 18, "text": "Точно так.  "}]
        self.write_export({"id": 7, "name": "Чат", "type": "private_supergroup", "messages": messages})
        chat, = load_export(self.source)
        self.assertEqual(chat.id, 7)
        self.assertEqual(chat.name, "Чат")
        self.assertEqual(chat.messages, messages)
        self.assertEqual(flatten_text(chat.messages[0]["text"]), " Первая\nстрока  https://example.org/path (справка)")
        self.assertEqual(flatten_text(chat.messages[1]["text"]), "Точно так.  ")
        self.assertEqual(flatten_text([{"type": "link", "href": "https://example.org/"}]), "https://example.org/")

    def test_full_account_export_assigns_unique_repeatable_keys(self):
        chat = {"id": 7, "type": "private_supergroup", "messages": []}
        user = {"id": 7, "type": "personal_chat", "messages": []}
        anonymous = {"name": "Без ID", "messages": []}
        self.write_export({"chats": {"list": [chat, user, anonymous]},
                           "left_chats": {"list": [chat, anonymous]}})
        chats = load_export(self.source)
        keys = [item.key for item in chats]
        self.assertEqual([item.id for item in chats], [7, 7, None, 7, None])
        self.assertEqual(len(set(keys)), 5)
        self.assertEqual([item.key for item in load_export(self.source)], keys)
        chat["messages"].append({"id": 99})
        self.write_export({"chats": {"list": [chat, user, anonymous]},
                           "left_chats": {"list": [chat, anonymous]}})
        self.assertEqual([item.key for item in load_export(self.source)], keys)

    def test_invalid_exports_raise_clear_value_errors(self):
        for broken in ([], {"messages": "oops"}, {"chats": {"list": [{"messages": [42]}]}},
                       {"chats": [], "left_chats": {"list": []}}):
            with self.subTest(broken=broken), self.assertRaisesRegex(ValueError, "Telegram|чат|сообщен"):
                self.write_export(broken)
                load_export(self.source)
        self.source.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "JSON"):
            load_export(self.source)

    def test_media_fallback_requires_a_known_folder_and_a_matching_extension(self):
        self.assertEqual(media_kind({"media_type": "voice_message"}), "voice_message")
        self.assertEqual(media_kind({"media_type": "video_message", "file": "(File not included)"}), "video_message")
        self.assertEqual(media_kind({"file": r"chats\Chat_01\voice_messages\audio.ogg"}), "voice_message")
        self.assertEqual(media_kind({"file": "round_video_messages/video.mp4"}), "video_message")
        for record in ({"file": "audio.ogg"}, {"file": "voice_messages/readme.txt"},
                       {"file": "../voice_messages/audio.ogg"},
                       {"media_type": "video_file", "file": "round_video_messages/video.mp4"}):
            with self.subTest(record=record):
                self.assertIsNone(media_kind(record))

    def test_resolves_only_files_below_the_export_root(self):
        archive = self.root / "export"
        voice = archive / "voice_messages"
        voice.mkdir(parents=True)
        original = voice / "audio.ogg"
        original.write_bytes(b"synthetic")
        outside = self.root / "outside.ogg"
        outside.write_bytes(b"synthetic")
        self.assertEqual(resolve_media(archive, "voice_messages/audio.ogg"), original.resolve())
        self.assertEqual(resolve_media(archive, r"voice_messages\audio.ogg"), original.resolve())
        for reference in ("../outside.ogg", r"..\outside.ogg", str(outside), r"E:outside.ogg",
                          r"\voice_messages\audio.ogg", r"\\server\share\audio.ogg",
                          "voice_messages/audio.ogg:stream", "voice_messages/audio.ogg.",
                          "voice_messages", "voice_messages/missing.ogg", None):
            with self.subTest(reference=reference):
                self.assertIsNone(resolve_media(archive, reference))

    def test_escaping_symlink_is_rejected(self):
        archive = self.root / "export"
        archive.mkdir()
        outside = self.root / "outside.ogg"
        outside.write_bytes(b"synthetic")
        link = archive / "link.ogg"
        try:
            link.symlink_to(outside)
        except (NotImplementedError, OSError):
            self.skipTest("Среда не разрешает создать символическую ссылку")
        self.assertIsNone(resolve_media(archive, "link.ogg"))


if __name__ == "__main__":
    unittest.main()
