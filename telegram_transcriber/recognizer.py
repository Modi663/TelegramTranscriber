"""Распознавание звуковой дорожки через faster-whisper."""

from pathlib import Path
import re


UNINTELLIGIBLE = "[неразборчиво]"
WORD_CONTENT = re.compile(r"\w(?:[\s\S]*\w)?")
MIN_WORD_PROBABILITY = 0.35


class NoAudioError(ValueError):
    """Медиафайл не содержит звуковой дорожки."""


class ModelUnavailable(RuntimeError):
    """Обработка не может продолжиться с заданной моделью или устройством."""


def render_segment(segment) -> str:
    text = segment.text
    if segment.avg_logprob < -1.0 or segment.no_speech_prob >= 0.6 or segment.compression_ratio > 2.4:
        return WORD_CONTENT.sub(UNINTELLIGIBLE, text, count=1)

    words = segment.words or []
    if not any(word.probability < MIN_WORD_PROBABILITY for word in words):
        return text

    parts = []
    cursor = previous = 0
    for word in words:
        start = text.find(word.word, cursor)
        if start < 0:
            # При несогласованной разметке лучше отметить отрывок целиком.
            return WORD_CONTENT.sub(UNINTELLIGIBLE, text, count=1)
        cursor = start + len(word.word)
        if word.probability < MIN_WORD_PROBABILITY:
            parts.extend((text[previous:start], WORD_CONTENT.sub(UNINTELLIGIBLE, word.word, count=1)))
            previous = cursor
    parts.append(text[previous:])
    return "".join(parts)


class FasterWhisper:
    def __init__(self, model: str, *, device: str, language: str | None, offline: bool):
        self.model_id = model
        self.device = device
        self.language = language
        self.offline = offline
        self.model = None

    def __call__(self, path: Path) -> str:
        try:
            import av
            from faster_whisper import WhisperModel
        except ImportError as error:
            raise ModelUnavailable("Установите зависимости: python -m pip install -r requirements.txt") from error

        with path.open("rb") as media:
            with av.open(media, mode="r") as container:
                if not container.streams.audio:
                    raise NoAudioError("В файле нет звуковой дорожки.")
            if self.model is None:
                try:
                    self.model = WhisperModel(
                        self.model_id, device=self.device,
                        compute_type="int8_float16" if self.device == "cuda" else "int8",
                        local_files_only=self.offline,
                    )
                except Exception as error:
                    raise ModelUnavailable(f"Не удалось загрузить модель на {self.device}: {error}") from error
            try:
                return self.infer(media)
            except RuntimeError as error:
                raise ModelUnavailable(f"Распознавание на {self.device} остановлено: {error}") from error

    def infer(self, media) -> str:
        for word_timestamps in (True, False):
            media.seek(0)
            try:
                segments, _ = self.model.transcribe(
                    media, language=self.language, task="transcribe", beam_size=5,
                    word_timestamps=word_timestamps, vad_filter=False,
                    condition_on_previous_text=False,
                )
                return "".join(render_segment(segment) for segment in segments).strip() or UNINTELLIGIBLE
            except IndexError as error:
                if not word_timestamps or "boolean index did not match indexed array" not in str(error):
                    raise
                # Старые версии выравнивания могут упасть на коротком клипе.
                # Повторяем распознавание с разметкой только по сегментам.
        raise AssertionError("Нет результата распознавания.")
