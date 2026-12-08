from pathlib import Path
import threading
from typing import Protocol

from app.schemas import TranscriptResponse, TranscriptSegment, WordTimestamp


class Transcriber(Protocol):
    """Interface layanan transkripsi video."""

    def transcribe(self, video_id: str, video_path: Path) -> TranscriptResponse:
        """Transkripsi video dan kembalikan segmen beserta timestamp per kata."""
        ...


class WhisperTranscriber:
    """Layanan transkripsi lokal berbasis faster-whisper."""

    def __init__(
        self,
        model_size: str = "small",
        language: str = "id",
        device: str = "auto",
        compute_type: str = "default",
    ) -> None:
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from faster_whisper import WhisperModel

                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                    )
        return self._model

    def transcribe(self, video_id: str, video_path: Path) -> TranscriptResponse:
        model = self._get_model()
        segments_iter, info = model.transcribe(
            str(video_path),
            language=self.language,
            word_timestamps=True,
            vad_filter=True,
        )

        segments: list[TranscriptSegment] = []
        full_text_parts: list[str] = []

        for idx, seg in enumerate(segments_iter):
            words = [
                WordTimestamp(
                    word=w.word,
                    start=round(float(w.start), 3),
                    end=round(float(w.end), 3),
                    probability=(
                        round(float(w.probability), 4)
                        if w.probability is not None
                        else None
                    ),
                )
                for w in (seg.words or [])
            ]
            text = (seg.text or "").strip()
            if text:
                full_text_parts.append(text)
            segments.append(
                TranscriptSegment(
                    id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=text,
                    words=words,
                )
            )

        detected_lang = getattr(info, "language", None) or self.language
        lang_prob = getattr(info, "language_probability", None)
        duration = getattr(info, "duration", None)

        return TranscriptResponse(
            video_id=video_id,
            language=detected_lang,
            language_probability=(
                round(float(lang_prob), 4) if lang_prob is not None else None
            ),
            duration=round(float(duration), 3) if duration is not None else None,
            text=" ".join(full_text_parts).strip(),
            segments=segments,
        )
