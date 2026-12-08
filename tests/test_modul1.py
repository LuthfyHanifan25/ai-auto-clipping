from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import TranscriptResponse, TranscriptSegment, WordTimestamp
from app.transcription import WhisperTranscriber


class FakeTranscriber:
    """Stub transcriber untuk menguji endpoint tanpa mengunduh model Whisper."""

    def transcribe(self, video_id: str, video_path: Path) -> TranscriptResponse:
        assert video_path.is_file()
        return TranscriptResponse(
            video_id=video_id,
            language="id",
            language_probability=0.99,
            duration=2.5,
            text="Halo dunia ini tes",
            segments=[
                TranscriptSegment(
                    id=0,
                    start=0.0,
                    end=2.5,
                    text="Halo dunia ini tes",
                    words=[
                        WordTimestamp(word="Halo", start=0.0, end=0.5, probability=0.98),
                        WordTimestamp(word=" dunia", start=0.5, end=1.1, probability=0.97),
                        WordTimestamp(word=" ini", start=1.1, end=1.6, probability=0.96),
                        WordTimestamp(word=" tes", start=1.6, end=2.5, probability=0.99),
                    ],
                )
            ],
        )


def _make_client(tmp_path: Path, max_upload_mb: int = 10) -> TestClient:
    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        MAX_UPLOAD_MB=max_upload_mb,
        WHISPER_LANGUAGE="id",
    )
    app = create_app(settings=settings, transcriber=FakeTranscriber())
    return TestClient(app)


def test_health(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "module": "modul-1"}


def test_upload_requires_permission(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post(
        "/videos/upload",
        data={"has_permission": "false"},
        files={"file": ("sample.mp4", b"fake-video-bytes", "video/mp4")},
    )
    assert resp.status_code == 400
    assert "izin" in resp.json()["detail"].lower()


def test_upload_rejects_invalid_extension(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post(
        "/videos/upload",
        data={"has_permission": "true"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 400


def test_upload_rejects_oversized_file(tmp_path: Path) -> None:
    client = _make_client(tmp_path, max_upload_mb=1)
    oversized = b"x" * (1024 * 1024 + 1)
    resp = client.post(
        "/videos/upload",
        data={"has_permission": "true"},
        files={"file": ("big.mp4", oversized, "video/mp4")},
    )
    assert resp.status_code == 413


def test_upload_and_transcribe_flow(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    upload_resp = client.post(
        "/videos/upload",
        data={"has_permission": "true"},
        files={"file": ("contoh.mp4", b"dummy-mp4-data", "video/mp4")},
    )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    video_id = uploaded["video_id"]
    assert uploaded["size_bytes"] == len(b"dummy-mp4-data")
    assert (tmp_path / "storage" / uploaded["storage_key"]).is_file()

    transcribe_resp = client.post(f"/videos/{video_id}/transcribe")
    assert transcribe_resp.status_code == 200
    transcript = transcribe_resp.json()
    assert transcript["video_id"] == video_id
    assert transcript["language"] == "id"
    assert transcript["text"] == "Halo dunia ini tes"
    assert len(transcript["segments"]) == 1
    assert len(transcript["segments"][0]["words"]) == 4
    assert transcript["segments"][0]["words"][0] == {
        "word": "Halo",
        "start": 0.0,
        "end": 0.5,
        "probability": 0.98,
    }

    get_resp = client.get(f"/videos/{video_id}/transcript")
    assert get_resp.status_code == 200
    assert get_resp.json() == transcript


def test_transcribe_unknown_video_returns_404(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/videos/00000000000000000000000000000000/transcribe")
    assert resp.status_code == 404


def test_whisper_transcriber_formats_word_timestamps(tmp_path: Path) -> None:
    """Verifikasi wrapper WhisperTranscriber memanggil word_timestamps=True dan bahasa id."""

    class DummyModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def transcribe(self, path: str, **kwargs):
            self.calls.append({"path": path, **kwargs})
            seg = SimpleNamespace(
                start=0.1234,
                end=1.9876,
                text=" Selamat pagi ",
                words=[
                    SimpleNamespace(
                        word="Selamat", start=0.1234, end=0.9111, probability=0.95555
                    ),
                    SimpleNamespace(
                        word=" pagi", start=0.9111, end=1.9876, probability=0.91234
                    ),
                ],
            )
            info = SimpleNamespace(
                language="id", language_probability=0.99123, duration=2.0
            )
            return iter([seg]), info

    dummy_model = DummyModel()
    transcriber = WhisperTranscriber(model_size="small", language="id")
    transcriber._model = dummy_model

    video_file = tmp_path / "video.mp4"
    video_file.write_bytes(b"fake")

    result = transcriber.transcribe("abc123", video_file)

    assert dummy_model.calls[0]["language"] == "id"
    assert dummy_model.calls[0]["word_timestamps"] is True
    assert result.language == "id"
    assert result.text == "Selamat pagi"
    assert result.segments[0].words[0].word == "Selamat"
    assert result.segments[0].words[0].start == 0.123
    assert result.segments[0].words[1].end == 1.988
