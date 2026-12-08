from pathlib import Path
import socket
import tempfile
import time

from fastapi.testclient import TestClient
import pytest
import yt_dlp

from app.config import Settings
from app.downloader import (
    VideoDownloadFailedError,
    VideoDownloadTimeoutError,
    VideoTooLargeError,
    VideoTooLongError,
    VideoUrlNotAllowedError,
    YtDlpDownloader,
    validate_url_security,
)
from app.main import create_app
from app.schemas import TranscriptResponse, TranscriptSegment, WordTimestamp
from app.storage import LocalStorage


def _public_dns_resolver(hostname: str, port: int) -> list[tuple]:
    del hostname
    return [
        (
            socket.AF_INET,
            socket.SOCK_STREAM,
            6,
            "",
            ("142.250.190.78", port),
        )
    ]


class _FakeTranscriber:
    def transcribe(self, video_id: str, video_path: Path) -> TranscriptResponse:
        assert video_path.is_file()
        return TranscriptResponse(
            video_id=video_id,
            language="id",
            duration=12.0,
            text="Video dari URL berhasil ditranskripsi",
            segments=[
                TranscriptSegment(
                    id=0,
                    start=0.0,
                    end=12.0,
                    text="Video dari URL berhasil ditranskripsi",
                    words=[
                        WordTimestamp(
                            word="Video", start=0.0, end=0.6, probability=0.99
                        )
                    ],
                )
            ],
        )


def test_validate_url_security_allows_configured_public_domains() -> None:
    allowed = ("youtube.com", "youtu.be")
    assert (
        validate_url_security(
            "https://www.youtube.com/watch?v=abc123",
            allowed_domains=allowed,
            dns_resolver=_public_dns_resolver,
        )
        == "https://www.youtube.com/watch?v=abc123"
    )
    assert (
        validate_url_security(
            "https://youtu.be/abc123",
            allowed_domains=allowed,
            dns_resolver=_public_dns_resolver,
        )
        == "https://youtu.be/abc123"
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://vimeo.com/12345",
        "https://evil-youtube.com/watch?v=1",
        "https://localhost/watch?v=1",
        "https://sub.localhost/watch?v=1",
        "ftp://youtube.com/file.mp4",
    ],
)
def test_validate_url_security_rejects_disallowed_domains_and_hosts(bad_url: str) -> None:
    with pytest.raises(VideoUrlNotAllowedError):
        validate_url_security(
            bad_url,
            allowed_domains=("youtube.com", "youtu.be"),
            dns_resolver=_public_dns_resolver,
        )


@pytest.mark.parametrize(
    "private_ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.1.10",
        "192.168.1.1",
        "169.254.169.254",
        "::1",
    ],
)
def test_validate_url_security_blocks_private_dns_resolution(private_ip: str) -> None:
    def _private_dns(hostname: str, port: int) -> list[tuple]:
        del hostname
        family = socket.AF_INET6 if ":" in private_ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (private_ip, port))]

    with pytest.raises(VideoUrlNotAllowedError):
        validate_url_security(
            "https://youtube.com/watch?v=1",
            allowed_domains=("youtube.com", "youtu.be"),
            dns_resolver=_private_dns,
        )


def test_ytdlp_downloader_checks_limits_and_cleans_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created_temp_dirs: list[Path] = []
    real_mkdtemp = tempfile.mkdtemp

    def _spy_mkdtemp(*args, **kwargs) -> str:
        path = Path(real_mkdtemp(*args, **kwargs))
        created_temp_dirs.append(path)
        return str(path)

    monkeypatch.setattr(tempfile, "mkdtemp", _spy_mkdtemp)

    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        MAX_UPLOAD_MB=1,
        MAX_VIDEO_MINUTES=2,
        YTDLP_TIMEOUT_SECONDS=1.0,
    )
    storage = LocalStorage(settings.STORAGE_DIR)

    # 1. Tolak jika durasi melebihi MAX_VIDEO_MINUTES
    class TooLongYdl:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return {"title": "Panjang", "duration": 180, "filesize": 1000}

    with pytest.raises(VideoTooLongError):
        YtDlpDownloader(
            settings=settings,
            dns_resolver=_public_dns_resolver,
            ydl_factory=TooLongYdl,
        ).download("https://youtu.be/abc", "a" * 32, storage)
    assert created_temp_dirs and not created_temp_dirs[-1].exists()

    # 2. Tolak jika ukuran melebihi MAX_UPLOAD_MB
    class TooLargeYdl(TooLongYdl):
        def extract_info(self, url, download=False):
            return {"title": "Besar", "duration": 30, "filesize": 2 * 1024 * 1024}

    with pytest.raises(VideoTooLargeError):
        YtDlpDownloader(
            settings=settings,
            dns_resolver=_public_dns_resolver,
            ydl_factory=TooLargeYdl,
        ).download("https://youtu.be/abc", "b" * 32, storage)
    assert not created_temp_dirs[-1].exists()

    # 3. Tangani error yt_dlp tanpa crash & hapus folder temp
    class FailingYdl(TooLongYdl):
        def extract_info(self, url, download=False):
            raise yt_dlp.utils.DownloadError("Video unavailable")

    with pytest.raises(VideoDownloadFailedError):
        YtDlpDownloader(
            settings=settings,
            dns_resolver=_public_dns_resolver,
            ydl_factory=FailingYdl,
        ).download("https://youtu.be/abc", "c" * 32, storage)
    assert not created_temp_dirs[-1].exists()

    # 4. Timeout total unduhan & tetap bersihkan folder temp
    class SlowYdl(TooLongYdl):
        def extract_info(self, url, download=False):
            if not download:
                return {"title": "Lambat", "duration": 30, "filesize": 1024}
            for _ in range(10):
                time.sleep(0.3)
                for hook in self.opts.get("progress_hooks", []):
                    hook({"downloaded_bytes": 512, "total_bytes": 1024})
            return {"title": "Lambat", "duration": 30}

    with pytest.raises(VideoDownloadTimeoutError):
        YtDlpDownloader(
            settings=settings,
            dns_resolver=_public_dns_resolver,
            ydl_factory=SlowYdl,
        ).download("https://youtu.be/abc", "d" * 32, storage)
    # Tunggu sebentar agar thread worker sempat keluar dari finally
    deadline = time.monotonic() + 2.0
    while created_temp_dirs[-1].exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not created_temp_dirs[-1].exists()


def test_from_url_endpoint_flow_metadata_and_transcribe(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path / "storage", MAX_UPLOAD_MB=5)
    storage = LocalStorage(settings.STORAGE_DIR)

    class SuccessYdl:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if not download:
                return {
                    "title": "Contoh Video Izin Resmi",
                    "duration": 45.0,
                    "filesize": 128,
                }
            out_template = Path(self.opts["outtmpl"])
            target = out_template.parent / "downloaded.mp4"
            target.write_bytes(b"mock-mp4-content-from-ytdlp")
            return {
                "title": "Contoh Video Izin Resmi",
                "duration": 45.0,
            }

    downloader = YtDlpDownloader(
        settings=settings,
        dns_resolver=_public_dns_resolver,
        ydl_factory=SuccessYdl,
    )
    app = create_app(
        settings=settings,
        storage=storage,
        transcriber=_FakeTranscriber(),
        downloader=downloader,
    )
    client = TestClient(app)

    # 1. Wajib has_permission=true
    no_perm = client.post(
        "/videos/from-url",
        json={"url": "https://youtu.be/abc123", "has_permission": False},
    )
    assert no_perm.status_code == 400

    # 2. Tolak scheme non-http/https
    bad_scheme = client.post(
        "/videos/from-url",
        json={"url": "file:///C:/secret.mp4", "has_permission": True},
    )
    assert bad_scheme.status_code == 422

    # 3. Tolak domain di luar ALLOWED_URL_DOMAINS
    bad_domain = client.post(
        "/videos/from-url",
        json={"url": "https://example.com/video.mp4", "has_permission": True},
    )
    assert bad_domain.status_code == 400

    # 4. Unduhan sukses -> tersimpan di storage & metadata tercatat
    ok_resp = client.post(
        "/videos/from-url",
        json={"url": "https://youtu.be/abc123", "has_permission": True},
    )
    assert ok_resp.status_code == 201
    body = ok_resp.json()
    video_id = body["video_id"]
    assert body["source_url"] == "https://youtu.be/abc123"
    assert body["has_permission"] is True
    assert body["duration_seconds"] == 45.0
    assert body["title"] == "Contoh Video Izin Resmi"
    assert (tmp_path / "storage" / body["storage_key"]).is_file()

    meta_resp = client.get(f"/videos/{video_id}/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["source_type"] == "url"
    assert meta["source_url"] == "https://youtu.be/abc123"
    assert meta["has_permission"] is True
    assert "izin" in meta["permission_statement"].lower()

    # 5. Bisa langsung ditranskripsi seperti video upload biasa
    trans_resp = client.post(f"/videos/{video_id}/transcribe")
    assert trans_resp.status_code == 200
    assert trans_resp.json()["text"] == "Video dari URL berhasil ditranskripsi"


@pytest.mark.parametrize(
    ("exc", "expected_status"),
    [
        (VideoUrlNotAllowedError("Domain ditolak"), 400),
        (VideoTooLongError("Durasi terlalu panjang"), 400),
        (VideoTooLargeError("Ukuran terlalu besar"), 413),
        (VideoDownloadTimeoutError("Timeout"), 504),
        (VideoDownloadFailedError("Gagal unduh"), 502),
    ],
)
def test_from_url_error_mapping(
    tmp_path: Path, exc: Exception, expected_status: int
) -> None:
    class ErrorDownloader:
        def download(self, url, video_id, storage):
            raise exc

    settings = Settings(STORAGE_DIR=tmp_path / "storage")
    app = create_app(
        settings=settings,
        storage=LocalStorage(settings.STORAGE_DIR),
        downloader=ErrorDownloader(),
    )
    client = TestClient(app)
    resp = client.post(
        "/videos/from-url",
        json={"url": "https://youtu.be/abc123", "has_permission": True},
    )
    assert resp.status_code == expected_status
