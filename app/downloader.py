from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
import ipaddress
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import time
from typing import Any, Callable, Protocol
from urllib.parse import urlparse

from app.config import Settings
from app.storage import (
    EmptyFileError,
    FileTooLargeError,
    StorageBackend,
    StoredVideo,
)


class DownloadError(Exception):
    """Base error untuk proses pengunduhan video dari URL."""


class VideoUrlNotAllowedError(DownloadError):
    """URL ditolak oleh allowlist domain atau mengarah ke host/IP privat/lokal."""


class VideoTooLongError(DownloadError):
    """Durasi video melebihi batas maksimum atau merupakan live stream."""


class VideoTooLargeError(DownloadError):
    """Ukuran video melebihi batas maksimum."""


class VideoDownloadTimeoutError(DownloadError):
    """Total waktu unduhan melebihi batas timeout."""


class VideoDownloadFailedError(DownloadError):
    """Unduhan video gagal."""


class _InternalCancelledError(Exception):
    """Sinyal internal untuk menghentikan hook yt-dlp saat timeout."""


@dataclass(frozen=True)
class DownloadedVideo:
    stored: StoredVideo
    title: str | None = None
    duration_seconds: float | None = None


class VideoDownloader(Protocol):
    """Interface downloader video dari URL."""

    def download(
        self,
        url: str,
        video_id: str,
        storage: StorageBackend,
    ) -> DownloadedVideo: ...


DnsResolver = Callable[[str, int], list[tuple]]
YdlFactory = Callable[[dict[str, Any]], Any]


def _default_dns_resolver(hostname: str, port: int) -> list[tuple]:
    return socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)


def _default_ydl_factory(opts: dict[str, Any]) -> Any:
    import yt_dlp

    return yt_dlp.YoutubeDL(opts)


def _is_disallowed_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_disallowed_ip(ip.ipv4_mapped)
    return False


def _is_domain_allowed(hostname: str, allowed_domains: tuple[str, ...]) -> bool:
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in allowed_domains
    )


def validate_url_security(
    url: str,
    allowed_domains: tuple[str, ...],
    dns_resolver: DnsResolver = _default_dns_resolver,
) -> str:
    """Validasi skema, domain allowlist, dan hasil DNS agar tidak mengarah ke IP lokal/privat."""
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise VideoUrlNotAllowedError("URL harus menggunakan skema http atau https yang valid.")

    hostname = parsed.hostname.lower().rstrip(".")
    if hostname == "localhost" or hostname.endswith(".localhost") or hostname.endswith(".local"):
        raise VideoUrlNotAllowedError(
            f"Host lokal '{hostname}' tidak diizinkan."
        )

    if not allowed_domains or not _is_domain_allowed(hostname, allowed_domains):
        allowed_str = ", ".join(allowed_domains) if allowed_domains else "(kosong)"
        raise VideoUrlNotAllowedError(
            f"Domain '{hostname}' tidak ada di ALLOWED_URL_DOMAINS ({allowed_str})."
        )

    # Jika hostname berbentuk IP literal, periksa langsung
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_disallowed_ip(literal_ip):
            raise VideoUrlNotAllowedError(
                f"Alamat IP '{hostname}' tidak diizinkan (lokal/privat)."
            )
        return url

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_infos = dns_resolver(hostname, port)
    except socket.gaierror as exc:
        raise VideoDownloadFailedError(
            f"Gagal melakukan resolve DNS untuk host '{hostname}': {exc}"
        ) from exc

    resolved_ips: list[str] = []
    for entry in addr_infos:
        sockaddr = entry[4] if len(entry) >= 5 else None
        if sockaddr and len(sockaddr) >= 1:
            ip_raw = str(sockaddr[0]).split("%")[0]
            resolved_ips.append(ip_raw)

    if not resolved_ips:
        raise VideoDownloadFailedError(
            f"Host '{hostname}' tidak mengembalikan alamat IP saat resolve DNS."
        )

    for ip_str in resolved_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise VideoUrlNotAllowedError(
                f"Alamat IP hasil DNS tidak valid untuk '{hostname}': {ip_str}"
            ) from exc
        if _is_disallowed_ip(ip_obj):
            raise VideoUrlNotAllowedError(
                f"Host '{hostname}' mengarah ke IP lokal/privat ({ip_str}) dan ditolak."
            )

    return url


class YtDlpDownloader:
    """Downloader video berbasis yt-dlp dengan batas ukuran, durasi, domain, dan timeout."""

    def __init__(
        self,
        settings: Settings,
        dns_resolver: DnsResolver = _default_dns_resolver,
        ydl_factory: YdlFactory = _default_ydl_factory,
    ) -> None:
        self.settings = settings
        self.dns_resolver = dns_resolver
        self.ydl_factory = ydl_factory

    def download(
        self,
        url: str,
        video_id: str,
        storage: StorageBackend,
    ) -> DownloadedVideo:
        validate_url_security(
            url=url,
            allowed_domains=self.settings.allowed_url_domains,
            dns_resolver=self.dns_resolver,
        )

        total_timeout = max(1.0, float(self.settings.YTDLP_TIMEOUT_SECONDS))
        deadline = time.monotonic() + total_timeout
        cancel_event = threading.Event()
        done_event = threading.Event()

        def _worker() -> DownloadedVideo:
            tmp_dir = Path(tempfile.mkdtemp(prefix="clipper_dl_"))
            try:
                return self._download_into_temp(
                    url=url,
                    video_id=video_id,
                    storage=storage,
                    tmp_dir=tmp_dir,
                    deadline=deadline,
                    cancel_event=cancel_event,
                )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                done_event.set()

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(_worker)
        try:
            return future.result(timeout=total_timeout)
        except FuturesTimeoutError as exc:
            cancel_event.set()
            # Tunggu sebentar agar hook yt-dlp sempat membatalkan dan membersihkan tmp_dir
            done_event.wait(timeout=2.0)
            raise VideoDownloadTimeoutError(
                f"Unduhan video melewati batas timeout total ({total_timeout:.0f} detik)."
            ) from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _download_into_temp(
        self,
        url: str,
        video_id: str,
        storage: StorageBackend,
        tmp_dir: Path,
        deadline: float,
        cancel_event: threading.Event,
    ) -> DownloadedVideo:
        max_bytes = self.settings.max_upload_bytes
        max_seconds = self.settings.max_video_seconds
        max_minutes = self.settings.MAX_VIDEO_MINUTES

        def _check_deadline() -> None:
            if cancel_event.is_set() or time.monotonic() > deadline:
                raise _InternalCancelledError(
                    f"Unduhan melewati batas timeout total ({self.settings.YTDLP_TIMEOUT_SECONDS:.0f} detik)."
                )

        def _match_filter(info: dict[str, Any], *, incomplete: bool = False):
            del incomplete
            if info.get("is_live"):
                return "Live stream tidak didukung."
            dur = info.get("duration")
            if dur is not None and float(dur) > max_seconds:
                return (
                    f"Durasi video ({float(dur):.0f} detik) melebihi batas maksimum "
                    f"{max_minutes} menit ({max_seconds} detik)."
                )
            return None

        def _progress_hook(status_dict: dict[str, Any]) -> None:
            _check_deadline()
            downloaded = status_dict.get("downloaded_bytes") or 0
            total = status_dict.get("total_bytes") or status_dict.get("total_bytes_estimate") or 0
            if downloaded > max_bytes or total > max_bytes:
                raise VideoTooLargeError(
                    f"Ukuran video melebihi batas maksimum {self.settings.MAX_UPLOAD_MB} MB."
                )

        remaining = max(1.0, deadline - time.monotonic())
        ydl_opts: dict[str, Any] = {
            "outtmpl": str(tmp_dir / "downloaded.%(ext)s"),
            "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/bestvideo+bestaudio/best",
            "merge_output_format": "mp4",
            "noplaylist": True,
            "max_filesize": max_bytes,
            "socket_timeout": min(20.0, remaining),
            "retries": 1,
            "quiet": True,
            "no_warnings": True,
            "match_filter": _match_filter,
            "progress_hooks": [_progress_hook],
        }

        try:
            import yt_dlp

            download_exc_type = yt_dlp.utils.DownloadError
        except Exception:
            download_exc_type = Exception

        try:
            with self.ydl_factory(ydl_opts) as ydl:
                _check_deadline()
                meta = ydl.extract_info(url, download=False)
                if not isinstance(meta, dict):
                    raise VideoDownloadFailedError("Gagal membaca metadata video dari URL.")

                if meta.get("is_live"):
                    raise VideoTooLongError("Video live stream tidak didukung.")

                duration = meta.get("duration")
                if duration is not None and float(duration) > max_seconds:
                    raise VideoTooLongError(
                        f"Durasi video ({float(duration):.0f} detik) melebihi batas maksimum "
                        f"{max_minutes} menit ({max_seconds} detik)."
                    )

                est_size = meta.get("filesize") or meta.get("filesize_approx")
                if est_size is not None and int(est_size) > max_bytes:
                    raise VideoTooLargeError(
                        f"Ukuran video melebihi batas maksimum {self.settings.MAX_UPLOAD_MB} MB."
                    )

                _check_deadline()
                info = ydl.extract_info(url, download=True)
                if not isinstance(info, dict):
                    info = meta
        except _InternalCancelledError as exc:
            raise VideoDownloadTimeoutError(str(exc)) from exc
        except (VideoTooLongError, VideoTooLargeError, VideoUrlNotAllowedError):
            raise
        except download_exc_type as exc:
            msg = str(exc)
            lower = msg.lower()
            if "max-filesize" in lower or "max_filesize" in lower or "file is larger" in lower:
                raise VideoTooLargeError(
                    f"Ukuran video melebihi batas maksimum {self.settings.MAX_UPLOAD_MB} MB."
                ) from exc
            if "durasi video" in lower or "live stream" in lower:
                raise VideoTooLongError(msg) from exc
            raise VideoDownloadFailedError(
                f"Gagal mengunduh video dari URL: {msg}"
            ) from exc
        except Exception as exc:
            raise VideoDownloadFailedError(
                f"Terjadi kesalahan saat mengunduh video: {exc}"
            ) from exc

        downloaded_files = [
            p
            for p in sorted(tmp_dir.iterdir())
            if p.is_file() and not p.name.endswith((".part", ".ytdl"))
        ]
        if not downloaded_files:
            raise VideoDownloadFailedError(
                "Unduhan selesai namun file video tidak ditemukan (kemungkinan melebihi batas ukuran atau ditolak filter)."
            )

        target_file = downloaded_files[0]
        if target_file.stat().st_size > max_bytes:
            raise VideoTooLargeError(
                f"Ukuran video melebihi batas maksimum {self.settings.MAX_UPLOAD_MB} MB."
            )

        ext = target_file.suffix.lower() or ".mp4"
        try:
            with target_file.open("rb") as f:
                stored = storage.save_video(
                    video_id=video_id,
                    extension=ext,
                    file_obj=f,
                    max_bytes=max_bytes,
                )
        except FileTooLargeError as exc:
            raise VideoTooLargeError(str(exc)) from exc
        except EmptyFileError as exc:
            raise VideoDownloadFailedError(str(exc)) from exc

        final_duration = info.get("duration") if isinstance(info, dict) else None
        title = info.get("title") if isinstance(info, dict) else None
        return DownloadedVideo(
            stored=stored,
            title=str(title) if title is not None else None,
            duration_seconds=float(final_duration) if final_duration is not None else None,
        )
