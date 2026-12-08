from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from typing import BinaryIO

from app.schemas import SegmentSelectionResult, TranscriptResponse, VideoMetadata

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{32}$")
_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class StorageError(Exception):
    """Base error untuk operasi storage."""


class VideoNotFoundError(StorageError):
    """Video tidak ditemukan di storage."""


class MetadataNotFoundError(StorageError):
    """Metadata video belum tersedia di storage."""


class TranscriptNotFoundError(StorageError):
    """Transkrip belum tersedia di storage."""


class AnalysisNotFoundError(StorageError):
    """Hasil analisis segmen belum tersedia di storage."""


class FileTooLargeError(StorageError):
    """Ukuran file melebihi batas maksimum."""


class EmptyFileError(StorageError):
    """File upload kosong."""


@dataclass(frozen=True)
class StoredVideo:
    video_id: str
    storage_key: str
    path: Path
    size_bytes: int


class StorageBackend(ABC):
    """Abstraksi storage agar mudah diganti dari lokal ke S3/R2."""

    @abstractmethod
    def save_video(
        self,
        video_id: str,
        extension: str,
        file_obj: BinaryIO,
        max_bytes: int,
    ) -> StoredVideo:
        """Simpan file video sambil memvalidasi batas ukuran."""

    @abstractmethod
    def get_video_path(self, video_id: str) -> Path:
        """Ambil path lokal video untuk diproses."""

    @abstractmethod
    def save_video_metadata(self, video_id: str, metadata: VideoMetadata) -> str:
        """Simpan metadata video JSON dan kembalikan storage key."""

    @abstractmethod
    def load_video_metadata(self, video_id: str) -> VideoMetadata:
        """Baca metadata video tersimpan."""

    @abstractmethod
    def save_transcript(self, video_id: str, transcript: TranscriptResponse) -> str:
        """Simpan hasil transkripsi JSON dan kembalikan storage key."""

    @abstractmethod
    def load_transcript(self, video_id: str) -> TranscriptResponse:
        """Baca hasil transkripsi tersimpan."""

    @abstractmethod
    def save_analysis(self, video_id: str, analysis: SegmentSelectionResult) -> str:
        """Simpan hasil pemilihan segmen JSON dan kembalikan storage key."""

    @abstractmethod
    def load_analysis(self, video_id: str) -> SegmentSelectionResult:
        """Baca hasil pemilihan segmen tersimpan."""


class LocalStorage(StorageBackend):
    """Implementasi storage menggunakan folder lokal."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.videos_dir = self.base_dir / "videos"
        self.transcripts_dir = self.base_dir / "transcripts"
        self.analyses_dir = self.base_dir / "analyses"
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.analyses_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_video_id(video_id: str) -> None:
        if not _SAFE_ID_RE.match(video_id):
            raise VideoNotFoundError(f"Format video_id tidak valid: {video_id}")

    def save_video(
        self,
        video_id: str,
        extension: str,
        file_obj: BinaryIO,
        max_bytes: int,
    ) -> StoredVideo:
        self._validate_video_id(video_id)
        ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        video_dir = self.videos_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        target_path = video_dir / f"source{ext}"

        total_bytes = 0
        try:
            with target_path.open("wb") as out:
                while chunk := file_obj.read(_CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise FileTooLargeError(
                            f"Ukuran file melebihi batas maksimum ({max_bytes} bytes)."
                        )
                    out.write(chunk)

            if total_bytes == 0:
                raise EmptyFileError("File video yang diupload kosong.")
        except Exception:
            shutil.rmtree(video_dir, ignore_errors=True)
            raise

        storage_key = f"videos/{video_id}/source{ext}"
        return StoredVideo(
            video_id=video_id,
            storage_key=storage_key,
            path=target_path,
            size_bytes=total_bytes,
        )

    def get_video_path(self, video_id: str) -> Path:
        self._validate_video_id(video_id)
        video_dir = self.videos_dir / video_id
        if not video_dir.is_dir():
            raise VideoNotFoundError(f"Video '{video_id}' tidak ditemukan.")

        matches = sorted(video_dir.glob("source.*"))
        if not matches:
            raise VideoNotFoundError(f"File video '{video_id}' tidak ditemukan.")
        return matches[0]

    def save_video_metadata(self, video_id: str, metadata: VideoMetadata) -> str:
        self._validate_video_id(video_id)
        video_dir = self.videos_dir / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        target_path = video_dir / "metadata.json"
        target_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return f"videos/{video_id}/metadata.json"

    def load_video_metadata(self, video_id: str) -> VideoMetadata:
        self._validate_video_id(video_id)
        target_path = self.videos_dir / video_id / "metadata.json"
        if not target_path.is_file():
            raise MetadataNotFoundError(
                f"Metadata untuk video '{video_id}' tidak ditemukan."
            )
        return VideoMetadata.model_validate_json(
            target_path.read_text(encoding="utf-8")
        )

    def save_transcript(self, video_id: str, transcript: TranscriptResponse) -> str:
        self._validate_video_id(video_id)
        target_path = self.transcripts_dir / f"{video_id}.json"
        target_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        return f"transcripts/{video_id}.json"

    def load_transcript(self, video_id: str) -> TranscriptResponse:
        self._validate_video_id(video_id)
        target_path = self.transcripts_dir / f"{video_id}.json"
        if not target_path.is_file():
            raise TranscriptNotFoundError(
                f"Transkrip untuk video '{video_id}' belum tersedia."
            )
        return TranscriptResponse.model_validate_json(
            target_path.read_text(encoding="utf-8")
        )

    def save_analysis(self, video_id: str, analysis: SegmentSelectionResult) -> str:
        self._validate_video_id(video_id)
        target_path = self.analyses_dir / f"{video_id}.json"
        target_path.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")
        return f"analyses/{video_id}.json"

    def load_analysis(self, video_id: str) -> SegmentSelectionResult:
        self._validate_video_id(video_id)
        target_path = self.analyses_dir / f"{video_id}.json"
        if not target_path.is_file():
            raise AnalysisNotFoundError(
                f"Hasil analisis untuk video '{video_id}' belum tersedia."
            )
        return SegmentSelectionResult.model_validate_json(
            target_path.read_text(encoding="utf-8")
        )
