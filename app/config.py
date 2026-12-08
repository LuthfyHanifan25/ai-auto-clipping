from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Konfigurasi aplikasi yang dimuat dari file .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Transkripsi (Modul 1)
    WHISPER_MODEL: str = "small"
    WHISPER_LANGUAGE: str = "id"
    WHISPER_DEVICE: str = "auto"
    WHISPER_COMPUTE_TYPE: str = "default"

    # Storage & upload (Modul 1 & URL download)
    MAX_UPLOAD_MB: int = 500
    MAX_VIDEO_MINUTES: int = 60
    YTDLP_TIMEOUT_SECONDS: float = 120.0
    ALLOWED_URL_DOMAINS: str = "youtube.com,youtu.be"
    STORAGE_DIR: Path = Path("storage")
    ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
    )

    # AI Layer (Modul 2)
    AI_PROVIDER: str = "ollama"
    AI_MODEL: str = "gemma3:4b"
    AI_TEMPERATURE: float = 0.2
    AI_NUM_CTX: int = 4096
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    AI_TIMEOUT_SECONDS: float = 120.0
    AI_MAX_RETRIES: int = 2
    TRANSCRIPT_CHUNK_SECONDS: float = 600.0
    TIMESTAMP_SNAP_TOLERANCE_SECONDS: float = 2.0
    CLOUD_API_KEY: str = ""

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def max_video_seconds(self) -> int:
        return self.MAX_VIDEO_MINUTES * 60

    @property
    def allowed_url_domains(self) -> tuple[str, ...]:
        domains = []
        for raw in self.ALLOWED_URL_DOMAINS.split(","):
            cleaned = raw.strip().lower().lstrip(".").rstrip(".")
            if cleaned:
                domains.append(cleaned)
        return tuple(domains)


@lru_cache
def get_settings() -> Settings:
    return Settings()
