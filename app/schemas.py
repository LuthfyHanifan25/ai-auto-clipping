from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator


class HealthResponse(BaseModel):
    status: str = "ok"
    module: str = "modul-1"


class VideoUploadResponse(BaseModel):
    video_id: str
    filename: str
    content_type: str | None = None
    size_bytes: int
    storage_key: str
    has_permission: bool


class VideoFromUrlRequest(BaseModel):
    url: HttpUrl
    has_permission: bool


class VideoFromUrlResponse(BaseModel):
    video_id: str
    filename: str
    size_bytes: int
    storage_key: str
    has_permission: bool
    source_url: str
    duration_seconds: float | None = None
    title: str | None = None


class VideoMetadata(BaseModel):
    video_id: str
    source_type: Literal["upload", "url"]
    source_url: str | None = None
    has_permission: bool
    permission_statement: str
    filename: str
    size_bytes: int
    duration_seconds: float | None = None
    title: str | None = None
    created_at: str


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    probability: float | None = None


class TranscriptSegment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[WordTimestamp] = Field(default_factory=list)


class TranscriptResponse(BaseModel):
    video_id: str
    language: str
    language_probability: float | None = None
    duration: float | None = None
    text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


LogoPosition = Literal["top-left", "top-right", "bottom-left", "bottom-right"]


class LogoConfig(BaseModel):
    """Konfigurasi overlay logo; default aman menghindari bawah dan sisi kanan."""

    position: LogoPosition = "top-left"
    size_percent: float = Field(default=12.0, ge=3.0, le=40.0)
    opacity: float = Field(default=0.85, ge=0.1, le=1.0)
    margin_percent: float = Field(default=5.0, ge=0.0, le=20.0)
    show: bool = True


class BriefParameters(BaseModel):
    """Parameter clipping hasil parsing brief oleh LLM."""

    jumlah_klip: int = Field(default=3, ge=1, le=20)
    durasi_min: int = Field(default=20, ge=5, le=300)
    durasi_max: int = Field(default=60, ge=10, le=600)
    gaya: str = Field(default="informatif dan menarik", min_length=1)
    bahasa: str = Field(default="id", min_length=2)
    logo: LogoConfig = Field(default_factory=LogoConfig)

    @model_validator(mode="after")
    def validate_duration_range(self) -> "BriefParameters":
        if self.durasi_max < self.durasi_min:
            raise ValueError("durasi_max harus lebih besar atau sama dengan durasi_min")
        return self


class SelectedSegment(BaseModel):
    """Segmen klip terpilih dari transkrip."""

    start: float = Field(..., ge=0.0)
    end: float = Field(..., gt=0.0)
    skor: float = Field(..., ge=0.0, le=100.0)
    judul: str = Field(..., min_length=1)
    hook: str = Field(..., min_length=1)
    alasan: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_time_order(self) -> "SelectedSegment":
        if self.end <= self.start:
            raise ValueError("end harus lebih besar dari start")
        return self


class SegmentSelectionResult(BaseModel):
    """Hasil pemilihan segmen setelah snap, validasi durasi, dan deduplikasi."""

    video_id: str
    parameters: BriefParameters
    segments: list[SelectedSegment] = Field(default_factory=list)
    discarded_count: int = 0
    warnings: list[str] = Field(default_factory=list)
    raw_responses: list[str] = Field(default_factory=list)


class BriefParseRequest(BaseModel):
    brief: str = Field(..., min_length=1)


class SegmentSelectionRequest(BaseModel):
    brief: str | None = None
    parameters: BriefParameters | None = None

    @model_validator(mode="after")
    def validate_input(self) -> "SegmentSelectionRequest":
        has_brief = bool(self.brief and self.brief.strip())
        if not has_brief and self.parameters is None:
            raise ValueError("Harus mengisi 'brief' atau 'parameters'")
        return self
