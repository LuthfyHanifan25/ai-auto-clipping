from pydantic import BaseModel, Field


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
