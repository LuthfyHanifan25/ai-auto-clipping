from pathlib import Path
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status

from app.config import Settings, get_settings
from app.schemas import HealthResponse, TranscriptResponse, VideoUploadResponse
from app.storage import (
    EmptyFileError,
    FileTooLargeError,
    LocalStorage,
    StorageBackend,
    TranscriptNotFoundError,
    VideoNotFoundError,
)
from app.transcription import Transcriber, WhisperTranscriber


def _validate_upload_format(
    filename: str | None,
    content_type: str | None,
    allowed_extensions: tuple[str, ...],
) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed_extensions:
        allowed = ", ".join(allowed_extensions)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Format video tidak didukung. Format yang diizinkan: {allowed}",
        )

    if content_type and not (
        content_type.startswith("video/")
        or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Content-Type tidak valid untuk video: {content_type}",
        )
    return ext


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
    transcriber: Transcriber | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_storage = storage or LocalStorage(app_settings.STORAGE_DIR)
    app_transcriber = transcriber or WhisperTranscriber(
        model_size=app_settings.WHISPER_MODEL,
        language=app_settings.WHISPER_LANGUAGE,
        device=app_settings.WHISPER_DEVICE,
        compute_type=app_settings.WHISPER_COMPUTE_TYPE,
    )

    application = FastAPI(
        title="AI Auto-Clipping API",
        version="0.1.0",
        description="Modul 1: Upload video ke storage lokal dan transkripsi per kata.",
    )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @application.post(
        "/videos/upload",
        response_model=VideoUploadResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def upload_video(
        file: UploadFile = File(...),
        has_permission: bool = Form(
            ...,
            description="User wajib menyatakan memiliki izin atas video yang diupload.",
        ),
    ) -> VideoUploadResponse:
        if not has_permission:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Anda wajib menyatakan memiliki izin atas video yang diupload.",
            )

        ext = _validate_upload_format(
            filename=file.filename,
            content_type=file.content_type,
            allowed_extensions=app_settings.ALLOWED_VIDEO_EXTENSIONS,
        )

        video_id = uuid.uuid4().hex
        try:
            stored = app_storage.save_video(
                video_id=video_id,
                extension=ext,
                file_obj=file.file,
                max_bytes=app_settings.max_upload_bytes,
            )
        except FileTooLargeError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=str(exc),
            ) from exc
        except EmptyFileError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return VideoUploadResponse(
            video_id=stored.video_id,
            filename=file.filename or f"source{ext}",
            content_type=file.content_type,
            size_bytes=stored.size_bytes,
            storage_key=stored.storage_key,
            has_permission=has_permission,
        )

    @application.post(
        "/videos/{video_id}/transcribe",
        response_model=TranscriptResponse,
    )
    def transcribe_video(video_id: str) -> TranscriptResponse:
        try:
            video_path = app_storage.get_video_path(video_id)
        except VideoNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        try:
            transcript = app_transcriber.transcribe(
                video_id=video_id,
                video_path=video_path,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Gagal melakukan transkripsi video: {exc}",
            ) from exc

        app_storage.save_transcript(video_id, transcript)
        return transcript

    @application.get(
        "/videos/{video_id}/transcript",
        response_model=TranscriptResponse,
    )
    def get_transcript(video_id: str) -> TranscriptResponse:
        try:
            return app_storage.load_transcript(video_id)
        except (VideoNotFoundError, TranscriptNotFoundError) as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return application


app = create_app()
