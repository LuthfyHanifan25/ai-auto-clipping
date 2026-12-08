from datetime import datetime, timezone
from pathlib import Path
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status

from app.ai_client import (
    AIClient,
    AIClientError,
    AIConnectionError,
    AIModelNotFoundError,
    AIProviderNotSupportedError,
    AITimeoutError,
    AIValidationError,
)
from app.config import Settings, get_settings
from app.downloader import (
    DownloadError,
    VideoDownloadFailedError,
    VideoDownloadTimeoutError,
    VideoDownloader,
    VideoTooLargeError,
    VideoTooLongError,
    VideoUrlNotAllowedError,
    YtDlpDownloader,
)
from app.schemas import (
    BriefParameters,
    BriefParseRequest,
    HealthResponse,
    SegmentSelectionRequest,
    SegmentSelectionResult,
    TranscriptResponse,
    VideoFromUrlRequest,
    VideoFromUrlResponse,
    VideoMetadata,
    VideoUploadResponse,
)
from app.storage import (
    AnalysisNotFoundError,
    EmptyFileError,
    FileTooLargeError,
    LocalStorage,
    MetadataNotFoundError,
    StorageBackend,
    TranscriptNotFoundError,
    VideoNotFoundError,
)
from app.transcription import Transcriber, WhisperTranscriber

_PERMISSION_STATEMENT = "User menyatakan memiliki izin atas video ini."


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


def _ai_error_to_http(exc: AIClientError) -> HTTPException:
    if isinstance(exc, (AIConnectionError, AIModelNotFoundError)):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        )
    if isinstance(exc, AITimeoutError):
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        )
    if isinstance(exc, AIValidationError):
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        )
    if isinstance(exc, AIProviderNotSupportedError):
        return HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=str(exc),
    )


def _download_error_to_http(exc: DownloadError) -> HTTPException:
    if isinstance(exc, (VideoUrlNotAllowedError, VideoTooLongError)):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if isinstance(exc, VideoTooLargeError):
        return HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        )
    if isinstance(exc, VideoDownloadTimeoutError):
        return HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        )
    if isinstance(exc, VideoDownloadFailedError):
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=str(exc),
    )


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
    transcriber: Transcriber | None = None,
    ai_client: AIClient | None = None,
    downloader: VideoDownloader | None = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_storage = storage or LocalStorage(app_settings.STORAGE_DIR)
    app_transcriber = transcriber or WhisperTranscriber(
        model_size=app_settings.WHISPER_MODEL,
        language=app_settings.WHISPER_LANGUAGE,
        device=app_settings.WHISPER_DEVICE,
        compute_type=app_settings.WHISPER_COMPUTE_TYPE,
    )
    app_ai_client = ai_client or AIClient(settings=app_settings)
    app_downloader = downloader or YtDlpDownloader(settings=app_settings)

    application = FastAPI(
        title="AI Auto-Clipping API",
        version="0.2.0",
        description="Modul 1 & 2: Upload/URL video, transkripsi per kata, dan AI layer.",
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

        filename = file.filename or f"source{ext}"
        app_storage.save_video_metadata(
            video_id=video_id,
            metadata=VideoMetadata(
                video_id=video_id,
                source_type="upload",
                source_url=None,
                has_permission=has_permission,
                permission_statement=_PERMISSION_STATEMENT,
                filename=filename,
                size_bytes=stored.size_bytes,
                created_at=datetime.now(timezone.utc).isoformat(),
            ),
        )

        return VideoUploadResponse(
            video_id=stored.video_id,
            filename=filename,
            content_type=file.content_type,
            size_bytes=stored.size_bytes,
            storage_key=stored.storage_key,
            has_permission=has_permission,
        )

    @application.post(
        "/videos/from-url",
        response_model=VideoFromUrlResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def download_video_from_url(request: VideoFromUrlRequest) -> VideoFromUrlResponse:
        if not request.has_permission:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Anda wajib menyatakan memiliki izin atas video yang diunduh.",
            )

        video_id = uuid.uuid4().hex
        source_url = str(request.url)
        try:
            downloaded = app_downloader.download(
                url=source_url,
                video_id=video_id,
                storage=app_storage,
            )
        except DownloadError as exc:
            raise _download_error_to_http(exc) from exc

        filename = downloaded.stored.path.name
        app_storage.save_video_metadata(
            video_id=video_id,
            metadata=VideoMetadata(
                video_id=video_id,
                source_type="url",
                source_url=source_url,
                has_permission=request.has_permission,
                permission_statement=_PERMISSION_STATEMENT,
                filename=filename,
                size_bytes=downloaded.stored.size_bytes,
                duration_seconds=downloaded.duration_seconds,
                title=downloaded.title,
                created_at=datetime.now(timezone.utc).isoformat(),
            ),
        )

        return VideoFromUrlResponse(
            video_id=downloaded.stored.video_id,
            filename=filename,
            size_bytes=downloaded.stored.size_bytes,
            storage_key=downloaded.stored.storage_key,
            has_permission=request.has_permission,
            source_url=source_url,
            duration_seconds=downloaded.duration_seconds,
            title=downloaded.title,
        )

    @application.get(
        "/videos/{video_id}/metadata",
        response_model=VideoMetadata,
    )
    def get_video_metadata(video_id: str) -> VideoMetadata:
        try:
            return app_storage.load_video_metadata(video_id)
        except (VideoNotFoundError, MetadataNotFoundError) as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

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

    @application.post("/brief/parse", response_model=BriefParameters)
    def parse_brief(request: BriefParseRequest) -> BriefParameters:
        try:
            return app_ai_client.parse_brief(request.brief)
        except AIClientError as exc:
            raise _ai_error_to_http(exc) from exc

    @application.post(
        "/videos/{video_id}/select-segments",
        response_model=SegmentSelectionResult,
    )
    def select_segments(
        video_id: str,
        request: SegmentSelectionRequest,
    ) -> SegmentSelectionResult:
        try:
            transcript = app_storage.load_transcript(video_id)
        except (VideoNotFoundError, TranscriptNotFoundError) as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        try:
            params = request.parameters or app_ai_client.parse_brief(request.brief or "")
            result = app_ai_client.select_segments(transcript=transcript, params=params)
        except AIClientError as exc:
            raise _ai_error_to_http(exc) from exc

        app_storage.save_analysis(video_id, result)
        return result

    @application.get(
        "/videos/{video_id}/analysis",
        response_model=SegmentSelectionResult,
    )
    def get_analysis(video_id: str) -> SegmentSelectionResult:
        try:
            return app_storage.load_analysis(video_id)
        except (VideoNotFoundError, AnalysisNotFoundError) as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

    return application


app = create_app()
