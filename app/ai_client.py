from dataclasses import dataclass, field
import json
import logging
import re
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import Settings
from app.schemas import (
    BriefParameters,
    SegmentSelectionResult,
    SelectedSegment,
    TranscriptResponse,
    TranscriptSegment,
)

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL
)


class AIClientError(Exception):
    """Base error untuk seluruh kegagalan AI layer."""


class AIConnectionError(AIClientError):
    """Gagal terhubung ke server LLM (mis. Ollama mati)."""


class AITimeoutError(AIClientError):
    """Permintaan ke server LLM melebihi batas waktu."""


class AIModelNotFoundError(AIClientError):
    """Model yang diminta belum tersedia / belum di-pull di provider."""


class AIValidationError(AIClientError):
    """Output LLM tidak valid JSON / gagal validasi Pydantic setelah retry."""


class AIProviderNotSupportedError(AIClientError):
    """AI_PROVIDER di .env tidak dikenal atau belum dikonfigurasi."""


class _SegmentCandidatesPayload(BaseModel):
    segments: list[SelectedSegment] = Field(default_factory=list)


@dataclass
class LLMChatResult:
    content: str
    raw_text: str
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    done_reason: str | None = None
    warnings: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    """Abstraksi provider LLM agar bisa diganti lewat .env tanpa ubah kode lain."""

    def chat_json(
        self,
        messages: list[dict[str, str]],
        json_schema: dict | None = None,
    ) -> LLMChatResult: ...


class OllamaProvider:
    """Adapter provider untuk Ollama lokal (/api/chat)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float,
        num_ctx: int,
        timeout_seconds: float,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    def _post_chat(self, payload: dict) -> dict:
        url = f"{self.base_url}/api/chat"
        if self._http_client is not None:
            response = self._http_client.post(
                url, json=payload, timeout=self.timeout_seconds
            )
            response.raise_for_status()
            return response.json()

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

    def chat_json(
        self,
        messages: list[dict[str, str]],
        json_schema: dict | None = None,
    ) -> LLMChatResult:
        del json_schema
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        # Matikan mode berpikir qwen3 agar output JSON tidak rusak/terhabiskan tokennya.
        if "qwen3" in self.model.lower():
            payload["think"] = False

        try:
            data = self._post_chat(payload)
        except httpx.ConnectError as exc:
            raise AIConnectionError(
                f"Tidak dapat terhubung ke Ollama di {self.base_url}. "
                "Pastikan service Ollama sedang berjalan."
            ) from exc
        except httpx.TimeoutException as exc:
            raise AITimeoutError(
                f"Permintaan ke Ollama ({self.model}) timeout setelah "
                f"{self.timeout_seconds} detik."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            body = exc.response.text
            if status_code == 400 and "think" in payload and "think" in body.lower():
                # Fallback jika versi Ollama tidak mengenal parameter 'think'
                payload_without_think = {k: v for k, v in payload.items() if k != "think"}
                try:
                    data = self._post_chat(payload_without_think)
                except httpx.HTTPError as retry_exc:
                    raise AIClientError(
                        f"Gagal memanggil Ollama: {retry_exc}"
                    ) from retry_exc
            elif status_code == 404 or "not found" in body.lower():
                raise AIModelNotFoundError(
                    f"Model '{self.model}' belum tersedia di Ollama. "
                    f"Jalankan: ollama pull {self.model}"
                ) from exc
            else:
                raise AIClientError(
                    f"Ollama mengembalikan error HTTP {status_code}: {body}"
                ) from exc
        except httpx.HTTPError as exc:
            raise AIClientError(f"Error komunikasi HTTP ke Ollama: {exc}") from exc

        message = data.get("message") or {}
        raw_content = str(message.get("content") or "")
        thinking_text = str(message.get("thinking") or "")
        done_reason = data.get("done_reason")
        prompt_eval_count = data.get("prompt_eval_count")
        eval_count = data.get("eval_count")

        if not raw_content.strip() and thinking_text.strip():
            raw_text = thinking_text
        else:
            raw_text = raw_content

        return LLMChatResult(
            content=raw_content,
            raw_text=raw_text,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            done_reason=done_reason,
        )


def _estimate_tokens(text: str) -> int:
    """Estimasi konservatif jumlah token untuk teks Indonesia + timestamp."""
    if not text:
        return 0
    return max(1, (len(text) + 2) // 3)


def _extract_json_text(raw_text: str) -> str:
    """Bersihkan tag <think>, markdown code fence, dan teks pengantar di sekitar JSON."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()

    # Tangani kasus <think> tidak tertutup (misal terpotong sebelum </think>)
    if "<think>" in cleaned.lower():
        brace_idx = cleaned.find("{")
        bracket_idx = cleaned.find("[")
        candidates = [idx for idx in (brace_idx, bracket_idx) if idx != -1]
        if candidates:
            cleaned = cleaned[min(candidates) :].strip()
        else:
            cleaned = re.split(r"<think>", cleaned, flags=re.IGNORECASE)[0].strip()

    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    if not cleaned:
        raise ValueError("Respons LLM kosong setelah membersihkan tag berpikir.")

    if not (cleaned.startswith("{") or cleaned.startswith("[")):
        first_obj = cleaned.find("{")
        last_obj = cleaned.rfind("}")
        if first_obj != -1 and last_obj > first_obj:
            cleaned = cleaned[first_obj : last_obj + 1]

    return cleaned


def _build_provider(settings: Settings, http_client: httpx.Client | None = None) -> LLMProvider:
    provider_name = settings.AI_PROVIDER.strip().lower()
    if provider_name == "ollama":
        return OllamaProvider(
            base_url=settings.OLLAMA_BASE_URL,
            model=settings.AI_MODEL,
            temperature=settings.AI_TEMPERATURE,
            num_ctx=settings.AI_NUM_CTX,
            timeout_seconds=settings.AI_TIMEOUT_SECONDS,
            http_client=http_client,
        )

    raise AIProviderNotSupportedError(
        f"AI_PROVIDER '{settings.AI_PROVIDER}' belum didukung. "
        "Gunakan 'ollama' di .env atau tambahkan adapter provider di app/ai_client.py."
    )


class AIClient:
    """Satu-satunya gerbang pemanggilan LLM di seluruh aplikasi."""

    def __init__(
        self,
        settings: Settings,
        provider: LLMProvider | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider or _build_provider(settings, http_client=http_client)

    def _generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[TModel],
    ) -> tuple[TModel, str, list[str]]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        warnings: list[str] = []

        estimated_prompt_tokens = _estimate_tokens(system_prompt) + _estimate_tokens(
            user_prompt
        )
        if estimated_prompt_tokens >= self.settings.AI_NUM_CTX:
            msg = (
                f"Estimasi prompt ({estimated_prompt_tokens} token) mencapai/melebihi "
                f"AI_NUM_CTX ({self.settings.AI_NUM_CTX} token); input berisiko terpotong."
            )
            logger.warning(msg)
            warnings.append(msg)

        max_attempts = 1 + max(0, self.settings.AI_MAX_RETRIES)
        last_error: Exception | None = None
        last_raw_text = ""
        schema = response_model.model_json_schema()

        for attempt in range(max_attempts):
            chat_result = self.provider.chat_json(messages, json_schema=schema)
            warnings.extend(chat_result.warnings)
            if chat_result.done_reason == "length":
                msg = (
                    f"Output LLM ({self.settings.AI_MODEL}) terpotong karena batas "
                    "panjang (done_reason=length)."
                )
                logger.warning(msg)
                warnings.append(msg)
            if (
                chat_result.prompt_eval_count is not None
                and chat_result.prompt_eval_count >= self.settings.AI_NUM_CTX
            ):
                msg = (
                    f"Prompt mencapai batas AI_NUM_CTX ({chat_result.prompt_eval_count}/"
                    f"{self.settings.AI_NUM_CTX} token); konteks mungkin terpotong."
                )
                logger.warning(msg)
                warnings.append(msg)
            last_raw_text = chat_result.raw_text

            try:
                json_str = _extract_json_text(chat_result.content or chat_result.raw_text)
                parsed = json.loads(json_str)
                validated = response_model.model_validate(parsed)
                return validated, last_raw_text, warnings
            except (ValueError, json.JSONDecodeError, ValidationError) as exc:
                last_error = exc
                logger.warning(
                    "Validasi JSON LLM gagal pada percobaan %d/%d: %s",
                    attempt + 1,
                    max_attempts,
                    exc,
                )
                if attempt + 1 < max_attempts:
                    messages = [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": (
                                f"{user_prompt}\n\n"
                                f"Catatan: output percobaan sebelumnya tidak valid ({exc}). "
                                "Pastikan mengembalikan HANYA JSON valid sesuai skema."
                            ),
                        },
                    ]

        raise AIValidationError(
            f"Output LLM gagal divalidasi setelah {self.settings.AI_MAX_RETRIES} "
            f"kali retry: {last_error}"
        )

    def parse_brief(self, brief: str) -> BriefParameters:
        """Ubah brief teks bebas menjadi JSON parameter tervalidasi."""
        system_prompt = (
            "Kamu adalah asisten perencana video pendek (9:16). "
            "Ekstrak parameter dari brief pengguna menjadi satu objek JSON.\n"
            "Aturan:\n"
            "1. Utamakan angka dan instruksi dari brief pengguna (misal jika user menulis "
            "'20-50 detik', isi durasi_min=20 dan durasi_max=50; jika menulis 'tanpa logo', "
            "isi logo.show=false).\n"
            "2. Jika ada field yang TIDAK disebut di brief atau ambigu, pakai default aman:\n"
            '   jumlah_klip=3, durasi_min=20, durasi_max=60, gaya="informatif dan menarik", '
            'bahasa="id", logo={"position": "top-left", "size_percent": 12.0, '
            '"opacity": 0.85, "margin_percent": 5.0, "show": true}.\n'
            '3. Pilihan logo.position: "top-left", "top-right", "bottom-left", "bottom-right" '
            '(default "top-left" menghindari area bawah & sisi kanan).\n'
            "4. Kembalikan HANYA JSON valid berisi key: jumlah_klip, durasi_min, durasi_max, "
            "gaya, bahasa, logo."
        )
        user_prompt = f"Brief pengguna:\n{brief.strip()}"
        parsed, _, _ = self._generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=BriefParameters,
        )
        return parsed

    def _chunk_transcript_segments(
        self,
        segments: list[TranscriptSegment],
        system_prompt: str,
        prompt_header: str,
    ) -> tuple[list[list[str]], list[str]]:
        """Potong transkrip per ~10 menit sekaligus memastikan tiap chunk muat di AI_NUM_CTX."""
        warnings: list[str] = []
        non_empty = [seg for seg in segments if seg.text.strip()]
        if not non_empty:
            return [], warnings

        output_reserve = min(1024, max(512, self.settings.AI_NUM_CTX // 4))
        overhead_tokens = (
            _estimate_tokens(system_prompt)
            + _estimate_tokens(prompt_header)
            + output_reserve
        )
        max_chunk_tokens = max(256, self.settings.AI_NUM_CTX - overhead_tokens)

        if overhead_tokens >= self.settings.AI_NUM_CTX - 256:
            msg = (
                f"AI_NUM_CTX ({self.settings.AI_NUM_CTX}) terlalu sempit untuk "
                "overhead prompt; ruang transkrip dibatasi minimal."
            )
            logger.warning(msg)
            warnings.append(msg)

        chunks: list[list[str]] = []
        current_lines: list[str] = []
        current_tokens = 0
        chunk_start_time = non_empty[0].start

        for seg in non_empty:
            line = f"[{seg.start:.2f}-{seg.end:.2f}] {seg.text.strip()}"
            line_tokens = _estimate_tokens(line)

            if line_tokens > max_chunk_tokens:
                max_chars = max(40, max_chunk_tokens * 3 - 25)
                prefix = f"[{seg.start:.2f}-{seg.end:.2f}] "
                body_limit = max(20, max_chars - len(prefix))
                line = f"{prefix}{seg.text.strip()[:body_limit]}..."
                line_tokens = _estimate_tokens(line)
                warn = (
                    f"Segmen [{seg.start:.2f}-{seg.end:.2f}] melebihi kapasitas "
                    "AI_NUM_CTX dan dipotong agar muat."
                )
                logger.warning(warn)
                warnings.append(warn)

            exceeds_time = (
                bool(current_lines)
                and (seg.end - chunk_start_time) > self.settings.TRANSCRIPT_CHUNK_SECONDS
            )
            exceeds_ctx = (
                bool(current_lines)
                and (current_tokens + line_tokens) > max_chunk_tokens
            )

            if exceeds_time or exceeds_ctx:
                chunks.append(current_lines)
                current_lines = []
                current_tokens = 0
                chunk_start_time = seg.start

            current_lines.append(line)
            current_tokens += line_tokens

        if current_lines:
            chunks.append(current_lines)

        return chunks, warnings

    @staticmethod
    def _snap_and_validate_segments(
        candidates: list[SelectedSegment],
        transcript: TranscriptResponse,
        params: BriefParameters,
        tolerance: float,
    ) -> tuple[list[SelectedSegment], int]:
        """Snap timestamp ke batas segmen terdekat, lalu validasi rentang & durasi."""
        non_empty = [seg for seg in transcript.segments if seg.text.strip()]
        if not non_empty:
            non_empty = list(transcript.segments)
        if not non_empty:
            return [], len(candidates)

        start_bounds = [float(seg.start) for seg in non_empty]
        end_bounds = [float(seg.end) for seg in non_empty]
        t_min = min(start_bounds)
        t_max = (
            float(transcript.duration)
            if transcript.duration is not None
            else max(end_bounds)
        )

        valid_segments: list[SelectedSegment] = []
        discarded = 0

        for cand in candidates:
            if cand.start < t_min - tolerance or cand.end > t_max + tolerance:
                discarded += 1
                continue

            nearest_start = min(start_bounds, key=lambda b: abs(b - cand.start))
            nearest_end = min(end_bounds, key=lambda b: abs(b - cand.end))

            if (
                abs(nearest_start - cand.start) > tolerance
                or abs(nearest_end - cand.end) > tolerance
            ):
                discarded += 1
                continue

            if nearest_end <= nearest_start:
                discarded += 1
                continue

            duration = nearest_end - nearest_start
            if (
                duration < params.durasi_min - 1e-3
                or duration > params.durasi_max + 1e-3
            ):
                discarded += 1
                continue

            valid_segments.append(
                SelectedSegment(
                    start=round(nearest_start, 3),
                    end=round(nearest_end, 3),
                    skor=cand.skor,
                    judul=cand.judul.strip(),
                    hook=cand.hook.strip(),
                    alasan=cand.alasan.strip(),
                )
            )

        return valid_segments, discarded

    @staticmethod
    def _deduplicate_overlaps(
        segments: list[SelectedSegment],
        max_clips: int,
    ) -> list[SelectedSegment]:
        """Buang segmen yang saling tumpang tindih dengan mempertahankan skor tertinggi."""
        ranked = sorted(segments, key=lambda s: (-s.skor, s.start, s.end))
        kept: list[SelectedSegment] = []

        for seg in ranked:
            overlaps = any(
                seg.start < existing.end and existing.start < seg.end
                for existing in kept
            )
            if not overlaps:
                kept.append(seg)
                if len(kept) >= max_clips:
                    break

        return kept

    def select_segments(
        self,
        transcript: TranscriptResponse,
        params: BriefParameters,
    ) -> SegmentSelectionResult:
        """Pilih segmen terbaik dari transkrip, potong per ~10 menit, snap & validasi."""
        if not transcript.segments:
            return SegmentSelectionResult(
                video_id=transcript.video_id,
                parameters=params,
                segments=[],
                discarded_count=0,
                warnings=["Transkrip kosong; tidak ada segmen untuk dipilih."],
            )

        system_prompt = (
            "Kamu adalah editor video pendek profesional. "
            "Pilih segmen paling menarik dari transkrip berikut sesuai parameter.\n"
            "Aturan wajib:\n"
            "1. Gunakan angka timestamp start dan end PERSIS dari label [start-end] pada transkrip.\n"
            "2. Durasi setiap segmen (end - start) WAJIB berada di antara "
            f"{params.durasi_min} hingga {params.durasi_max} detik.\n"
            "3. Skor bernilai 0 sampai 100.\n"
            "4. Jangan mengarang timestamp di luar transkrip.\n"
            "5. Jika tidak ada segmen yang cocok pada bagian ini, kembalikan {\"segments\": []}.\n\n"
            "Kembalikan HANYA JSON valid dengan format:\n"
            '{"segments": [{"start": 0.0, "end": 30.0, "skor": 85, '
            '"judul": "...", "hook": "...", "alasan": "..."}]}'
        )
        prompt_header = (
            f"Target jumlah klip: {params.jumlah_klip}\n"
            f"Durasi klip: {params.durasi_min}-{params.durasi_max} detik\n"
            f"Gaya konten: {params.gaya}\n"
            f"Bahasa: {params.bahasa}\n\n"
            "Transkrip ([start-end] teks):\n"
        )

        chunks, chunk_warnings = self._chunk_transcript_segments(
            segments=transcript.segments,
            system_prompt=system_prompt,
            prompt_header=prompt_header,
        )

        all_candidates: list[SelectedSegment] = []
        raw_responses: list[str] = []
        all_warnings: list[str] = list(chunk_warnings)

        total_chunks = len(chunks)
        for idx, chunk_lines in enumerate(chunks, start=1):
            chunk_label = (
                f"Bagian {idx}/{total_chunks}:\n" if total_chunks > 1 else ""
            )
            user_prompt = f"{prompt_header}{chunk_label}" + "\n".join(chunk_lines)
            payload, raw_text, call_warnings = self._generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=_SegmentCandidatesPayload,
            )
            raw_responses.append(raw_text)
            all_warnings.extend(call_warnings)
            all_candidates.extend(payload.segments)

        snapped_valid, discarded_count = self._snap_and_validate_segments(
            candidates=all_candidates,
            transcript=transcript,
            params=params,
            tolerance=self.settings.TIMESTAMP_SNAP_TOLERANCE_SECONDS,
        )
        final_segments = self._deduplicate_overlaps(
            segments=snapped_valid,
            max_clips=params.jumlah_klip,
        )
        # Hitung juga segmen valid yang gugur karena tumpang tindih atau melebihi kuota?
        # discarded_count khusus mencatat segmen yang ditolak karena timestamp/durasi tidak valid.
        dedup_warnings = list(dict.fromkeys(all_warnings))

        return SegmentSelectionResult(
            video_id=transcript.video_id,
            parameters=params,
            segments=final_segments,
            discarded_count=discarded_count,
            warnings=dedup_warnings,
            raw_responses=raw_responses,
        )
