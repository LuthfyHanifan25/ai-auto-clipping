import json
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import pytest

from app.ai_client import (
    AIClient,
    AIConnectionError,
    AIModelNotFoundError,
    AITimeoutError,
    AIValidationError,
    LLMChatResult,
    OllamaProvider,
)
from app.config import Settings, get_settings
from app.main import create_app
from app.schemas import (
    BriefParameters,
    LogoConfig,
    TranscriptResponse,
    TranscriptSegment,
    WordTimestamp,
)
from app.storage import LocalStorage


class FakeProvider:
    """Stub LLMProvider untuk menguji logika AIClient secara deterministik."""

    def __init__(self, responses: list[LLMChatResult | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat_json(
        self,
        messages: list[dict[str, str]],
        json_schema: dict | None = None,
    ) -> LLMChatResult:
        self.calls.append(messages)
        if not self._responses:
            raise AssertionError("FakeProvider kehabisan response stub.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _sample_transcript(video_id: str = "a" * 32) -> TranscriptResponse:
    segments = [
        TranscriptSegment(
            id=0,
            start=0.0,
            end=10.0,
            text="Pembukaan podcast hari ini sangat seru.",
            words=[
                WordTimestamp(word="Pembukaan", start=0.0, end=1.2, probability=0.99),
                WordTimestamp(word="podcast", start=1.2, end=2.0, probability=0.98),
            ],
        ),
        TranscriptSegment(
            id=1,
            start=10.0,
            end=22.0,
            text="Tips pertama mengelola waktu kerja dengan fokus penuh.",
            words=[WordTimestamp(word="Tips", start=10.0, end=10.5, probability=0.97)],
        ),
        TranscriptSegment(
            id=2,
            start=22.0,
            end=35.0,
            text="Jangan lupa matikan notifikasi saat deep work.",
            words=[WordTimestamp(word="Jangan", start=22.0, end=22.5, probability=0.96)],
        ),
        TranscriptSegment(
            id=3,
            start=35.0,
            end=50.0,
            text="Kesalahan terbesar pemula adalah multitasking berlebihan.",
            words=[
                WordTimestamp(word="Kesalahan", start=35.0, end=35.8, probability=0.95)
            ],
        ),
        TranscriptSegment(
            id=4,
            start=50.0,
            end=68.0,
            text="Hasilnya kualitas kerja menurun dan cepat lelah.",
            words=[WordTimestamp(word="Hasilnya", start=50.0, end=50.7, probability=0.95)],
        ),
    ]
    return TranscriptResponse(
        video_id=video_id,
        language="id",
        duration=68.0,
        text=" ".join(s.text for s in segments),
        segments=segments,
    )


def test_parse_brief_and_ambiguous_safe_defaults(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path / "storage")
    payload = {
        "jumlah_klip": 3,
        "durasi_min": 20,
        "durasi_max": 60,
        "gaya": "informatif dan menarik",
        "bahasa": "id",
        "logo": {
            "position": "top-left",
            "size_percent": 12.0,
            "opacity": 0.85,
            "margin_percent": 5.0,
            "show": True,
        },
    }
    provider = FakeProvider(
        [LLMChatResult(content=json.dumps(payload), raw_text=json.dumps(payload))]
    )
    client = AIClient(settings=settings, provider=provider)

    result = client.parse_brief("Tolong buatkan klip singkat yang bagus")
    assert result.jumlah_klip == 3
    assert result.durasi_min == 20
    assert result.durasi_max == 60
    assert result.logo.position == "top-left"
    assert result.logo.show is True


def test_retry_succeeds_on_third_attempt(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path / "storage", AI_MAX_RETRIES=2)
    valid_json = json.dumps(BriefParameters().model_dump())
    provider = FakeProvider(
        [
            LLMChatResult(content="bukan json", raw_text="bukan json"),
            LLMChatResult(content='{"jumlah_klip": 0}', raw_text='{"jumlah_klip": 0}'),
            LLMChatResult(content=valid_json, raw_text=valid_json),
        ]
    )
    client = AIClient(settings=settings, provider=provider)

    result = client.parse_brief("Buat 3 klip")
    assert result.jumlah_klip == 3
    assert len(provider.calls) == 3


def test_retry_exhausted_raises_validation_error(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path / "storage", AI_MAX_RETRIES=2)
    provider = FakeProvider(
        [
            LLMChatResult(content="rusak 1", raw_text="rusak 1"),
            LLMChatResult(content="rusak 2", raw_text="rusak 2"),
            LLMChatResult(content="rusak 3", raw_text="rusak 3"),
        ]
    )
    client = AIClient(settings=settings, provider=provider)

    with pytest.raises(AIValidationError):
        client.parse_brief("Buat 3 klip")
    assert len(provider.calls) == 3


def test_ollama_provider_error_handling() -> None:
    def _provider_with_handler(handler) -> OllamaProvider:
        transport = httpx.MockTransport(handler)
        http_client = httpx.Client(transport=transport)
        return OllamaProvider(
            base_url="http://localhost:11434",
            model="gemma3:4b",
            temperature=0.2,
            num_ctx=4096,
            timeout_seconds=10.0,
            http_client=http_client,
        )

    # 1. ConnectError (Ollama mati)
    def connect_err(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=req)

    with pytest.raises(AIConnectionError):
        _provider_with_handler(connect_err).chat_json([{"role": "user", "content": "hi"}])

    # 2. TimeoutException
    def timeout_err(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=req)

    with pytest.raises(AITimeoutError):
        _provider_with_handler(timeout_err).chat_json([{"role": "user", "content": "hi"}])

    # 3. 404 Model belum di-pull
    def not_found_err(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404, json={"error": "model 'gemma3:4b' not found, try pulling it first"}
        )

    with pytest.raises(AIModelNotFoundError):
        _provider_with_handler(not_found_err).chat_json(
            [{"role": "user", "content": "hi"}]
        )


def test_qwen3_disables_thinking_and_strips_think_tags(tmp_path: Path) -> None:
    captured_payloads: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(req.content.decode("utf-8")))
        raw = (
            "<think>\nSaya sedang menganalisis brief ini...\n</think>\n"
            "```json\n"
            '{"jumlah_klip": 2, "durasi_min": 15, "durasi_max": 45, '
            '"gaya": "padat", "bahasa": "id", '
            '"logo": {"position": "top-left", "size_percent": 10.0, '
            '"opacity": 0.9, "margin_percent": 4.0, "show": true}}'
            "\n```"
        )
        return httpx.Response(200, json={"message": {"content": raw}, "done_reason": "stop"})

    settings = Settings(STORAGE_DIR=tmp_path / "storage", AI_MODEL="qwen3:8b")
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AIClient(settings=settings, http_client=http_client)

    parsed = client.parse_brief("2 klip padat 15-45 detik")
    assert captured_payloads[0]["think"] is False
    assert parsed.jumlah_klip == 2
    assert parsed.durasi_min == 15
    assert parsed.durasi_max == 45


def test_chunking_uses_sentence_format_respects_ctx_and_warns_truncation(
    tmp_path: Path,
) -> None:
    # Buat transkrip 25 menit (75 segmen x 20 detik) dengan word timestamps
    segments = [
        TranscriptSegment(
            id=i,
            start=float(i * 20),
            end=float((i + 1) * 20),
            text=f"Kalimat ke {i} tentang produktivitas dan strategi konten.",
            words=[
                WordTimestamp(
                    word=f"kata_{i}",
                    start=float(i * 20),
                    end=float(i * 20 + 0.5),
                    probability=0.99,
                )
            ],
        )
        for i in range(75)
    ]
    transcript = TranscriptResponse(
        video_id="b" * 32,
        language="id",
        duration=1500.0,
        text=" ".join(s.text for s in segments),
        segments=segments,
    )

    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        AI_NUM_CTX=2048,
        TRANSCRIPT_CHUNK_SECONDS=600.0,
    )

    # Chunk 1 mengembalikan segmen valid, chunk lainnya kosong + peringatan length
    responses = [
        LLMChatResult(
            content=json.dumps(
                {
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 40.0,
                            "skor": 90,
                            "judul": "Pembuka",
                            "hook": "Strategi konten",
                            "alasan": "Kuat",
                        }
                    ]
                }
            ),
            raw_text='{"segments":[...]}',
            done_reason="length",
            prompt_eval_count=2048,
        ),
        LLMChatResult(content='{"segments": []}', raw_text='{"segments": []}'),
        LLMChatResult(content='{"segments": []}', raw_text='{"segments": []}'),
        LLMChatResult(content='{"segments": []}', raw_text='{"segments": []}'),
    ]
    provider = FakeProvider(responses)
    client = AIClient(settings=settings, provider=provider)
    params = BriefParameters(jumlah_klip=3, durasi_min=20, durasi_max=60)

    result = client.select_segments(transcript, params)

    # Harus terpecah menjadi minimal 3 potongan (25 menit / ~10 menit)
    assert len(provider.calls) >= 3
    # Pastikan format yang dikirim adalah [start-end] teks dan BUKAN word timestamp
    first_prompt = provider.calls[0][1]["content"]
    assert "[0.00-20.00] Kalimat ke 0" in first_prompt
    assert "kata_0" not in first_prompt
    assert "probability" not in first_prompt
    # Peringatan truncation tercatat
    assert any("terpotong" in w.lower() for w in result.warnings)


def test_snap_tolerance_duration_validation_and_overlap_dedup(tmp_path: Path) -> None:
    transcript = _sample_transcript()
    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        TIMESTAMP_SNAP_TOLERANCE_SECONDS=2.0,
    )
    params = BriefParameters(jumlah_klip=2, durasi_min=20, durasi_max=40)

    llm_candidates = {
        "segments": [
            # 1. Valid setelah snap: 10.9 -> 10.0, 34.1 -> 35.0 (durasi 25s, skor 80)
            {
                "start": 10.9,
                "end": 34.1,
                "skor": 80,
                "judul": "Klip A",
                "hook": "Hook A",
                "alasan": "Bagus",
            },
            # 2. Tumpang tindih dengan Klip A, tapi skor lebih tinggi (95) -> menang!
            #    21.2 -> 22.0, 49.5 -> 50.0 (durasi 28s)
            {
                "start": 21.2,
                "end": 49.5,
                "skor": 95,
                "judul": "Klip B Terbaik",
                "hook": "Hook B",
                "alasan": "Paling kuat",
            },
            # 3. Meleset jauh (> 2 detik dari boundary): 15.0 (terdekat 10.0 atau 22.0) -> buang
            {
                "start": 15.0,
                "end": 50.0,
                "skor": 99,
                "judul": "Halusinasi Meleset",
                "hook": "Hook C",
                "alasan": "Meleset",
            },
            # 4. Di luar rentang transkrip (end=120 > 68) -> buang
            {
                "start": 50.0,
                "end": 120.0,
                "skor": 98,
                "judul": "Luar Rentang",
                "hook": "Hook D",
                "alasan": "Out of range",
            },
            # 5. Setelah snap (0.0 -> 10.0), durasi 10s < durasi_min (20s) -> buang
            {
                "start": 0.5,
                "end": 10.4,
                "skor": 97,
                "judul": "Terlalu Pendek",
                "hook": "Hook E",
                "alasan": "Kurang durasi",
            },
        ]
    }
    raw = json.dumps(llm_candidates)
    provider = FakeProvider([LLMChatResult(content=raw, raw_text=raw)])
    client = AIClient(settings=settings, provider=provider)

    result = client.select_segments(transcript, params)
    # 3 segmen dibuang (meleset jauh, luar rentang, durasi < 20s)
    assert result.discarded_count == 3
    # Dari Klip A (10-35, skor 80) dan Klip B (22-50, skor 95) yang overlap, hanya Klip B yang dipertahankan
    assert len(result.segments) == 1
    assert result.segments[0].judul == "Klip B Terbaik"
    assert result.segments[0].start == 22.0
    assert result.segments[0].end == 50.0
    assert result.segments[0].skor == 95


def test_modul2_endpoints_and_error_mapping(tmp_path: Path) -> None:
    settings = Settings(STORAGE_DIR=tmp_path / "storage")
    storage = LocalStorage(settings.STORAGE_DIR)
    transcript = _sample_transcript()
    storage.save_transcript(transcript.video_id, transcript)

    brief_json = json.dumps(
        BriefParameters(jumlah_klip=2, durasi_min=20, durasi_max=40).model_dump()
    )
    select_json = json.dumps(
        {
            "segments": [
                {
                    "start": 10.0,
                    "end": 35.0,
                    "skor": 91,
                    "judul": "Fokus Penuh",
                    "hook": "Matikan notifikasi",
                    "alasan": "Aplikatif",
                }
            ]
        }
    )
    provider = FakeProvider(
        [
            LLMChatResult(content=brief_json, raw_text=brief_json),
            LLMChatResult(content=brief_json, raw_text=brief_json),
            LLMChatResult(content=select_json, raw_text=select_json),
        ]
    )
    ai_client = AIClient(settings=settings, provider=provider)
    app = create_app(settings=settings, storage=storage, ai_client=ai_client)
    client = TestClient(app)

    # 1. POST /brief/parse
    brief_resp = client.post("/brief/parse", json={"brief": "Ambil 2 klip 20-40 detik"})
    assert brief_resp.status_code == 200
    assert brief_resp.json()["jumlah_klip"] == 2
    assert brief_resp.json()["logo"]["position"] == "top-left"

    # 2. POST /videos/{video_id}/select-segments
    sel_resp = client.post(
        f"/videos/{transcript.video_id}/select-segments",
        json={"brief": "Ambil 2 klip 20-40 detik"},
    )
    assert sel_resp.status_code == 200
    body = sel_resp.json()
    assert len(body["segments"]) == 1
    assert body["segments"][0]["start"] == 10.0
    assert body["segments"][0]["end"] == 35.0

    # 3. GET /videos/{video_id}/analysis
    get_resp = client.get(f"/videos/{transcript.video_id}/analysis")
    assert get_resp.status_code == 200
    assert get_resp.json() == body

    # 4. 404 jika transkrip tidak ada
    missing_resp = client.post(
        "/videos/00000000000000000000000000000000/select-segments",
        json={"brief": "test"},
    )
    assert missing_resp.status_code == 404

    # 5. 503 jika Ollama mati
    down_provider = FakeProvider([AIConnectionError("Ollama mati")])
    down_app = create_app(
        settings=settings,
        storage=storage,
        ai_client=AIClient(settings=settings, provider=down_provider),
    )
    down_resp = TestClient(down_app).post("/brief/parse", json={"brief": "test"})
    assert down_resp.status_code == 503


@pytest.mark.integration
def test_ollama_integration_real_transcript() -> None:
    """Tes integrasi opsional terhadap Ollama sungguhan memakai transkrip nyata Modul 1."""
    if os.getenv("RUN_OLLAMA_INTEGRATION") != "1":
        pytest.skip("Set RUN_OLLAMA_INTEGRATION=1 untuk menjalankan tes integrasi Ollama.")

    settings = get_settings()
    override_path = os.getenv("INTEGRATION_TRANSCRIPT_PATH")
    if override_path:
        transcript_path = Path(override_path)
    else:
        transcripts_dir = Path(settings.STORAGE_DIR) / "transcripts"
        candidates = sorted(
            transcripts_dir.glob("*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            pytest.fail(
                f"Tidak ada file transkrip nyata di '{transcripts_dir}'. "
                "Jalankan upload + transcribe di Modul 1 terlebih dahulu atau set "
                "INTEGRATION_TRANSCRIPT_PATH."
            )
        transcript_path = candidates[0]

    transcript = TranscriptResponse.model_validate_json(
        transcript_path.read_text(encoding="utf-8")
    )
    ai_client = AIClient(settings=settings)
    brief = (
        "Pilih 3 klip terbaik berdurasi 15 sampai 60 detik dengan gaya informatif "
        "dan hook kuat di awal."
    )

    params = ai_client.parse_brief(brief)
    result = ai_client.select_segments(transcript=transcript, params=params)

    print("\n=== TRANSKRIP NYATA ===", transcript_path)
    print("=== PARAMETER BRIEF ===", params.model_dump_json(indent=2))
    print("=== JSON MENTAH OLLAMA ===")
    for i, raw in enumerate(result.raw_responses, start=1):
        print(f"--- Chunk {i} ---\n{raw}")
    print("=== SEGMEN AKHIR ===")
    print(json.dumps([s.model_dump() for s in result.segments], indent=2, ensure_ascii=False))
    print("=== WARNINGS ===", result.warnings)
    print("=== DISCARDED ===", result.discarded_count)

    assert len(result.raw_responses) >= 1
    for seg in result.segments:
        assert seg.end > seg.start
        assert params.durasi_min <= (seg.end - seg.start) <= params.durasi_max
