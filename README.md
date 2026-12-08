# Clipper Platform — Modul 1 & 2

Backend FastAPI untuk platform AI Auto-Clipping:
- **Modul 1**: Upload video atau unduh via URL (`yt-dlp`) ke storage lokal (abstraksi `StorageBackend`) dan transkripsi lokal `faster-whisper` dengan timestamp per kata (`word_timestamps=True`, bahasa default `id`).
- **Modul 2**: AI Layer terpusat (`app/ai_client.py`) dengan provider Ollama dari `.env`, parsing brief ke JSON parameter, pemotongan transkrip panjang per ~10 menit sesuai `AI_NUM_CTX`, snap timestamp ke batas kalimat, validasi durasi, dan deduplikasi segmen tumpang tindih.

## Catatan Versi Python
Mesin dengan **Python 3.15** saat ini tidak kompatibel dengan `faster-whisper` karena dependensi wajibnya (`onnxruntime`) belum menyediakan wheel maupun source distribution untuk Python 3.15 di Windows.  
Gunakan **Python 3.13** (atau 3.12) untuk virtual environment proyek ini.

## Setup Lingkungan (Windows PowerShell)

1. Salin `.env.example` menjadi `.env` dan sesuaikan nilainya (terutama `AI_MODEL` sesuai output `ollama list`):
   ```powershell
   Copy-Item .env.example .env
   ```

2. Buat virtual environment menggunakan Python 3.13 dan aktifkan:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependensi:
   ```powershell
   pip install -r requirements.txt
   ```

## Menjalankan Server

```powershell
uvicorn app.main:app --reload
```

Server berjalan di `http://127.0.0.1:8000` dan dokumentasi interaktif tersedia di `http://127.0.0.1:8000/docs`.

## Endpoint

### Modul 1 (Upload / URL & Transkripsi)
- `GET /health` — Cek status aplikasi.
- `POST /videos/upload` — Upload video (`multipart/form-data`, `file` + `has_permission=true`).
- `POST /videos/from-url` — Unduh video dari URL (`yt-dlp`) ke storage yang sama dengan upload file (`url` + `has_permission=true`), dibatasi `MAX_UPLOAD_MB`, `MAX_VIDEO_MINUTES`, `YTDLP_TIMEOUT_SECONDS`, dan `ALLOWED_URL_DOMAINS` (default `youtube.com,youtu.be`), serta menolak host yang mengarah ke localhost/IP privat.
- `GET /videos/{video_id}/metadata` — Ambil metadata sumber video (`source_url` & pernyataan izin).
- `POST /videos/{video_id}/transcribe` — Transkripsi `faster-whisper` dengan timestamp per kata dan simpan ke `storage/transcripts/{video_id}.json`.
- `GET /videos/{video_id}/transcript` — Ambil hasil transkripsi tersimpan.

> **Penting (Hak Cipta & Izin):** Fitur `POST /videos/from-url` **hanya boleh digunakan untuk video yang pengguna memiliki hak atau izin resmi untuk mengunduh dan memprosesnya**. Pengembang/operator maupun pengguna wajib mematuhi hukum hak cipta dan ketentuan layanan sumber video.  
> **Catatan Teknis:** Unduhan pada `POST /videos/from-url` saat ini berjalan secara sinkron (sementara) dengan batas timeout total `YTDLP_TIMEOUT_SECONDS`, dan akan dipindahkan ke antrean job (Celery + Redis) pada **Modul 4**.

### Modul 2 (AI Layer)
- `POST /brief/parse` — Ubah brief teks bebas menjadi parameter JSON (`jumlah_klip`, `durasi_min`, `durasi_max`, `gaya`, `bahasa`, `logo`).
- `POST /videos/{video_id}/select-segments` — Pilih segmen terbaik dari transkrip tersimpan sesuai `brief` atau `parameters`, snap ke batas kalimat, validasi durasi, dan buang overlap; simpan ke `storage/analyses/{video_id}.json`.
- `GET /videos/{video_id}/analysis` — Ambil hasil pemilihan segmen tersimpan.

Contoh menggunakan `curl.exe`:

```powershell
# Unduh video dari URL yang diizinkan
curl.exe -X POST "http://127.0.0.1:8000/videos/from-url" `
  -H "Content-Type: application/json" `
  -d "{\"url\": \"https://www.youtube.com/watch?v=VIDEO_ID\", \"has_permission\": true}"

# Parse brief
curl.exe -X POST "http://127.0.0.1:8000/brief/parse" `
  -H "Content-Type: application/json" `
  -d "{\"brief\": \"Ambil 3 klip menarik durasi 20-60 detik\"}"

# Pilih segmen dari transkrip video
curl.exe -X POST "http://127.0.0.1:8000/videos/<video_id>/select-segments" `
  -H "Content-Type: application/json" `
  -d "{\"brief\": \"Ambil 3 klip menarik durasi 20-60 detik\"}"
```

## Menjalankan Tes

Tes unit & endpoint dengan mock (cepat, offline):
```powershell
pytest -v
```

Tes integrasi opsional terhadap Ollama sungguhan menggunakan transkrip nyata di `storage/transcripts/`:
```powershell
$env:RUN_OLLAMA_INTEGRATION="1"
pytest -m integration -s -v
```
*(Opsional: set `$env:INTEGRATION_TRANSCRIPT_PATH="path\ke\transcript.json"` untuk menunjuk file transkrip tertentu).*
