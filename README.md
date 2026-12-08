# Clipper Platform — Modul 1

Backend FastAPI untuk tahap awal platform AI Auto-Clipping:
- Upload video ke storage lokal (dengan abstraksi `StorageBackend` agar mudah diganti ke S3/R2).
- Validasi izin kepemilikan/upload (`has_permission`), format video, dan batas ukuran file (`MAX_UPLOAD_MB`).
- Transkripsi lokal menggunakan `faster-whisper` dengan **timestamp per kata** (`word_timestamps=True`) dan bahasa default Indonesia (`id`).

## Catatan Versi Python
Mesin dengan **Python 3.15** saat ini tidak kompatibel dengan `faster-whisper` karena dependensi wajibnya (`onnxruntime`) belum menyediakan wheel maupun source distribution untuk Python 3.15 di Windows.  
Gunakan **Python 3.13** (atau 3.12) untuk virtual environment proyek ini.

## Setup Lingkungan (Windows PowerShell)

1. Pastikan `.env` sudah dibuat dari template:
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

## Endpoint Modul 1

- `GET /health` — Cek status aplikasi.
- `POST /videos/upload` — Upload video (`multipart/form-data`):
  - `file`: file video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`)
  - `has_permission`: `true` (wajib)
- `POST /videos/{video_id}/transcribe` — Jalankan transkripsi `faster-whisper` dengan timestamp per kata dan simpan hasilnya ke `storage/transcripts/{video_id}.json`.
- `GET /videos/{video_id}/transcript` — Ambil hasil transkripsi yang sudah tersimpan.

Contoh menggunakan `curl.exe`:

```powershell
# 1. Upload video
curl.exe -X POST "http://127.0.0.1:8000/videos/upload" `
  -F "has_permission=true" `
  -F "file=@path\ke\video.mp4"

# 2. Transkripsi (ganti <video_id> dengan nilai dari response upload)
curl.exe -X POST "http://127.0.0.1:8000/videos/<video_id>/transcribe"
```

> Catatan: Saat pertama kali memanggil endpoint `/transcribe`, `faster-whisper` akan mengunduh model sesuai `WHISPER_MODEL` di `.env` (default `small`).

## Menjalankan Tes

```powershell
pytest -v
```
