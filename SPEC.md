# Clipper Platform: MVP Spec

## Tujuan
Platform yang mengubah video panjang menjadi klip pendek vertikal (9:16)
secara otomatis berdasarkan brief dari user, lengkap dengan subtitle dan logo.

## Stack
- Backend: Python + FastAPI (gunakan virtual environment; lihat catatan versi Python)
- Antrean job: Celery + Redis (ditambahkan di modul antrean, bukan di awal)
- Video: FFmpeg (dipanggil lewat subprocess, sudah terinstall di PATH)
- Transkripsi: faster-whisper (lokal), wajib ada timestamp per kata
- LLM: lewat `ai_client.py` (lihat bagian AI Layer)
- Storage: folder lokal dulu, diabstraksikan supaya mudah ganti ke S3/R2
- Konfigurasi dan API key lewat `.env` (jangan hardcode)

## Catatan versi Python
Python di mesin ini sangat baru (3.15). Jika ada library yang tidak kompatibel,
BERI TAHU saya dan sarankan Python 3.12/3.13 dengan virtual environment.
Jangan mengakali diam-diam.

## AI Layer
Semua panggilan AI WAJIB lewat satu modul: `app/ai_client.py`.
Tidak boleh ada kode lain yang memanggil Ollama atau API LLM langsung.

Konfigurasi dari `.env`:
- AI_PROVIDER: `ollama` (default) atau provider cloud lain
- AI_MODEL: nama model (default: model Gemma yang terpasang di Ollama)
- AI_TEMPERATURE: default 0.2
- AI_NUM_CTX: default 4096
- OLLAMA_BASE_URL: default http://localhost:11434

Aturan:
- Output LLM wajib JSON, divalidasi dengan Pydantic
- Jika JSON tidak valid: retry maksimal 2 kali, lalu error yang jelas
- Ada timeout dan penanganan error koneksi (Ollama mati, model belum di-pull)
- Transkrip panjang dipotong per ~10 menit lalu diproses per bagian
- Timestamp dari LLM harus divalidasi: harus ada di transkrip, kalau tidak, buang
- Mengganti provider atau model cukup lewat `.env`, tanpa ubah kode lain

## Alur pipeline
1. Upload video + brief (teks bebas) + logo (opsional)
2. Transkripsi dengan timestamp per kata
3. Brief diubah LLM jadi JSON parameter:
   - jumlah_klip, durasi_min, durasi_max, gaya, bahasa
   - logo: position, size_percent, opacity, margin_percent, show
4. LLM memilih segmen dari transkrip sesuai brief
   (output: start, end, skor, judul, hook, alasan)
5. Potong video dengan FFmpeg, batas di akhir kalimat
6. Ubah ke 9:16 (MVP: center crop, face tracking menyusul)
7. Tambah subtitle dari transkrip
8. Tempel logo dengan FFmpeg overlay SETELAH reframing
9. Simpan hasil, kembalikan lewat API

## Aturan penting
- Logo ditempel setelah reframing 9:16
- Posisi logo default menghindari area bawah dan sisi kanan (safe zone platform)
- Brief ambigu: pakai default aman
- Validasi: ukuran file maksimum, format video, resolusi minimum logo
- Setiap modul punya tes sendiri
- Proses berat berjalan sebagai job, bukan di request HTTP
- User wajib menyatakan punya izin atas video yang diupload

## Cara kerja dengan agen
- Kerjakan SATU modul per tugas
- Buat rencana dulu dan tunggu persetujuan sebelum menulis kode
- Jangan lanjut ke modul berikutnya tanpa persetujuan
- Jangan hardcode API key
- Commit ke Git setelah tiap modul selesai dan berjalan

## Urutan modul
1. Setup proyek, upload video, transkripsi
2. ai_client.py + brief jadi JSON + pemilihan segmen
3. FFmpeg: potong, reframing, subtitle, logo
4. Antrean job (Celery + Redis)
5. Frontend

## Di luar MVP
Face tracking, editor timeline, pembayaran, multi-user, tempel link YouTube
