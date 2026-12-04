# ChessMate AI — Asisten Catur Pemula Berbasis TF-IDF & Cosine Similarity

Proyek Ujian Akhir Semester (UAS) — Mata Kuliah **Kecerdasan Buatan**  
Kategori D: **Chatbot / Virtual Assistant**  
Universitas Pamulang • Fakultas Ilmu Komputer • Teknik Informatika

| Atribut | Keterangan |
|---|---|
| Nama | Ihsan Ramdani |
| NIM | 241011401091 |
| Kelas | 05TPLP028 |
| Dosen Pengampu | HARDIANSYAH, S.Kom., M.M., M.Kom. |
| Repository | `UAS_AI_241011401091_Ihsan-Ramdani` |

---

## Ringkasan Proyek

**ChessMate AI** adalah aplikasi chatbot edukasi berbahasa Indonesia yang membantu pemula mempelajari aturan, gerakan bidak, pembukaan, taktik dasar, notasi, hingga teknik *endgame* catur.

Sesuai ketentuan proyek, aplikasi ini **tidak menggunakan API LLM atau layanan AI eksternal**. Seluruh proses pemahaman bahasa alami (*Natural Language Processing*) berjalan secara lokal dan transparan melalui praproses teks bahasa Indonesia, pembobotan **TF-IDF** (*unigram + bigram*), serta perhitungan **Cosine Similarity** terhadap basis pengetahuan terstruktur di `data/knowledge_base.json` (**22 intent** dan **243 pola kalimat**).

---

## Fitur Utama

1. **Antarmuka Web Interaktif (Gradio)**
   - Panel panduan, daftar topik catur yang dikuasai, dan rincian parameter model di *sidebar*.
   - **6 kartu contoh pertanyaan** interaktif di atas kolom input untuk pengujian cepat.
   - Tombol **Hapus Percakapan** untuk memulai ulang sesi pengujian secara mandiri.
2. **Validasi Input Ketat**
   - Pesan kosong ditolak dengan **peringatan (toast)**; pesan yang hanya berisi simbol/tanda baca serta masukan melebihi batas **200 karakter** ditolak dengan pesan kesalahan di dalam chat.
3. **Pipeline NLP Transparan & Panel "Lihat Proses AI"**
   - Di bawah setiap balasan chatbot tersedia panel *collapsible* **Lihat proses AI** yang menampilkan:
     - Status keputusan (`Dijawab`, `Perlu Klarifikasi`, `Fallback`, atau `Input Tidak Valid`)
     - Hasil tokenisasi dan stemming (*praproses*)
     - Daftar koreksi salah ketik (*typo*) yang terdeteksi
     - Persentase cakupan kosakata (*vocabulary coverage*)
     - Tabel **3 intent teratas** beserta skor kemiripannya
     - Alasan keputusan dan nilai parameter ambang
4. **Penanganan Bahasa Sehari-hari, Typo, Ambigu, dan Luar Domain**
   - **Normalisasi sinonim & bahasa gaul:** misalnya *ratu* -> *menteri*, *gmn* -> *bagaimana*, *castling* -> *rokade*.
   - **Koreksi typo otomatis:** berbasis kemiripan string (`difflib`) dengan ambang `0.88` (misalnya *en pasant* -> *en passant*).
   - **Mekanisme Klarifikasi:** menahan jawaban dan menanyakan balik kepada pengguna apabila selisih skor dua intent teratas lebih kecil dari margin ambiguitas (`0.08`).
   - **Mekanisme Fallback:** menolak pertanyaan di luar topik catur apabila skor kemiripan di bawah ambang (`0.22`) atau cakupan kosakata kurang dari `50%`, atau bila ada kata tak dikenal tetapi kata dikenali kurang dari `2` (bukti terlalu lemah).

---

## Pemilihan Metode AI

| Komponen | Pendekatan Terpilih | Alasan Pemilihan |
|---|---|---|
| Representasi Teks | **TF-IDF (Unigram + Bigram)** | Efektif pada korpus terstruktur berukuran menengah, ringan, deterministik, dan bobot tiap kata dapat ditelusuri. |
| Pengukuran Kemiripan | **Cosine Similarity** | Mengukur kesamaan arah vektor tanpa bias panjang kalimat; menghasilkan skor terukur pada rentang `0.00` hingga `1.00`. |
| Pemetaan Intent | **Max-Score per Intent** | Skor intent diambil dari kemiripan tertinggi terhadap pola kalimatnya sehingga variasi kalimat tetap terakomodasi. |
| Stemming Bahasa Indonesia | **Sastrawi (dengan proteksi istilah)** | Mengembalikan kata berimbuhan ke bentuk dasar, sambil melindungi istilah domain catur (seperti *rokade*, *skakmat*, *passant*) agar tidak terpotong keliru. |
| Penanganan Ketidakpastian | **Threshold (tau), Coverage, & Margin (delta)** | Memisahkan pertanyaan di luar domain (*fallback*) dan pertanyaan bermakna ganda (*klarifikasi*) secara terukur. |

---

## Arsitektur dan Alur Proses AI

```mermaid
flowchart TD
    A[Pengguna Mengirim Pesan] --> B{Validasi Input}
    B -- Kosong / Simbol / > 200 Karakter --> B1[Status: Input Tidak Valid]
    B -- Valid --> C[Praproses: Lowercase, Tokenisasi, Sinonim, Stopword, Stemming Sastrawi]
    C --> D[Koreksi Typo via difflib >= 0.88]
    D --> E[Hitung Cakupan Kosakata & Transformasi TF-IDF]
    E --> F[Hitung Cosine Similarity ke 243 Pola]
    F --> G[Agregasi Skor Tertinggi per Intent]
    G --> H{Skor < 0.22, Coverage < 50%, atau 1 kata dikenal + kata asing?}
    H -- Ya --> I[Status: Fallback - Di Luar Topik]
    H -- Tidak --> J{Selisih Skor 1 vs 2 < 0.08?}
    J -- Ya --> K[Status: Perlu Klarifikasi]
    J -- Tidak --> L[Status: Dijawab - Ambil Respons Intent]
    B1 --> M[Tampilkan Output + Panel Lihat Proses AI]
    I --> M
    K --> M
    L --> M
```

### Konfigurasi Parameter Terkalibrasi (`src/nlp_engine.py`)

| Parameter | Simbol | Nilai | Fungsi |
|---|---|---|---|
| `MAX_LEN` | - | `200` | Batas panjang karakter input pengguna |
| `CONFIDENCE_THRESHOLD` | `tau` | `0.22` | Skor kemiripan minimum agar pertanyaan tidak masuk *fallback* |
| `AMBIGUITY_MARGIN` | `delta` | `0.08` | Selisih minimum skor kandidat ke-1 dan ke-2 agar tidak dianggap ambigu |
| `MIN_COVERAGE` | - | `0.50` | Porsi minimum kata yang dikenali dalam kosakata basis pengetahuan |
| `MIN_KNOWN_WITH_UNKNOWN` | - | `2` | Bila ada kata tak dikenal, minimal segini kata harus dikenali; di bawahnya -> *fallback* |
| `TYPO_CUTOFF` | - | `0.88` | Batas kemiripan string minimum untuk koreksi typo otomatis |

---

## Struktur Proyek

```text
UAS_AI_241011401091_Ihsan-Ramdani/
├── assets/                        # Aset ikon dan logo antarmuka Gradio (lihat bagian Sumber)
├── data/
│   └── knowledge_base.json        # Basis pengetahuan: 22 intent, 243 pola, jawaban, fallback
├── src/
│   └── nlp_engine.py              # Mesin NLP (validasi, praproses, typo, TF-IDF, keputusan)
├── tests/
│   ├── data/
│   │   ├── dev.json               # Set data untuk tuning parameter
│   │   ├── uji_baru.json          # Set data uji independen (64 skenario)
│   │   └── benchmark_lama.json    # Benchmark awal sebelum perbaikan
│   ├── evaluate.py                # Skrip evaluasi otomatis dan generator tabel Markdown
│   └── hasil_uji_baru.md          # Hasil lengkap 64 skenario pengujian (untuk Bab IV)
├── .gitignore                     # Pengecualian cache Python, venv, dan cache Gradio
├── app.py                         # Antarmuka web Gradio
├── rancangan_minggu1.md           # Dokumen perancangan sistem (bahan Bab I-III laporan)
├── requirements.txt               # Daftar dependensi Python
└── README.md                      # Dokumentasi proyek
```

---

## Instalasi dan Menjalankan Aplikasi

1. **Clone repository**
   ```bash
   git clone https://github.com/Ashnokianvirtamen/UAS_AI_241011401091_Ihsan-Ramdani.git
   cd UAS_AI_241011401091_Ihsan-Ramdani
   ```

2. **Buat dan aktifkan virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux / macOS:
   source venv/bin/activate
   ```

3. **Instal dependensi** (membutuhkan Python 3.10 atau lebih baru; antarmuka memakai Gradio 6)
   ```bash
   pip install -r requirements.txt
   ```

4. **Jalankan aplikasi Gradio**
   ```bash
   python app.py
   ```
   Setelah dijalankan, buka URL lokal yang tampil di terminal (umumnya `http://127.0.0.1:7860`) pada browser.

---

## Pengujian dan Evaluasi

Untuk menjalankan seluruh skenario pengujian secara otomatis dan menghasilkan tabel Markdown hasil uji:

```bash
python -m tests.evaluate tests/data/uji_baru.json --detail --md
```

### Rekapitulasi Metrik Evaluasi

| Set Data | Dalam Domain (Intent Tepat) | Luar Domain (Fallback Tepat) | Ambigu (Klarifikasi/Aman) |
|---|---|---|---|
| Dev (`tests/data/dev.json`, 69 kasus) | 39 / 44 | 19 / 20 | 3 / 5 |
| **Uji Baru (`tests/data/uji_baru.json`)** | **43 / 46** | **10 / 10** | **5 / 8** |
| Benchmark Lama (`tests/data/benchmark_lama.json`) | 30 / 33 | 8 / 8 | 3 / 5 |
| Uji OOD (`tests/data/uji_ood.json`, dibekukan sebelum aturan dibuat) | 11 / 14 | 17 / 24 | - |

*Catatan: aturan bukti minimum (`MIN_KNOWN_WITH_UNKNOWN`) menaikkan fallback luar domain (Uji OOD 14/24 -> 17/24; Uji Baru 7/10 -> 10/10) dengan harga 2 kasus dalam domain yang kini ditolak pada Benchmark Lama (*pion boleh mundur nggak*, *knight move gmn*) dan 1 kasus pada Dev. Sisa kebocoran terjadi pada pertanyaan yang memuat >= 2 kata umum yang ada di kosakata catur (*main*, *menang*, *latih*).*

*Catatan: Sampel uji disusun oleh pengembang dalam skala terbatas sehingga hasil di atas bersifat indikatif terhadap performa pada skenario yang diuji.*

### Cuplikan Skenario Pengujian Representatif (Dari 64 Skenario di `tests/hasil_uji_baru.md`)

| No | Input Uji | Hasil Diharapkan | Hasil Aktual | Skor | Kesesuaian | Analisis |
|---|---|---|---|---|---|---|
| 1 | `gerakan queen gmn` | `gerakan_menteri` | `gerakan_menteri` | `1.00` | Sesuai | Normalisasi *queen* -> *menteri* dan *gmn* -> *bagaimana* berhasil mencocokkan intent dengan tepat. |
| 2 | `aturan en pasant gmn` | `aturan_en_passant` | `aturan_en_passant` | `1.00` | Sesuai | Koreksi typo *pasant* -> *passant* berhasil dilakukan sebelum perhitungan TF-IDF. |
| 3 | `halo, kuda jalannya gimana?` | `gerakan_kuda` | `gerakan_kuda` | `1.00` | Sesuai | Kata sapaan dibuang ketika terdapat pertanyaan inti sehingga tidak mengalahkan intent utama. |
| 4 | `bagaimana cara belajar bahasa inggris` | `fallback` | `fallback` | `0.67` | Sesuai | Cakupan kosakata hanya `33%` (di bawah batas minimum `50%`) sehingga ditolak sebagai luar domain. |
| 5 | `bagaimana langkahnya` | `klarifikasi` | `klarifikasi` | `0.42` | Sesuai | Selisih skor kandidat ke-1 (`0.42`) dan ke-2 (`0.39`) kurang dari margin `0.08`, memicu pertanyaan klarifikasi. |
| 6 | `kuda lumping itu apa` | `fallback` | `fallback` | `0.58` | Sesuai | Ada kata tak dikenal (*lumping*) dan hanya 1 kata dikenal (minimum 2), sehingga bukti dianggap terlalu lemah dan ditolak sebagai luar domain. |

Hasil pengujian lengkap untuk seluruh 64 skenario dapat dilihat pada [tests/hasil_uji_baru.md](tests/hasil_uji_baru.md).

---

## Keterbatasan Sistem

1. **Pertanyaan Luar Domain yang Memuat Kata Umum:** Pertanyaan seperti *"gimana cara menang main free fire"* atau *"latihan lari pagi tiap hari"* masih dijawab intent catur (Uji OOD: 7 dari 24 lolos) karena kata umum (*main*, *menang*, *latih*) ada di kosakata catur dan memenuhi syarat bukti minimum. Sebaliknya, pertanyaan catur yang memuat kata tak dikenal (mis. *knight move gmn*) kadang ditolak.
2. **Pertanyaan Sangat Pendek atau Umum:** Pertanyaan singkat seperti *"cara menang gimana"* memiliki cakupan `1.00` namun selisih skor kandidat teratasnya tipis di atas margin `0.08`, sehingga langsung dijawab satu intent (`teknik_endgame`).
3. **Tabrakan Pola Sapaan:** Masukan *"bot ini bisa apa aja"* terklasifikasi sebagai `salam_sapa` (skor `1.00`) karena pola sapaan memuat kata *"bot"*.
4. **Topik Ganda & Basis Pengetahuan Statis:** Pertanyaan yang menggabungkan dua topik sekaligus hanya dijawab dengan satu intent teratas, dan sistem hanya mendukung bahasa Indonesia untuk topik catur pemula sesuai isi `data/knowledge_base.json`.

---

## Sumber dan Referensi

1. **Pustaka Python:**
   - `gradio` — Pembangunan antarmuka web interaktif.
   - `scikit-learn` — Implementasi `TfidfVectorizer` dan `cosine_similarity`.
   - `Sastrawi` — Implementasi algoritma *stemming* bahasa Indonesia (Nazief-Adriani).
   - `numpy` — Komputasi numerik pendukung.
2. **Aset Antarmuka (`assets/`):** [Isi sumber dan lisensi tiap file sebelum mengumpulkan]

   | File | Sumber / Pembuat | Lisensi |
   |---|---|---|
   | `chesslogo.svg` | [isi] | [isi] |
   | `guidebook.png` | [isi] | [isi] |
   | `knight.png` | [isi] | [isi] |
   | `enpassant.webp` | [isi] | [isi] |
   | `castle.webp` | [isi] | [isi] |
   | `checkmate.jpg` | [isi] | [isi] |
   | `chessboard.png` | [isi] | [isi] |
   | `rook.png` | [isi] | [isi] |

3. **Referensi Metode:**
   - Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval* (TF-IDF & Vector Space Model / Cosine Similarity).
   - Dokumentasi resmi aturan dasar dan notasi catur FIDE untuk penyusunan materi pada `data/knowledge_base.json`.

---

## Pernyataan Penggunaan AI Generatif
Penulis menyusun antarmuka Gradio dan menggabungkan, menjalankan, serta memeriksa seluruh kode. Penulis bertanggung jawab atas seluruh isi proyek dan dapat menjelaskan alur praproses, TF-IDF, cosine similarity, parameter τ/δ/cakupan/typo, serta hasil pengujian.
