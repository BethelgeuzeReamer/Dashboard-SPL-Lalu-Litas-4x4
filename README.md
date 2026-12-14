# Pemodelan Keseimbangan Arus Lalu Lintas Empat Persimpangan Menggunakan SPL (Matriks 4x4)

Dashboard interaktif berbasis **Python & Streamlit** untuk menyelesaikan Sistem Persamaan Linear (SPL) pada jaringan lalu lintas satu arah menggunakan metode **Eliminasi Gauss-Jordan (RREF)** serta memverifikasi 7 analisis aljabar linear lanjutan.

## Identitas Kelompok (Kelas 2026B - S1 Kecerdasan Artifisial)
* **Aldyan Putra Pratama** (26032014015) — *Programmer & Pengembangan Dashboard Streamlit*
* **Hayfa Nashwa Khirani** (26032014007) — *Analisis Matematis (Tugas 1–3 dan 7) & Penyusunan Laporan*
* **Vina Deby Oktavia** (26032014005) — *Analisis Matematis (Tugas 4–6 dan 7) & Penyusunan Laporan*

## Fitur Utama Dashboard
1. **Simulasi Interaktif Arus Lalu Lintas:** Perhitungan solusi umum SPL ($Ax = b$) menggunakan Gauss-Jordan beserta kontrol *slider* parameter bebas ($t$) untuk menguji batas fisik volume kendaraan ($x_i \ge 0$).
2. **Validasi 7 Analisis Aljabar Linear:**
   - Dependensi Linier, Rank, Basis Ruang Kolom, & Dimensi
   - Syarat Konsistensi Rouché–Capelli, Basis Ruang Null, & Solusi Umum
   - Ortogonalitas Baris & Solusi Norma Minimum
   - *Least Squares* (Kuadrat Terkecil) & Analisis Residual saat data tidak konsisten
   - Nilai Eigen, Vektor Eigen, & Uji Diagonalisasi ($\mathbb{R}$ vs $\mathbb{C}$)
   - Transformasi Linier ($T(x) = Ax$), Kernel, Range, & Teorema Rank-Nullity
   - Dekomposisi $PA = LU$, Singular Value Decomposition (SVD), Pseudoinvers ($A^+$), & Sparsitas

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py