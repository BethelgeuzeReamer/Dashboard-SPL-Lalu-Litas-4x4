import streamlit as st
import numpy as np
import sympy as sp
import scipy.linalg as la
import pandas as pd

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Dashboard SPL Lalu Lintas 4x4",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DATA DEFAULT SESUAI STUDI KASUS KELOMPOK
# ==========================================
DEFAULT_A = np.array([
    [ 0,  1, -1,  0],
    [ 0,  0,  1, -1],
    [ 1, -1,  0,  0],
    [-1,  0,  0,  1]
], dtype=float)

DEFAULT_B = np.array([100, -500, 300, 100], dtype=float)

# Inisialisasi Session State agar data bisa diedit & di-reset
if "mat_A" not in st.session_state:
    st.session_state.mat_A = DEFAULT_A.copy()
if "vec_b" not in st.session_state:
    st.session_state.vec_b = DEFAULT_B.copy()

# ==========================================
# SIDEBAR IDENTITAS & KONTROL RESET
# ==========================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/traffic-light.png", width=64)
    st.title("Portofolio Aljabar Matriks")
    st.caption("Prodi S1 Kecerdasan Artifisial | Kelas 2026B | Gasal 2026/2027")
    st.divider()
    
    st.subheader("👥 Anggota Kelompok")
    st.markdown("""
    1. **Aldyan Putra Pratama** (`26032014015`)  
       *Programmer & Dashboard Streamlit*
    2. **Hayfa Nashwa Khirani** (`26032014007`)  
       *Analisis Tugas 1–3 & Laporan*
    3. **Vina Deby Oktavia** (`26032014005`)  
       *Analisis Tugas 4–7 & Laporan*
    """)
    st.divider()
    if st.button("🔄 Reset ke Data Studi Kasus Awal", use_container_width=True):
        st.session_state.mat_A = DEFAULT_A.copy()
        st.session_state.vec_b = DEFAULT_B.copy()
        st.rerun()
    st.info(
        "**Topik 1:** Pemodelan Keseimbangan Volume Kendaraan pada Empat Persimpangan Satu Arah (Matriks 4×4)."
    )

# ==========================================
# HEADER UTAMA
# ==========================================
st.title("🚦 Dashboard Solusi SPL & Analisis Matriks Arus Lalu Lintas")
st.markdown(
    "Aplikasi interaktif untuk menyelesaikan Sistem Persamaan Linear ($Ax = b$) menggunakan metode "
    "**Eliminasi Gauss-Jordan (OBE)** serta memverifikasi 7 konsep analisis matriks lanjutan secara *real-time*."
)

# ==========================================
# TAB NAVIGASI UTAMA
# ==========================================
tab0, tab1, tab2 = st.tabs([
    "📖 Panduan Penggunaan",
    "📊 1. Simulasi Solusi SPL (Gauss-Jordan)",
    "🧮 2. Validasi Analisis Matriks (Tugas 1 – 7)"
])

# ==========================================
# TAB 1: SIMULASI SOLUSI SPL & GAUSS-JORDAN
# ==========================================
with tab1:
    st.subheader("A. Konstruksi Matriks ($Ax = b$) & OBE Gauss-Jordan")
    st.caption("💡 Klik sel pada tabel Matriks A atau Vektor b di bawah jika ingin mengubah angka dan melihat perubahan otomatis pada seluruh hasil analisis (Tugas 1–7).")
    
    col_m1, col_m2, col_m3 = st.columns([2, 1, 2])
    
    with col_m1:
        st.markdown("**Matriks Koefisien $A$ (4×4 - Dapat Diedit):**")
        df_A_init = pd.DataFrame(
            st.session_state.mat_A,
            columns=["x₁ (B→D)", "x₂ (D→C)", "x₃ (C→A)", "x₄ (A→B)"],
            index=["Simpang C", "Simpang A", "Simpang D", "Simpang B"]
        )
        edited_df_A = st.data_editor(df_A_init, key="editor_A", width="stretch")
        A = edited_df_A.to_numpy(dtype=float)
        
    with col_m2:
        st.markdown("**Vektor Konstanta $b$ (Dapat Diedit):**")
        df_b_init = pd.DataFrame(
            st.session_state.vec_b,
            columns=["Arus Netto"],
            index=["Simpang C", "Simpang A", "Simpang D", "Simpang B"]
        )
        edited_df_b = st.data_editor(df_b_init, key="editor_b", width="stretch")
        b = edited_df_b["Arus Netto"].to_numpy(dtype=float)

    # Hitung Rank dan RREF secara dinamis dari A & b yang aktif
    rank_A = int(np.linalg.matrix_rank(A))
    aug_mat = np.column_stack((A, b))
    rank_aug = int(np.linalg.matrix_rank(aug_mat))

    with col_m3:
        st.markdown("**Hasil OBE Gauss-Jordan (RREF $[A|b]$):**")
        aug_sym = sp.Matrix(aug_mat).applyfunc(lambda x: sp.nsimplify(x, rational=True))
        rref_mat, pivots = aug_sym.rref()
        df_rref = pd.DataFrame(
            np.array(rref_mat).astype(float),
            columns=["x₁", "x₂", "x₃", "x₄", "b_rref"],
            index=["Baris 1", "Baris 2", "Baris 3", "Baris 4"]
        )
        st.dataframe(df_rref.round(2), width="stretch")
        st.caption(f"Kolom Pivot: {pivots} → Rank(A) = {rank_A}, Rank([A|b]) = {rank_aug}")

    st.divider()
    st.subheader("B. Simulasi Interaktif Arus Kendaraan (Parameter Bebas $t$)")
    
    # Hitung solusi norma minimum & vektor basis null space secara dinamis
    x_min, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    A_sym = sp.Matrix(A).applyfunc(lambda x: sp.nsimplify(x, rational=True))
    null_vecs = A_sym.nullspace()

    if rank_A != rank_aug:
        st.error(
            f"❌ **Sistem Tidak Konsisten!** $\\text{{rank}}(A) = {rank_A} \\neq \\text{{rank}}([A|b]) = {rank_aug}$. "
            "Tidak ada solusi eksak yang memenuhi seluruh simpang. Lihat pendekatan kuadrat terkecil (*Least Squares*) pada Tab 2 (Tugas 4)."
        )
    elif len(null_vecs) == 0:
        st.success(f"✅ **Sistem Memiliki Solusi Tunggal:** $x = {np.round(x_min, 2).tolist()}$")
    else:
        v_null = np.array(null_vecs[0]).astype(float).flatten()
        col_sim_ctrl, col_sim_chart = st.columns([1.2, 1])

        with col_sim_ctrl:
            st.markdown(
                f"Karena $\\text{{rank}}(A) = {rank_A} < 4$, terdapat **{len(null_vecs)} variabel bebas ($t$)**. "
                "Solusi umum ($x = x_{min} + t\\mathbf{v}$):"
            )
            t_val = st.slider(
                "Geser nilai parameter bebas (t) untuk mensimulasikan laju arus (kendaraan/jam):",
                min_value=-300, max_value=1000, value=250, step=10
            )

            x_sim = x_min + t_val * v_null
            x1, x2, x3, x4 = np.round(x_sim, 2)

            c1, c2 = st.columns(2)
            c1.metric("Ruas x₁ (B → D)", f"{x1} kend/jam")
            c2.metric("Ruas x₂ (D → C)", f"{x2} kend/jam")
            c3, c4 = st.columns(2)
            c3.metric("Ruas x₃ (C → A)", f"{x3} kend/jam")
            c4.metric("Ruas x₄ (A → B)", f"{x4} kend/jam")

        with col_sim_chart:
            st.markdown("**Visualisasi Distribusi Arus Tiap Ruas (kendaraan/jam):**")
            chart_data = pd.DataFrame({
                "Ruas Jalan": ["x₁ (B→D)", "x₂ (D→C)", "x₃ (C→A)", "x₄ (A→B)"],
                "Volume Kendaraan": [x1, x2, x3, x4]
            }).set_index("Ruas Jalan")
            st.bar_chart(chart_data, color="#2E86C1")

        if min(x_sim) < -1e-6:
            st.error(
                f"⚠️ **Tidak Valid Secara Fisik!** Terdapat ruas jalan bernilai negatif (minimum = {min(x_sim):.2f} kend/jam). "
                "Pada jalan satu arah, arus kendaraan tidak boleh negatif."
            )
        else:
            st.success(
                f"✅ **Valid Secara Fisik!** Seluruh ruas jalan bernilai non-negatif untuk parameter $t = {t_val}$."
            )

# ==========================================
# TAB 0: PANDUAN PENGGUNAAN DASHBOARD
# ==========================================
with tab0:
    st.subheader("🧭 Panduan Penggunaan Dashboard & Verifikasi Portofolio")
    st.markdown(
        "Dashboard ini dirancang untuk dua tujuan utama: **mensimulasikan solusi arus lalu lintas** "
        "secara interaktif dan **memvalidasi hasil perhitungan manual** pada laporan portofolio."
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.info("### Langkah 1: Simulasi SPL & Edit Matriks (Tab 1)")
        st.markdown("""
        1. Buka tab **📊 1. Simulasi Solusi SPL (Gauss-Jordan)**.
        2. Tabel **Matriks $A$** dan **Vektor $b$** bersifat interaktif—kamu dapat mengklik sel untuk menguji perubahan data (seluruh analisis di Tab 2 akan otomatis menyesuaikan).
        3. Gunakan tombol **🔄 Reset ke Data Studi Kasus Awal** di sidebar untuk kembali ke data asli kelompok.
        4. Geser **Slider Parameter Bebas ($t$)** untuk melihat perubahan laju arus tiap ruas jalan beserta grafik batangnya.
        """)

    with col_g2:
        st.success("### Langkah 2: Verifikasi Perhitungan Manual (Tab 2)")
        st.markdown("""
        1. Buka tab **🧮 2. Validasi Analisis Matriks (Tugas 1 – 7)**.
        2. Setiap bagian memuat perhitungan otomatis menggunakan `NumPy`, `SciPy`, dan `SymPy` sesuai **Tabel 1 Panduan Portofolio**.
        3. Cocokkan angka keluaran dashboard dengan perhitungan manual pada laporan:
           - **Tugas 1–3:** Rank, Basis Ruang Kolom, Basis Ruang Null, & Solusi Norma Minimum.
           - **Tugas 4:** Uji ketidakkonsistenan ($b_4 = 110$), Solusi *Least Squares*, & Residual.
           - **Tugas 5–7:** Nilai Eigen Kompleks, Teorema Rank-Nullity, Dekomposisi $PA=LU$, SVD, Pseudoinvers, & Sparsitas.
        """)

# ==========================================
# TAB 2: VALIDASI 7 TUGAS PORTOFOLIO
# ==========================================
with tab2:
    st.subheader("Verifikasi Komputasi Tugas 1 sampai Tugas 7")
    st.caption("Hasil di bawah ini otomatis mengikuti Matriks A dan Vektor b yang aktif pada Tab 1.")

    # --- TUGAS 1 ---
    with st.expander("1️⃣ Tugas 1: Dependensi Linier, Rank, Basis Ruang Kolom & Dimensi", expanded=True):
        col_basis = A_sym.columnspace()
        status_dep = "Bergantung Linier" if rank_A < A.shape[1] else "Bebas Linier"
        st.write(f"- **Rank(A):** `{rank_A}` (Dari 4 kolom, status kolom $A$: **{status_dep}**)")
        st.write(f"- **Dimensi Ruang Kolom:** `{len(col_basis)}`")
        st.write("- **Basis Ruang Kolom (Kolom Pivot):**")
        cols_t1 = st.columns(max(1, len(col_basis)))
        for idx, vec in enumerate(col_basis):
            cols_t1[idx].code(f"c_{idx+1} = {[float(v) for v in vec]}")

    # --- TUGAS 2 ---
    with st.expander("2️⃣ Tugas 2: Konsistensi Sistem, Basis Ruang Null & Solusi Umum", expanded=True):
        null_basis = A_sym.nullspace()
        status_kons = "Konsisten" if rank_A == rank_aug else "Tidak Konsisten"
        st.write(f"- **Syarat Konsistensi Rouché–Capelli:** $\\text{{rank}}(A) = {rank_A}$ dan $\\text{{rank}}([A|b]) = {rank_aug}$ → **{status_kons}**")
        st.write(f"- **Nullity(A) / Dimensi Ruang Null:** `{len(null_basis)}`")
        st.write(f"- **Basis Ruang Null:** `{[[float(val) for val in v] for v in null_basis]}`")
        st.write("- **Tafsir Fisik:** Penambahan arus sirkulasi yang sama sebesar $t$ pada keempat ruas tidak mengubah keseimbangan di tiap simpang.")

    # --- TUGAS 3 ---
    with st.expander("3️⃣ Tugas 3: Ortogonalitas & Solusi Norma Terkecil", expanded=True):
        norm_xmin = np.linalg.norm(x_min)
        st.write("- **Vektor yang ortogonal terhadap setiap baris $A$:** Berada pada ruang null $A$ ($A\\mathbf{v} = \\mathbf{0}$).")
        st.write(f"- **Solusi Norma Minimum ($x_{{min}}$):** `{np.round(x_min, 4).tolist()}`")
        st.write(f"- **Nilai Norma Euclidean ($\\|x_{{min}}\\|_2$):** `{norm_xmin:.4f}` (Untuk data awal: $100\\sqrt{{17}} \\approx {100*np.sqrt(17):.4f}$)")

    # --- TUGAS 4 ---
    with st.expander("4️⃣ Tugas 4: Uji Ketidakkonsistenan, Least Squares & Residual", expanded=True):
        b_inconsistent = b.copy()
        b_inconsistent[-1] = b_inconsistent[-1] + 10
        rank_aug_inc = int(np.linalg.matrix_rank(np.column_stack((A, b_inconsistent))))
        x_ls, _, _, _ = np.linalg.lstsq(A, b_inconsistent, rcond=None)
        residual = b_inconsistent - A @ x_ls
        norm_res = np.linalg.norm(residual)
        st.write(f"- **Data Diubah (+10 pada baris ke-4):** $b' = {b_inconsistent.tolist()}$")
        st.write(f"- **Cek Konsistensi:** $\\text{{rank}}(A) = {rank_A}$, $\\text{{rank}}([A|b']) = {rank_aug_inc}$")
        st.write(f"- **Solusi Kuadrat Terkecil ($x_{{LS}}$):** `{np.round(x_ls, 4).tolist()}`")
        st.write(f"- **Vektor Residual ($r = b' - Ax_{{LS}}$):** `{np.round(residual, 4).tolist()}`")
        st.write(f"- **Norma Residual ($\\|r\\|_2$):** `{norm_res:.4f}`")

    # --- TUGAS 5 ---
    with st.expander("5️⃣ Tugas 5: Nilai Eigen, Vektor Eigen & Diagonalisasi", expanded=True):
        eigvals, eigvecs = np.linalg.eig(A)
        st.write("**Nilai Eigen ($\\lambda$):**")
        has_complex = False
        for i, val in enumerate(eigvals):
            if np.isclose(val.imag, 0):
                st.write(f"- $\\lambda_{i+1} = {val.real:.4f}$ (Bilangan Riil)")
            else:
                has_complex = True
                st.write(f"- $\\lambda_{i+1} = {val.real:.4f} {val.imag:+.4f}i$ (Bilangan Kompleks)")
        
        st.write("**Matriks Vektor Eigen ($P$):**")
        eigvecs_str = np.vectorize(
            lambda z: f"{z.real:.2f}" if np.isclose(z.imag, 0) else f"{z.real:.2f}{z.imag:+.2f}i"
        )(eigvecs)
        st.dataframe(
            pd.DataFrame(eigvecs_str, columns=[f"v{i+1}" for i in range(4)], index=[f"Baris {i+1}" for i in range(4)]),
            width="stretch"
        )
        if has_complex:
            st.warning(
                "**Kesimpulan Diagonalisasi:** Karena terdapat nilai eigen kompleks, matriks $A$ **TIDAK dapat didiagonalisasi atas bilangan riil ($\\mathbb{R}$)**, tetapi **DAPAT didiagonalisasi atas bilangan kompleks ($\\mathbb{C}$)**."
            )

    # --- TUGAS 6 ---
    with st.expander("6️⃣ Tugas 6: Transformasi Linier, Kernel, Range & Teorema Rank-Nullity", expanded=True):
        nullity_A = 4 - rank_A
        st.write("- **Transformasi:** $T: \\mathbb{R}^4 \\to \\mathbb{R}^4$ dengan $T(x) = Ax$")
        st.write(f"- **Nullity ($\\dim(\\text{{Ker}}(T))$):** `{nullity_A}`")
        st.write(f"- **Rank ($\\dim(\\text{{Range}}(T))$):** `{rank_A}`")
        st.write(f"- **Pemeriksaan Teorema Rank-Nullity:** $\\text{{rank}}(T) + \\text{{nullity}}(T) = {rank_A} + {nullity_A} = 4 = \\dim(\\mathbb{{R}}^4)$ (**Terbukti**)")

    # --- TUGAS 7 ---
    with st.expander("7️⃣ Tugas 7: Dekomposisi LU, SVD, Pseudoinvers & Sparsitas", expanded=True):
        P, L, U = la.lu(A)
        U_svd, S_svd, Vt_svd = np.linalg.svd(A)
        A_pinv = np.linalg.pinv(A)
        zero_count = int(np.sum(A == 0))
        sparsity = (zero_count / A.size) * 100

        c_lu1, c_lu2, c_lu3 = st.columns(3)
        with c_lu1:
            st.markdown("**Matriks Permutasi $P$:**")
            st.dataframe(pd.DataFrame(P.astype(int)), width="stretch")
        with c_lu2:
            st.markdown("**Matriks Segitiga Bawah $L$:**")
            st.dataframe(pd.DataFrame(np.round(L, 2)), width="stretch")
        with c_lu3:
            st.markdown("**Matriks Segitiga Atas $U$:**")
            st.dataframe(pd.DataFrame(np.round(U, 2)), width="stretch")

        st.write(f"- **Nilai Singular ($\\sigma_1, \\sigma_2, \\sigma_3, \\sigma_4$):** `{np.round(S_svd, 4).tolist()}`")
        st.markdown("**Matriks Pseudoinvers Moore-Penrose ($A^+$):**")
        st.dataframe(pd.DataFrame(np.round(A_pinv, 4)), width="stretch")
        st.write(f"- **Analisis Sparsitas:** Jumlah elemen nol = `{zero_count}` dari `{A.size}` elemen → **Sparsitas = {sparsity:.1f}%**, Density = {100-sparsity:.1f}%")