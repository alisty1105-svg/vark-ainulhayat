import io
import re
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

# --- Load banner.png jadi base64 ---
import base64
import base64
banner_path = Path(__file__).parent / "baner3.jpeg"
banner_base64 = ""
if banner_path.exists():
    with open(banner_path, "rb") as f:
        banner_base64 = base64.b64encode(f.read()).decode()

# ============================================================
# SD AINUL HAYAT | DASHBOARD VARK - VERSI DESAIN BARU
# Mirip mockup: Sidebar Hijau + Banner Header + Kartu Hijau
# ============================================================

st.set_page_config(
    page_title="SD Ainul Hayat | Dashboard VARK",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

GREEN = "#176B45"
GREEN_DARK = "#0F3D29"
GREEN_MID = "#2E8B57"
GREEN_LIGHT = "#E8F4EC"
TEXT = "#24352B"
MUTED = "#68776D"
VARK_COLORS = {
    "Visual": "#3B82F6",
    "Aural": "#F59E0B",
    "Read/Write": "#8B5CF6",
    "Kinesthetic": "#10B981",
}
CLUSTER_COLORS = ["#3B82F6", "#F59E0B", "#8B5CF6", "#10B981", "#EF4444", "#14B8A6"]

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Poppins:wght@600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
    .stApp {{ background: #F6F9F6; color: {TEXT}; }}
    
    /* ===== SIDEBAR HIJAU TUA - PERSIS MOCKUP ===== */
    [data-testid="stSidebar"] {{ background: #123F2D !important; }}
    [data-testid="stSidebar"] * {{ color: #F4FBF6 !important; }}
    [data-testid="stSidebar"] .stCaption {{ color: #C7DFCE !important; }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label {{ 
        padding: 8px 12px; border-radius: 10px; font-weight: 500; font-size: 14px;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        background: #2E7D5B !important; font-weight: 700;
    }}
    [data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.15) !important; }}

    /* ===== BANNER HEADER ===== */
    .hero-banner {{
    background: 
        linear-gradient(90deg, #DFF2E3 0%, #DFF2E3 45%, rgba(223,242,227,0.2) 60%, rgba(223,242,227,0) 100%),
        url("data:image/png;base64,{banner_base64}");
    background-size: cover;
    background-position: right center;
    background-repeat: no-repeat;
    border-radius: 20px;
    padding: 28px 28px;
    display: flex;
    align-items: center;
    margin-bottom: 18px;
    min-height: 180px;
    }}

      
    .hero-text h1 {{
        font-family: 'Poppins', sans-serif;
        color: #0F3D29;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.1;
    }}
    .hero-text h1 span {{ color: #176B45; }}
    .hero-text p {{
        color: #2F5D43;
        font-size: 1rem;
        margin: 8px 0 0 0;
        font-weight: 500;
    }}
    .hero-badge {{
        background: #0F3D29; color: white;
        padding: 6px 14px; border-radius: 20px;
        font-size: .78rem; font-weight: 700;
        display: inline-block; margin-bottom: 10px;
    }}
    .hero-img {{
        font-size: 85px;
        line-height: 1;
        filter: drop-shadow(0 8px 16px rgba(0,0,0,.15));
    }}
    .hero-sub {{
        background: white; border-radius: 14px; padding: 12px 16px;
        display: flex; align-items: center; gap: 12px;
        margin-bottom: 18px; border: 1px solid #E3ECE5;
    }}
    .hero-sub b {{ color: {GREEN_DARK}; }}

    /* ===== KARTU METRIK ===== */
    .metric-card {{
        background: white; border: 1px solid #E3ECE5; border-radius: 16px;
        padding: 14px 16px; min-height: 118px;
        box-shadow: 0 3px 14px rgba(28,65,43,.05);
        position: relative; overflow: hidden;
    }}
    .metric-card::before {{
        content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px;
        background: var(--accent, {GREEN});
    }}
    .metric-label {{ color: {MUTED}; font-size: .78rem; font-weight: 600; }}
    .metric-value {{ color: {GREEN_DARK}; font-size: 1.9rem; font-weight: 800; margin-top: .2rem; line-height: 1; }}
    .metric-note {{ color: {MUTED}; font-size: .72rem; margin-top: .4rem; }}
    .metric-icon {{ font-size: 1.4rem; float: right; }}

    .section-kicker {{ color: {GREEN}; font-weight: 700; letter-spacing: .04em;
        text-transform: uppercase; font-size: .72rem; }}
    .info-card {{
        background: white; border: 1px solid #E3ECE5; border-radius: 14px;
        padding: 1rem 1.1rem; margin-bottom: .7rem;
    }}
    .chart-card {{
        background: white; border: 1px solid #E3ECE5; border-radius: 16px;
        padding: 14px 16px; margin-bottom: 14px;
    }}
    .chart-card h3 {{ font-size: 1.05rem; margin: 0 0 4px 0; color: {GREEN_DARK}; }}
    .chart-card p {{ font-size: .82rem; color: {MUTED}; margin: 0 0 8px 0; }}
    div[data-testid="stDataFrame"] {{ border: 1px solid #E3ECE5; border-radius: 12px; }}
    .stButton > button {{
        background: {GREEN}; color: white; border: 0; border-radius: 9px;
        font-weight: 700;
    }}
    .stButton > button:hover {{ background: {GREEN_DARK}; color: white; }}
    h1, h2, h3 {{ color: {GREEN_DARK}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------- Helpers ---------------------------
Q_COLS = [f"Q{i:02d}" for i in range(1, 21)]
SCORE_COLS = ["Visual", "Aural", "Read/Write", "Kinesthetic"]
DIMENSIONS = {
    "Visual": Q_COLS[0:5],
    "Aural": Q_COLS[5:10],
    "Read/Write": Q_COLS[10:15],
    "Kinesthetic": Q_COLS[15:20],
}

def metric_card(label, value, note="", icon="", accent=GREEN):
    st.markdown(
        f"""<div class="metric-card" style="--accent:{accent}">
        <div><span class="metric-label">{label}</span><span class="metric-icon">{icon}</span></div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )

def normalize_class(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().upper()
    s = s.replace("KELAS", "").strip()
    mapping = {"4": "IV", "IV": "IV", "5": "V", "V": "V", "6": "VI", "VI": "VI"}
    return mapping.get(s, s)

def read_uploaded_file(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        try:
            data = pd.read_excel(uploaded_file, sheet_name="Input_Data")
        except ValueError:
            uploaded_file.seek(0)
            xls = pd.ExcelFile(uploaded_file)
            st.error(f"Sheet **Input_Data** tidak ditemukan. Sheet tersedia: {', '.join(xls.sheet_names)}")
            return None
    elif name.endswith(".csv"):
        data = pd.read_csv(uploaded_file)
    else:
        st.error("Format file belum didukung. Unggah file .xlsx atau .csv.")
        return None
    return data

def validate_and_score(raw):
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in ["ID_Siswa", "Kelas"] + Q_COLS if c not in df.columns]
    if missing_cols:
        st.error("Kolom wajib tidak ditemukan: " + ", ".join(missing_cols))
        return None, None
    df = df[["ID_Siswa", "Kelas"] + Q_COLS].copy()
    df["ID_Siswa"] = df["ID_Siswa"].astype("string").str.strip()
    df["Kelas"] = df["Kelas"].apply(normalize_class)
    for col in Q_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    has_any = df[["ID_Siswa", "Kelas"] + Q_COLS].notna().any(axis=1)
    df = df.loc[has_any].copy()
    issues = []
    if df.empty:
        st.warning("Belum ada data siswa pada file yang diunggah.")
        return None, None
    missing_id = df["ID_Siswa"].isna() | (df["ID_Siswa"] == "")
    if missing_id.any():
        issues.append(f"{int(missing_id.sum())} baris tidak memiliki ID_Siswa.")
    invalid_class = ~df["Kelas"].isin(["IV", "V", "VI"])
    if invalid_class.any():
        issues.append(f"{int(invalid_class.sum())} baris memiliki kelas selain IV, V, atau VI.")
    answer_matrix = df[Q_COLS]
    incomplete = answer_matrix.isna().any(axis=1)
    out_of_range = ((answer_matrix < 1) | (answer_matrix > 5)).any(axis=1)
    non_integer = answer_matrix.notna().any(axis=1) & (answer_matrix % 1 != 0).any(axis=1)
    if incomplete.any():
        issues.append(f"{int(incomplete.sum())} baris memiliki jawaban kosong/tidak numerik.")
    if out_of_range.any():
        issues.append(f"{int(out_of_range.sum())} baris memiliki skor di luar rentang 1–5.")
    if non_integer.any():
        issues.append(f"{int(non_integer.sum())} baris memiliki skor bukan bilangan bulat.")
    duplicated = df["ID_Siswa"].duplicated(keep=False) & df["ID_Siswa"].notna()
    if duplicated.any():
        issues.append(f"{int(duplicated.sum())} baris memiliki ID_Siswa duplikat.")
    if issues:
        st.error("Data perlu diperbaiki sebelum clustering:")
        for issue in issues:
            st.write(f"- {issue}")
        return df, None
    for dimension, items in DIMENSIONS.items():
        df[dimension] = df[items].sum(axis=1)
    return df, df[["ID_Siswa", "Kelas"] + SCORE_COLS].copy()

def run_clustering(scores, standardize=False, random_state=42, k_min=2, k_max=6):
    X = scores[SCORE_COLS].astype(float).to_numpy()
    scaler = StandardScaler()
    X_model = scaler.fit_transform(X) if standardize else X
    max_k = min(k_max, len(scores) - 1)
    min_k = max(2, k_min)
    if max_k < min_k:
        raise ValueError("Jumlah responden tidak cukup untuk menguji rentang jumlah klaster.")
    rows = []
    models = {}
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
        labels = model.fit_predict(X_model)
        if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(scores):
            continue
        sil = silhouette_score(X_model, labels)
        dbi = davies_bouldin_score(X_model, labels)
        rows.append({"Jumlah Klaster (K)": k, "Inertia": model.inertia_, "Silhouette Score": sil, "Davies-Bouldin Index": dbi})
        models[k] = (model, labels)
    if not rows:
        raise ValueError("Evaluasi klaster tidak dapat dihitung.")
    evaluation = pd.DataFrame(rows)
    best_k = int(evaluation.sort_values(["Silhouette Score", "Davies-Bouldin Index"], ascending=[False, True]).iloc[0]["Jumlah Klaster (K)"])
    return X_model, evaluation, best_k, models, scaler

def profile_name(row):
    values = row[SCORE_COLS]
    ordered = values.sort_values(ascending=False)
    top = ordered.index[0]
    second = ordered.index[1]
    if float(ordered.iloc[0] - ordered.iloc[1]) <= 1.5:
        return f"Multimodal: {top} + {second}"
    return f"Kecenderungan {top}"

def build_clustered_data(scores, model, labels):
    result = scores.copy()
    result["Cluster"] = [f"Cluster {x+1}" for x in labels]
    return result

# --------------------------- Sidebar - PERSIS MOCKUP ---------------------------
with st.sidebar:
    logo_path = Path(__file__).parent / "logo_sd_ainul_hayat.webp"
    if logo_path.exists():
        st.image(str(logo_path), width=110)
    st.markdown(
        """
        <div style="padding:.1rem .25rem .6rem .25rem;">
          <div style="font-size:1.25rem;font-weight:800;line-height:1.1;">SD AINUL HAYAT</div>
          <div style="font-size:.78rem;color:#C7DFCE;">Learning Preference Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGASI",
        [
            "🏠 Dashboard Utama",
            "📋 Data Siswa",
            "📊 Analisis VARK",
            "🔍 K-Means Clustering",
            "✅ Evaluasi Clustering",
            "🌱 Pembelajaran Mendalam",
            "📄 Laporan Hasil",
        ],
    )
    # Hapus emoji untuk logika halaman
    page_clean = page.split(" ", 1)[1] if " " in page else page
    st.markdown("---")
    st.caption("Unggah data penelitian")
    uploaded = st.file_uploader("File Excel (.xlsx) atau CSV", type=["xlsx", "xls", "csv"])
    st.caption("Excel: gunakan sheet bernama Input_Data.")
    standardize = st.checkbox("Gunakan standardisasi Z-score", value=False)
    st.markdown("---")
    st.caption("📍 SD Ainul Hayat\nKelas IV, V, VI • Tahun Ajaran 2025/2026")

page = page_clean
page = page_clean

# --------------------------- Hero Banner ---------------------------
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-text">
            <div class="hero-badge">✦ SD AINUL HAYAT • KELAS IV, V, VI</div>
            <h1>Learning <span>Preference <span>Analytics</span></h1>
            <p>Memahami Cara Belajar Setiap Siswa, Untuk Pembelajaran yang Lebih Bermakna.</p>
        </div>
       
    </div>
    """,
    unsafe_allow_html=True,
)

if uploaded is None:
    st.info("Silakan unggah file Excel hasil pengisian kuesioner VARK untuk mulai melihat analisis.")
    col1, col2 = st.columns([1.25, 1])
    with col1:
        st.subheader("Alur penggunaan")
        st.write("1. Isi template Excel `Input_Data` dengan kode siswa, kelas, dan jawaban Q01–Q20.\n2. Simpan file dalam format `.xlsx`.\n3. Unggah file melalui panel sebelah kiri.\n4. Periksa kualitas data sebelum menjalankan analisis.\n5. Tinjau hasil clustering dan unduh laporan.")
    with col2:
        st.markdown(
            """
            <div class="info-card">
              <div class="section-kicker">Dimensi pengukuran</div>
              <h3 style="margin:.45rem 0;">Empat dimensi VARK</h3>
              <p>🔵 <b>Visual</b> — gambar, diagram, grafik</p>
              <p>🟠 <b>Aural</b> — diskusi, penjelasan lisan</p>
              <p>🟣 <b>Read/Write</b> — membaca, menulis</p>
              <p>🟢 <b>Kinesthetic</b> — praktik, pengalaman</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

# --------------------------- Load and validate ---------------------------
raw = read_uploaded_file(uploaded)
if raw is None:
    st.stop()
validated, scores = validate_and_score(raw)
if scores is None:
    if validated is not None:
        st.subheader("Pratinjau data yang perlu diperbaiki")
        st.dataframe(validated, use_container_width=True, hide_index=True)
    st.stop()

try:
    X_model, evaluation, best_k, models, scaler = run_clustering(scores, standardize=standardize, k_min=2, k_max=6)
except Exception as exc:
    st.error(f"Clustering belum dapat dijalankan: {exc}")
    st.stop()

model, labels = models[best_k]
clustered = build_clustered_data(scores, model, labels)
clustered["Profil Klaster"] = clustered[SCORE_COLS].apply(profile_name, axis=1)

# --------------------------- Page: Dashboard Utama - PERSIS MOCKUP ---------------------------
if page == "Dashboard Utama":
    st.markdown('<div class="section-kicker">Ringkasan Penelitian</div>', unsafe_allow_html=True)
    st.header("Dashboard Utama")
    st.write("Ringkasan hasil pemetaan preferensi belajar siswa SD Ainul Hayat berdasarkan model VARK dan K-Means Clustering.")

    n = len(clustered)
    n_iv = int((clustered["Kelas"] == "IV").sum())
    n_v = int((clustered["Kelas"] == "V").sum())
    n_vi = int((clustered["Kelas"] == "VI").sum())
    silhouette = float(evaluation.loc[evaluation["Jumlah Klaster (K)"] == best_k, "Silhouette Score"].iloc[0])
    dbi_val = float(evaluation.loc[evaluation["Jumlah Klaster (K)"] == best_k, "Davies-Bouldin Index"].iloc[0])

    # 6 KARTU - BARIS 1
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Siswa Dianalisis", f"{n}", "Semua data valid & lengkap", "👥", "#176B45")
    with c2: metric_card("Kelas IV", f"{n_iv} Siswa", f"{n_iv/n*100:.1f}% dari total", "📚", "#3B82F6")
    with c3: metric_card("Kelas V", f"{n_v} Siswa", f"{n_v/n*100:.1f}% dari total", "📖", "#F59E0B")
    with c4: metric_card("Kelas VI", f"{n_vi} Siswa", f"{n_vi/n*100:.1f}% dari total", "🎓", "#8B5CF6")
    # 6 KARTU - BARIS 2
    c5, c6, c7, c8 = st.columns(4)
    with c5: metric_card("Jumlah Klaster Terpilih", f"K = {best_k}", "Berdasarkan Silhouette tertinggi", "🎯", "#10B981")
    with c6: metric_card("Silhouette Score", f"{silhouette:.2f}", "Semakin dekat 1 semakin baik", "⭐", "#EF4444")
    with c7: metric_card("Davies-Bouldin Index", f"{dbi_val:.2f}", "Semakin kecil semakin baik", "📉", "#14B8A6")
    with c8: metric_card("Dimensi VARK", "4 Dimensi", "V • A • R • K", "🧠", "#6366F1")

    # GRAFIK 2 KOLOM - PERSIS MOCKUP
    cluster_counts = clustered["Cluster"].value_counts().rename_axis("Cluster").reset_index(name="Jumlah Siswa")
    # Urutkan Cluster 1..n
    cluster_counts["num"] = cluster_counts["Cluster"].str.extract(r"(\d+)").astype(int)
    cluster_counts = cluster_counts.sort_values("num")

    col_left, col_right = st.columns([1.15, 1])
    with col_left:
        st.markdown('<div class="chart-card"><h3>📊 Distribusi Anggota Klaster</h3><p>Jumlah siswa pada setiap klaster hasil K-Means</p>', unsafe_allow_html=True)
        fig = px.bar(cluster_counts, x="Cluster", y="Jumlah Siswa", color="Cluster",
                     color_discrete_sequence=CLUSTER_COLORS, text="Jumlah Siswa")
        fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                          margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Jumlah siswa")
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with col_right:
        st.markdown('<div class="chart-card"><h3>🥧 Profil Dominan Siswa</h3><p>Proporsi profil VARK dominan</p>', unsafe_allow_html=True)
        # Profil dominan dari skor tertinggi per siswa
        dominant = scores[SCORE_COLS].idxmax(axis=1).value_counts().rename_axis("Dimensi").reset_index(name="Jumlah")
        fig2 = px.pie(dominant, names="Dimensi", values="Jumlah", hole=.45,
                      color="Dimensi", color_discrete_map=VARK_COLORS)
        fig2.update_layout(margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor="white", showlegend=True)
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # RATA-RATA VARK
    st.markdown('<div class="chart-card"><h3>📈 Rata-rata Skor VARK Seluruh Siswa</h3><p>Skor rata-rata per dimensi (rentang 5–25)</p>', unsafe_allow_html=True)
    means = scores[SCORE_COLS].mean().rename_axis("Dimensi").reset_index(name="Rata-rata Skor")
    fig = px.bar(means, x="Dimensi", y="Rata-rata Skor", color="Dimensi",
                 color_discrete_map=VARK_COLORS, text_auto=".2f")
    fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Rata-rata skor")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    st.caption("Interpretasi skor menunjukkan kecenderungan preferensi yang dilaporkan siswa, bukan kemampuan tetap atau label permanen.")

# --------------------------- Page: Data Siswa ---------------------------
elif page == "Data Siswa":
    st.header("Data Siswa")
    st.write("Periksa data anonim, kelas, jawaban, dan hasil penghitungan skor VARK.")
    class_filter = st.multiselect("Filter kelas", ["IV", "V", "VI"], default=["IV", "V", "VI"])
    view = clustered[clustered["Kelas"].isin(class_filter)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.caption(f"Menampilkan {len(view)} dari {len(clustered)} siswa.")
    st.download_button("Unduh data skor dan klaster (CSV)", data=view.to_csv(index=False).encode("utf-8-sig"),
                       file_name="hasil_pemetaan_vark_sd_ainul_hayat.csv", mime="text/csv")

# --------------------------- Page: Analisis VARK ---------------------------
elif page == "Analisis VARK":
    st.header("Analisis Preferensi Belajar VARK")
    st.write("Analisis deskriptif empat dimensi preferensi belajar pada seluruh responden.")
    class_choice = st.selectbox("Pilih kelas", ["Semua kelas", "IV", "V", "VI"])
    subset = scores if class_choice == "Semua kelas" else scores[scores["Kelas"] == class_choice]
    if subset.empty:
        st.warning("Tidak ada data untuk kelas yang dipilih.")
    else:
        means = subset[SCORE_COLS].mean()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="chart-card"><h3>Radar Rata-rata VARK</h3></div>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=means.values, theta=means.index, fill="toself",
                                          line_color=GREEN, fillcolor="rgba(23,107,69,.18)", name="Rata-rata skor"))
            fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 25])), showlegend=False,
                              paper_bgcolor="white", margin=dict(l=30, r=30, t=30, b=30))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown('<div class="chart-card"><h3>Sebaran Skor per Dimensi</h3></div>', unsafe_allow_html=True)
            long_data = subset.melt(id_vars=["ID_Siswa", "Kelas"], value_vars=SCORE_COLS, var_name="Dimensi", value_name="Skor")
            fig = px.box(long_data, x="Dimensi", y="Skor", color="Dimensi", color_discrete_map=VARK_COLORS)
            fig.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Statistik deskriptif")
        stats = subset[SCORE_COLS].agg(["mean", "std", "min", "median", "max"]).T.reset_index()
        stats = stats.rename(columns={"index": "Dimensi", "mean": "Rata-rata", "std": "Simpangan Baku", "min": "Minimum", "median": "Median", "max": "Maksimum"})
        st.dataframe(stats.round(2), use_container_width=True, hide_index=True)

# --------------------------- Page: K-Means ---------------------------
elif page == "K-Means Clustering":
    st.header("K-Means Clustering")
    st.write("Pengelompokan dilakukan menggunakan empat skor VARK. ID siswa dan kelas tidak digunakan sebagai fitur model.")
    st.info(f"Jumlah klaster yang dipilih dari kandidat K=2–{min(6, len(scores)-1)} adalah **K = {best_k}** berdasarkan Silhouette Score tertinggi, dengan DBI sebagai pertimbangan tambahan.")
    profile = clustered.groupby("Cluster")[SCORE_COLS].mean().reset_index()
    fig = px.line(profile.melt(id_vars="Cluster", var_name="Dimensi", value_name="Rata-rata Skor"),
                  x="Dimensi", y="Rata-rata Skor", color="Cluster", markers=True,
                  color_discrete_sequence=CLUSTER_COLORS)
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Rata-rata skor centroid")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("#### Profil centroid setiap klaster")
    profile["Interpretasi awal"] = profile[SCORE_COLS].apply(profile_name, axis=1)
    st.dataframe(profile.round(2), use_container_width=True, hide_index=True)
    st.markdown("#### Visualisasi dua dimensi (PCA)")
    if len(scores) >= 3:
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_model)
        pca_df = clustered[["ID_Siswa", "Kelas", "Cluster"]].copy()
        pca_df["Komponen 1"] = coords[:, 0]
        pca_df["Komponen 2"] = coords[:, 1]
        fig = px.scatter(pca_df, x="Komponen 1", y="Komponen 2", color="Cluster", symbol="Kelas",
                         hover_data=["Kelas"], color_discrete_sequence=CLUSTER_COLORS)
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Variansi yang dijelaskan dua komponen PCA: {pca.explained_variance_ratio_.sum():.1%}. Visualisasi PCA merupakan proyeksi, bukan ruang asli empat dimensi.")
    else:
        st.warning("Data terlalu sedikit untuk visualisasi PCA.")

# --------------------------- Page: Evaluasi ---------------------------
elif page == "Evaluasi Clustering":
    st.header("Evaluasi Kualitas Clustering")
    st.write("Bandingkan kandidat jumlah klaster menggunakan Inertia, Silhouette Score, dan Davies-Bouldin Index.")
    st.dataframe(evaluation.round(4), use_container_width=True, hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(evaluation, x="Jumlah Klaster (K)", y="Inertia", markers=True, title="Elbow Method — Inertia")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.line(evaluation, x="Jumlah Klaster (K)", y="Silhouette Score", markers=True, title="Silhouette Score")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    fig = px.line(evaluation, x="Jumlah Klaster (K)", y="Davies-Bouldin Index", markers=True, title="Davies-Bouldin Index")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
    st.warning("Pemilihan K tidak sebaiknya hanya berdasarkan satu metrik. Tinjau pola Elbow, Silhouette, DBI, ukuran klaster, dan interpretabilitas substantif.")

# --------------------------- Page: Pembelajaran Mendalam ---------------------------
elif page == "Pembelajaran Mendalam":
    st.header("Pemanfaatan untuk Pembelajaran Mendalam")
    st.write("Hasil pemetaan VARK dapat menjadi informasi pendukung bagi guru untuk merancang variasi pengalaman belajar. Preferensi bukan label tetap dan tidak boleh membatasi siswa pada satu cara belajar.")
    principles = [
        ("Berkesadaran (Mindful)", "Membantu siswa memahami tujuan belajar, menyadari proses berpikir, dan melakukan refleksi.", "🌱"),
        ("Bermakna (Meaningful)", "Menghubungkan pengetahuan dengan konteks, pengalaman, dan persoalan kehidupan nyata.", "📚"),
        ("Menggembirakan (Joyful)", "Menciptakan pengalaman belajar yang positif, menantang, interaktif, dan memotivasi.", "✨"),
    ]
    cols = st.columns(3)
    for col, (title, desc, emoji) in zip(cols, principles):
        with col:
            st.markdown(f"""<div class="info-card" style="min-height:190px;">
            <div style="font-size:1.7rem;">{emoji}</div>
            <h3 style="font-size:1rem;">{title}</h3>
            <p style="font-size:.86rem;color:{MUTED};">{desc}</p>
            </div>""", unsafe_allow_html=True)
    st.markdown("### Ide variasi aktivitas berdasarkan profil preferensi")
    suggestions = pd.DataFrame([
        ["Visual", "Diagram, gambar, peta konsep, grafik, video", "Memahami hubungan antarkonsep melalui representasi visual."],
        ["Aural", "Diskusi, tanya jawab, cerita, penjelasan lisan", "Mendorong dialog, penalaran, dan refleksi bersama."],
        ["Read/Write", "Membaca sumber, membuat catatan, rangkuman, jurnal", "Mengembangkan literasi dan pengolahan informasi."],
        ["Kinesthetic", "Praktik, eksperimen, simulasi, proyek", "Menghubungkan konsep dengan pengalaman nyata."],
    ], columns=["Dimensi", "Contoh variasi aktivitas", "Potensi pemanfaatan"])
    st.dataframe(suggestions, use_container_width=True, hide_index=True)
    st.caption("Guru tetap dianjurkan memadukan berbagai aktivitas untuk seluruh siswa, bukan mengunci aktivitas berdasarkan label klaster.")

# --------------------------- Page: Laporan ---------------------------
elif page == "Laporan Hasil":
    st.header("Laporan Hasil Pemetaan")
    st.write("Unduh data hasil penghitungan skor VARK dan keanggotaan klaster untuk dokumentasi penelitian.")
    st.markdown("#### Ringkasan klaster")
    summary = clustered.groupby("Cluster").agg(Jumlah_Siswa=("ID_Siswa", "count"), Visual=("Visual", "mean"), Aural=("Aural", "mean"), Read_Write=("Read/Write", "mean"), Kinesthetic=("Kinesthetic", "mean")).reset_index()
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
    st.markdown("#### Distribusi klaster berdasarkan kelas")
    cross = pd.crosstab(clustered["Kelas"], clustered["Cluster"])
    st.dataframe(cross, use_container_width=True)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        clustered.to_excel(writer, sheet_name="Hasil_Clustering", index=False)
        evaluation.to_excel(writer, sheet_name="Evaluasi_K", index=False)
        summary.to_excel(writer, sheet_name="Profil_Klaster", index=False)
        cross.to_excel(writer, sheet_name="Distribusi_Kelas")
    st.download_button("Unduh laporan lengkap (Excel)", data=output.getvalue(),
                       file_name="Laporan_VARK_SD_Ainul_Hayat.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.markdown("---")
st.caption("SD Ainul Hayat · Dashboard penelitian VARK & K-Means Clustering. Hasil merupakan pemetaan preferensi yang dilaporkan siswa dan bukan diagnosis atau label kemampuan tetap.")