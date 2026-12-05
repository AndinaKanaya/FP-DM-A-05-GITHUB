from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================

st.set_page_config(
    page_title="Clustering Kabupaten/Kota Pulau Jawa 2024",
    page_icon="📊",
    layout="wide",
)

WARNA = {"Cluster 0": "#C2410C", "Cluster 1": "#0F766E"}
AKSEN = "#C2410C"

st.markdown(
    """<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&display=swap');
.stApp{background:#FAF7F2}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.6rem;max-width:1240px}
[data-testid="stMainBlockContainer"] hr{border:none;margin:.4rem 0}
h1,h2,h3,.hd{font-family:'Fraunces',Georgia,serif!important;color:#1F1B16}
h3{font-size:1.25rem!important;font-weight:600!important}
[data-testid="stSidebar"]{border-right:1px solid #E7DED3}
.brand{font-weight:700;font-size:1.1rem;color:#1F1B16;display:flex;align-items:center;margin:4px 0 22px}
.logo{display:inline-flex;width:32px;height:32px;border-radius:10px;background:linear-gradient(135deg,#E2622C,#B83A10);color:#fff;align-items:center;justify-content:center;margin-right:10px;font-family:'Fraunces',serif}
.lab{font-size:.58rem;letter-spacing:.18em;color:#A8998A;margin-left:6px;font-weight:500}
.side div{padding:11px 0;border-bottom:1px solid #E7DED3;font-size:.88rem;color:#4A4036;line-height:1.4}
.side div:last-child{border-bottom:none}
.side b{font-size:.74rem;color:#8A7B6C;text-transform:uppercase;letter-spacing:.06em;font-weight:600}
.hd{font-size:2.5rem;font-weight:600;letter-spacing:-.02em;margin:26px 0 4px;line-height:1.15}
.hd .g{color:#A8998A}
.hs{color:#7A6C5E;font-size:.95rem;margin-bottom:20px;max-width:900px}
.ct{font-weight:600;font-size:1.02rem;color:#1F1B16}
.cs{color:#A8998A;font-size:.82rem;margin-bottom:6px}
[class*="st-key-kartu_"],.stTabs [data-baseweb="tab-panel"]{background:#FFFDFA;border:1px solid #E7DED3;border-radius:20px;padding:22px 26px}
.stTabs [data-baseweb="tab-list"]{gap:4px;background:#FFFDFA;border:1px solid #E7DED3;padding:4px;border-radius:999px;width:fit-content}
.stTabs [data-baseweb="tab"]{border-radius:999px;padding:6px 18px;height:auto}
.stTabs [aria-selected="true"]{background:#FBE9DC;border:1px solid #EBBFA2}
.stTabs [aria-selected="true"] p{color:#B83A10;font-weight:600}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
.stTabs [data-baseweb="tab-panel"]{margin-top:14px}
.kpi{background:#FFFDFA;border:1px solid #E7DED3;border-radius:20px;padding:18px 22px}
.kpi.utama{background:linear-gradient(135deg,#D9561F,#B83A10);border-color:#B83A10}
.kpi .l{color:#A8998A;font-size:.74rem;text-transform:uppercase;letter-spacing:.07em}
.kpi .v{color:#1F1B16;font-size:1.9rem;font-weight:700;line-height:1.3}
.kpi .s{color:#7A6C5E;font-size:.84rem}
.kpi.utama .l,.kpi.utama .s{color:#FDE3D3}
.kpi.utama .v{color:#fff}
</style>""",
    unsafe_allow_html=True,
)


def kpi(kolom, label, nilai, ket="", utama=False):
    kelas = "kpi utama" if utama else "kpi"
    kolom.markdown(
        f'<div class="{kelas}"><div class="l">{label}</div>'
        f'<div class="v">{nilai}</div><div class="s">{ket}</div></div>',
        unsafe_allow_html=True,
    )


def header(tebal, abu, ket=""):
    st.markdown(
        f'<div class="hd">{tebal} <span class="g">{abu}</span></div>'
        f'<div class="hs">{ket}</div>',
        unsafe_allow_html=True,
    )


def judul_kartu(judul, ket=""):
    st.markdown(
        f'<div class="ct">{judul}</div><div class="cs">{ket}</div>',
        unsafe_allow_html=True,
    )


def tata(fig, tinggi=380):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.1, x=1, xanchor="right"),
        font=dict(color="#4A4036"),
        legend_title_text="",
        title_font=dict(size=15, color="#0F172A"),
    )
    fig.update_xaxes(gridcolor="#EFE6DB", zeroline=False)
    fig.update_yaxes(gridcolor="#EFE6DB", zeroline=False)
    try:
        fig.update_layout(barcornerradius=8)
    except Exception:
        pass
    return fig


FITUR = ["IPM", "P0", "TPT", "PDRB_Kapita"]
KOLOM_IDENTITAS = ["Provinsi", "Kabupaten/Kota", "Jenis"]

JUDUL = (
    "Pengelompokan Kabupaten/Kota di Pulau Jawa Berdasarkan Indikator "
    "Pembangunan Manusia dan Sosial Ekonomi Menggunakan Algoritma "
    "K-Means Clustering"
)

DESKRIPSI = (
    "Pengelompokan wilayah berdasarkan Indeks Pembangunan Manusia, "
    "persentase penduduk miskin, Tingkat Pengangguran Terbuka, "
    "dan PDRB per kapita tahun 2024."
)

FILE_DATA = (
    Path(__file__).parent / "data" / "Dataset_Final_Data_Mining_2024.xlsx"
)


# ============================================================
# 2. FUNGSI LOAD DATA DAN PEMODELAN
# ============================================================

@st.cache_data
def muat_dan_cluster():
    """Membaca dataset, preprocessing, lalu K-Means.

    Konfigurasi mengikuti notebook Google Colab:
    - np.log1p pada PDRB per kapita
    - StandardScaler
    - K-Means K=2, random_state=42, n_init=10
    """
    if not FILE_DATA.exists():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {FILE_DATA}")

    df = pd.read_excel(FILE_DATA)

    kolom_hilang = [k for k in KOLOM_IDENTITAS + FITUR if k not in df.columns]
    if kolom_hilang:
        raise ValueError(f"Kolom berikut tidak ditemukan: {kolom_hilang}")

    df[FITUR] = df[FITUR].apply(pd.to_numeric, errors="coerce")
    if df[FITUR].isnull().any().any():
        raise ValueError(
            "Terdapat data kosong atau nilai nonnumerik pada kolom "
            "indikator. Periksa dataset terlebih dahulu."
        )

    # Preprocessing
    X = df[FITUR].copy()
    X["PDRB_Kapita"] = np.log1p(X["PDRB_Kapita"])
    X_scaled = StandardScaler().fit_transform(X)

    # Model final
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    label = kmeans.fit_predict(X_scaled)

    df_hasil = df.copy()
    df_hasil["Cluster"] = label

    # PCA hanya untuk visualisasi
    pca = PCA(n_components=2)
    hasil_pca = pca.fit_transform(X_scaled)
    df_pca = pd.DataFrame(hasil_pca, columns=["PC1", "PC2"])
    df_pca["Cluster"] = label.astype(str)

    return df, df_hasil, X_scaled, df_pca, pca.explained_variance_ratio_


@st.cache_data
def hitung_evaluasi_k(_X_scaled):
    """Evaluasi K=2 sampai K=10 (sama seperti di notebook)."""
    baris = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lab = km.fit_predict(_X_scaled)
        baris.append(
            {
                "K": k,
                "Inertia": km.inertia_,
                "Silhouette": silhouette_score(_X_scaled, lab),
                "Davies-Bouldin": davies_bouldin_score(_X_scaled, lab),
                "Calinski-Harabasz": calinski_harabasz_score(_X_scaled, lab),
            }
        )
    return pd.DataFrame(baris)


# ============================================================
# 3. MEMUAT DATA DAN RINGKASAN YANG DIPAKAI BANYAK HALAMAN
# ============================================================

try:
    df, df_hasil, X_scaled, df_pca, explained_variance = muat_dan_cluster()
except Exception as e:
    st.error("Terjadi kesalahan saat memuat dataset atau menjalankan model.")
    st.exception(e)
    st.stop()

jumlah = df_hasil["Cluster"].value_counts().reindex([0, 1], fill_value=0)
persen = (
    df_hasil["Cluster"].value_counts(normalize=True)
    .reindex([0, 1], fill_value=0) * 100
)

profil_cluster = df_hasil.groupby("Cluster")[FITUR].mean().reindex([0, 1])
median_cluster = df_hasil.groupby("Cluster")[FITUR].median().reindex([0, 1])

distribusi_provinsi = pd.crosstab(
    df_hasil["Provinsi"], df_hasil["Cluster"]
).reindex(columns=[0, 1], fill_value=0)

distribusi_provinsi_persen = (
    pd.crosstab(df_hasil["Provinsi"], df_hasil["Cluster"], normalize="index")
    .reindex(columns=[0, 1], fill_value=0) * 100
)

komposisi_jenis = pd.crosstab(
    df_hasil["Jenis"], df_hasil["Cluster"]
).reindex(columns=[0, 1], fill_value=0)


# ============================================================
# 4. MENU SIDEBAR
# ============================================================

PAGES = [
    "Dashboard",
    "Exploratory Data Analysis",
    "Hasil Clustering",
    "Data Wilayah",
    "Interpretasi dan Implikasi",
]

st.sidebar.markdown(
    '<div class="brand"><span class="logo">C</span>Clustering<span class="lab">JAWA 2024</span></div>',
    unsafe_allow_html=True,
)
st.sidebar.markdown("### Pengaturan model")
st.sidebar.markdown(
    """<div class="side">
<div><b>Algoritma</b><br>K-Means Clustering</div>
<div><b>Jumlah cluster</b><br>K = 2</div>
<div><b>random_state / n_init</b><br>42 / 10</div>
<div><b>Preprocessing</b><br>log1p pada PDRB, StandardScaler</div>
<div><b>Fitur</b><br>IPM, P0, TPT, PDRB per kapita</div>
</div>""",
    unsafe_allow_html=True,
)
st.sidebar.caption("Sumber data: Badan Pusat Statistik (BPS), tahun 2024.")

pilihan = st.segmented_control(
    "Navigasi", PAGES, default="Dashboard", key="nav",
    label_visibility="collapsed",
)
if pilihan:
    st.session_state["halaman_aktif"] = pilihan
halaman = st.session_state.get("halaman_aktif", "Dashboard")

df_lbl = df_hasil.assign(Cluster="Cluster " + df_hasil["Cluster"].astype(str))

if halaman == "Dashboard":
    header("Dashboard", "Clustering Pulau Jawa 2024", JUDUL)

    a, b, c, d = st.columns(4)
    kpi(a, "Wilayah", len(df), "kabupaten/kota", utama=True)
    kpi(b, "Provinsi", df["Provinsi"].nunique(), "di Pulau Jawa")
    kpi(c, "Indikator", len(FITUR), "IPM, P0, TPT, PDRB")
    kpi(d, "Jumlah cluster", 2, "K-Means (K=2)")
    st.write("")

    k0, k1 = st.columns(2)
    kpi(k0, "Cluster 0", f"{jumlah[0]} wilayah", f"{persen[0]:.2f}% dari seluruh wilayah")
    kpi(k1, "Cluster 1", f"{jumlah[1]} wilayah", f"{persen[1]:.2f}% dari seluruh wilayah")
    st.write("")

    g1, g2 = st.columns(2)
    with g1.container(key="kartu_proporsi"):
        judul_kartu("Proporsi anggota cluster", "Persentase wilayah pada setiap cluster")
        fig = px.pie(
            names=["Cluster 0", "Cluster 1"],
            values=[jumlah[0], jumlah[1]],
            hole=0.55,
            color=["Cluster 0", "Cluster 1"],
            color_discrete_map=WARNA,
        )
        st.plotly_chart(tata(fig, 330), width="stretch")
    with g2.container(key="kartu_provinsi"):
        judul_kartu("Anggota cluster per provinsi", "Jumlah wilayah pada setiap cluster")
        dp = df_lbl.groupby(["Provinsi", "Cluster"]).size().reset_index(name="Jumlah")
        fig = px.bar(dp, x="Provinsi", y="Jumlah", color="Cluster",
                     barmode="stack", color_discrete_map=WARNA)
        st.plotly_chart(tata(fig, 330), width="stretch")

    st.write("")
    st.markdown("### Indikator Penelitian")
    cols = st.columns(4)
    for col, (nama, ket) in zip(cols, [
        ("IPM", "Indeks Pembangunan Manusia"),
        ("P0", "Persentase Penduduk Miskin"),
        ("TPT", "Tingkat Pengangguran Terbuka"),
        ("PDRB per Kapita", "ADHB, ribu rupiah"),
    ]):
        kpi(col, "Indikator", nama, ket)


elif halaman == "Exploratory Data Analysis":
    header("Exploratory", "Data Analysis", "Gambaran umum dataset sebelum pemodelan. PDRB per kapita dalam ribu rupiah (ADHB).")
    t1, t2, t3, t4 = st.tabs(
        ["Statistik Deskriptif", "Distribusi", "Boxplot", "Korelasi"]
    )
    with t1:
        st.dataframe(df[FITUR].describe().T.round(4), width="stretch")
    with t2:
        pilih = st.selectbox("Pilih indikator:", FITUR)
        fig = px.histogram(df, x=pilih, nbins=15, marginal="box",
                           color_discrete_sequence=[AKSEN],
                           title=f"Distribusi {pilih}")
        fig.update_yaxes(title_text="Frekuensi", row=1, col=1)
        st.plotly_chart(tata(fig, 450), width="stretch")
    with t3:
        kolom = st.columns(2)
        for i, k in enumerate(FITUR):
            fig = px.box(df, y=k, points="outliers",
                         color_discrete_sequence=[AKSEN],
                         title=f"Boxplot {k}")
            kolom[i % 2].plotly_chart(tata(fig, 320), width="stretch")
    with t4:
        fig = px.imshow(df[FITUR].corr(), text_auto=".2f",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Matriks Korelasi Antarindikator")
        st.plotly_chart(tata(fig, 460), width="stretch")


elif halaman == "Hasil Clustering":
    header("Hasil", "Clustering", "Hasil pengelompokan kabupaten/kota menggunakan K-Means dengan K=2.")
    t1, t2, t3, t4 = st.tabs(
        ["Ringkasan", "Profil Cluster", "Visualisasi PCA", "Evaluasi Pemilihan K"]
    )

    with t1:
        c0, c1 = st.columns(2)
        kpi(c0, "Cluster 0", f"{jumlah[0]} wilayah", f"{persen[0]:.2f}%")
        kpi(c1, "Cluster 1", f"{jumlah[1]} wilayah", f"{persen[1]:.2f}%")
        st.write("")
        dp = df_lbl.groupby(["Provinsi", "Cluster"]).size().reset_index(name="Jumlah")
        fig = px.bar(dp, x="Provinsi", y="Jumlah", color="Cluster",
                     barmode="stack", color_discrete_map=WARNA,
                     title="Distribusi Cluster Berdasarkan Provinsi")
        st.plotly_chart(tata(fig, 400), width="stretch")
        st.dataframe(distribusi_provinsi, width="stretch")

    with t2:
        st.markdown("**Rata-rata nilai asli setiap indikator**")
        st.dataframe(profil_cluster.round(3), width="stretch")
        df_scaled = pd.DataFrame(X_scaled, columns=FITUR)
        df_scaled["Cluster"] = "Cluster " + df_hasil["Cluster"].astype(str).values
        ps = df_scaled.groupby("Cluster")[FITUR].mean().reset_index().melt(
            id_vars="Cluster", var_name="Indikator", value_name="Rata-rata terstandardisasi")
        fig = px.bar(ps, x="Indikator", y="Rata-rata terstandardisasi",
                     color="Cluster", barmode="group", color_discrete_map=WARNA,
                     title="Profil Rata-rata Indikator Setelah Standardisasi")
        st.plotly_chart(tata(fig, 400), width="stretch")
        st.caption(
            "Nilai positif: di atas rata-rata keseluruhan; negatif: di bawahnya. "
            "PDRB per kapita sudah ditransformasi log1p."
        )

    with t3:
        st.write(
            f"Dua komponen utama menjelaskan **{explained_variance.sum() * 100:.2f}%** "
            "variasi data. PCA hanya untuk visualisasi, bukan fitur K-Means."
        )
        dpca = df_pca.assign(
            Cluster="Cluster " + df_pca["Cluster"],
            Wilayah=df_hasil["Kabupaten/Kota"].values,
            Provinsi=df_hasil["Provinsi"].values,
        )
        fig = px.scatter(
            dpca, x="PC1", y="PC2", color="Cluster",
            hover_name="Wilayah", hover_data=["Provinsi"],
            color_discrete_map=WARNA,
            labels={"PC1": f"PC1 ({explained_variance[0] * 100:.2f}%)",
                    "PC2": f"PC2 ({explained_variance[1] * 100:.2f}%)"},
            title="Visualisasi Hasil K-Means Menggunakan PCA",
        )
        fig.update_traces(marker=dict(size=11, opacity=0.85, line=dict(width=1, color="white")))
        st.plotly_chart(tata(fig, 500), width="stretch")

    with t4:
        st.write(
            "K=2 sampai K=10 diuji dengan Inertia, Silhouette, Davies-Bouldin, "
            "dan Calinski-Harabasz."
        )
        ev = hitung_evaluasi_k(X_scaled)
        st.dataframe(
            ev.style.format({k: "{:.3f}" for k in ev.columns if k != "K"}),
            width="stretch", hide_index=True,
        )
        e1, e2 = st.columns(2)
        f1 = px.line(ev, x="K", y="Inertia", markers=True, title="Elbow (Inertia)",
                     color_discrete_sequence=[AKSEN])
        f2 = px.line(ev, x="K", y="Silhouette", markers=True, title="Silhouette Score",
                     color_discrete_sequence=["#0F766E"])
        e1.plotly_chart(tata(f1, 320), width="stretch")
        e2.plotly_chart(tata(f2, 320), width="stretch")
        st.caption(
            "K=2 memiliki Silhouette dan Calinski-Harabasz tertinggi. Davies-Bouldin "
            "K=2 bukan yang terendah, sehingga pemilihan K=2 tidak didasarkan pada "
            "semua metrik secara bersamaan."
        )


elif halaman == "Data Wilayah":
    header("Data", "Wilayah", "Data kabupaten/kota beserta hasil pengelompokan K-Means.")
    with st.container(key="kartu_data"):
        daftar_provinsi = ["Semua"] + sorted(
            df_hasil["Provinsi"].dropna().unique().tolist()
        )
        f1, f2 = st.columns(2)
        provinsi_pilihan = f1.selectbox("Pilih Provinsi:", daftar_provinsi)
        cluster_pilihan = f2.selectbox(
            "Pilih Cluster:", ["Semua", "Cluster 0", "Cluster 1"]
        )

        data_tampil = df_hasil.copy()
        if provinsi_pilihan != "Semua":
            data_tampil = data_tampil[data_tampil["Provinsi"] == provinsi_pilihan]
        if cluster_pilihan != "Semua":
            nomor = int(cluster_pilihan.split()[-1])
            data_tampil = data_tampil[data_tampil["Cluster"] == nomor]

        st.markdown("### Tabel Data Wilayah")
        st.metric("Jumlah Data Ditampilkan", len(data_tampil))

        kolom_tampil = KOLOM_IDENTITAS + FITUR + ["Cluster"]
        st.dataframe(
            data_tampil[kolom_tampil].round(3),
            width="stretch",
            hide_index=True,
        )

        csv = data_tampil[kolom_tampil].to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Download Data CSV",
            data=csv,
            file_name="data_wilayah_hasil_clustering.csv",
            mime="text/csv",
        )


# ============================================================
# 9. HALAMAN INTERPRETASI DAN IMPLIKASI
# ============================================================

elif halaman == "Interpretasi dan Implikasi":
    header("Interpretasi", "dan Implikasi", "Seluruh angka dihitung langsung dari data dan hasil K-Means pada aplikasi ini.")
    with st.container(key="kartu_interpretasi"):
        c0 = profil_cluster.loc[0]
        c1 = profil_cluster.loc[1]
        m0 = median_cluster.loc[0]
        m1 = median_cluster.loc[1]

        kota0 = int(komposisi_jenis.loc["Kota", 0]) if "Kota" in komposisi_jenis.index else 0
        kota1 = int(komposisi_jenis.loc["Kota", 1]) if "Kota" in komposisi_jenis.index else 0
        kab0 = int(komposisi_jenis.loc["Kabupaten", 0]) if "Kabupaten" in komposisi_jenis.index else 0
        kab1 = int(komposisi_jenis.loc["Kabupaten", 1]) if "Kabupaten" in komposisi_jenis.index else 0
        total_kota = kota0 + kota1

        pdrb_max_0 = df_hasil.loc[df_hasil["Cluster"] == 0, "PDRB_Kapita"].max()

        # Teks di bawah ditulis untuk pola: Cluster 0 = IPM & PDRB lebih tinggi,
        # P0 lebih rendah. Jika pola berubah, tampilkan peringatan.
        pola_sesuai = (
            c0["IPM"] > c1["IPM"]
            and c0["P0"] < c1["P0"]
            and c0["PDRB_Kapita"] > c1["PDRB_Kapita"]
            and c0["TPT"] > c1["TPT"]
        )
        if not pola_sesuai:
            st.warning(
                "Pola cluster berbeda dari yang diasumsikan pada teks "
                "interpretasi. Periksa kembali hasil clustering sebelum "
                "membaca teks di bawah."
            )

        # ---- 1. Profil ----
        st.markdown("### 1. Profil Setiap Cluster")
        st.markdown("**Rata-rata**")
        st.dataframe(profil_cluster.round(2), width="stretch")
        st.markdown("**Median**")
        st.dataframe(median_cluster.round(2), width="stretch")
        st.caption("PDRB per kapita dinyatakan dalam ribu rupiah (ADHB).")
        st.divider()

        # ---- 2. Interpretasi tiap cluster ----
        st.markdown("### 2. Interpretasi Setiap Cluster")

        st.subheader(f"Cluster 0 ({jumlah[0]} wilayah, {persen[0]:.2f}%)")
        st.write(
            f"Cluster 0 memiliki rata-rata IPM yang lebih tinggi "
            f"({c0['IPM']:.2f}), persentase penduduk miskin yang lebih rendah "
            f"({c0['P0']:.2f}%), dan PDRB per kapita yang lebih tinggi "
            f"(rata-rata {c0['PDRB_Kapita']:,.2f} ribu rupiah; median "
            f"{m0['PDRB_Kapita']:,.0f} ribu rupiah) dibandingkan Cluster 1. "
            f"Rata-rata TPT cluster ini ({c0['TPT']:.2f}%) justru lebih "
            f"tinggi daripada Cluster 1. Cluster ini didominasi wilayah "
            f"berstatus kota: {kota0} dari {jumlah[0]} anggotanya adalah kota "
            f"dan {kab0} adalah kabupaten. Rata-rata PDRB per kapita berada "
            f"jauh di atas mediannya, sehingga dipengaruhi oleh sejumlah "
            f"wilayah dengan nilai yang sangat tinggi (maksimum "
            f"{pdrb_max_0:,.0f} ribu rupiah)."
        )

        st.subheader(f"Cluster 1 ({jumlah[1]} wilayah, {persen[1]:.2f}%)")
        st.write(
            f"Cluster 1 memiliki rata-rata IPM yang lebih rendah "
            f"({c1['IPM']:.2f}), persentase penduduk miskin yang lebih tinggi "
            f"({c1['P0']:.2f}%), dan PDRB per kapita yang lebih rendah "
            f"(rata-rata {c1['PDRB_Kapita']:,.2f} ribu rupiah; median "
            f"{m1['PDRB_Kapita']:,.0f} ribu rupiah) dibandingkan Cluster 0. "
            f"Rata-rata TPT cluster ini ({c1['TPT']:.2f}%) lebih rendah. "
            f"Cluster ini didominasi wilayah berstatus kabupaten: {kab1} dari "
            f"{jumlah[1]} anggotanya adalah kabupaten dan {kota1} adalah kota."
        )
        st.divider()

        # ---- 3. Perbedaan ----
        st.markdown("### 3. Perbedaan Karakteristik Kedua Cluster")
        st.markdown(
            f"""
- **IPM:** rata-rata Cluster 0 lebih tinggi sekitar {c0['IPM'] - c1['IPM']:.2f} poin.
- **P0:** rata-rata Cluster 1 lebih tinggi sekitar {c1['P0'] - c0['P0']:.2f} poin.
- **TPT:** rata-rata Cluster 0 lebih tinggi sekitar {c0['TPT'] - c1['TPT']:.2f} poin.
- **PDRB per kapita:** rata-rata Cluster 0 sekitar {c0['PDRB_Kapita'] / c1['PDRB_Kapita']:.1f} kali Cluster 1; berdasarkan median, selisihnya sekitar {m0['PDRB_Kapita'] / m1['PDRB_Kapita']:.1f} kali.
"""
        )
        st.write(
            f"Pada IPM dan P0, rentang nilai kedua cluster saling tumpang "
            f"tindih. Misalnya, IPM Cluster 0 berkisar "
            f"{df_hasil.loc[df_hasil['Cluster'] == 0, 'IPM'].min():.2f} hingga "
            f"{df_hasil.loc[df_hasil['Cluster'] == 0, 'IPM'].max():.2f}, "
            f"sedangkan Cluster 1 berkisar "
            f"{df_hasil.loc[df_hasil['Cluster'] == 1, 'IPM'].min():.2f} hingga "
            f"{df_hasil.loc[df_hasil['Cluster'] == 1, 'IPM'].max():.2f}. "
            f"Artinya, batas antarcluster tidak mutlak."
        )
        st.divider()

        # ---- 4. Distribusi provinsi ----
        st.markdown("### 4. Distribusi Cluster Berdasarkan Provinsi")
        tabel_provinsi = distribusi_provinsi.copy()
        tabel_provinsi.columns = ["Cluster 0 (wilayah)", "Cluster 1 (wilayah)"]
        tabel_provinsi["Cluster 0 (%)"] = distribusi_provinsi_persen[0].round(1)
        tabel_provinsi["Cluster 1 (%)"] = distribusi_provinsi_persen[1].round(1)
        st.dataframe(tabel_provinsi, width="stretch")

        st.write(
            "Kecuali DKI Jakarta, setiap provinsi memiliki wilayah di kedua "
            "cluster. Hal ini menunjukkan adanya variasi kondisi sosial "
            "ekonomi di dalam satu provinsi, sehingga satu provinsi tidak "
            "dapat disimpulkan sebagai satu kelompok saja. Jumlah wilayah "
            "per provinsi juga berbeda-beda (DI Yogyakarta hanya 5 wilayah, "
            "DKI Jakarta 6 wilayah), sehingga persentase pada provinsi kecil "
            "perlu dibaca dengan hati-hati."
        )
        st.divider()

        # ---- 5. Implikasi ----
        st.markdown("### 5. Implikasi Hasil Pengelompokan")
        st.markdown(
            f"""
1. Kondisi sosial ekonomi kabupaten/kota di Pulau Jawa tidak seragam. Wilayah dengan IPM lebih tinggi cenderung memiliki persentase penduduk miskin lebih rendah dan PDRB per kapita lebih tinggi (Cluster 0), sedangkan wilayah dengan IPM lebih rendah cenderung memiliki P0 lebih tinggi dan PDRB per kapita lebih rendah (Cluster 1).
2. Hasil ini dapat menjadi gambaran awal untuk melihat wilayah yang memiliki karakteristik serupa, misalnya sebagai bahan pertimbangan dalam membandingkan wilayah atau menentukan prioritas kajian lebih lanjut. Hasil ini bukan penentu kebijakan.
3. {kab1} dari {jumlah[1]} anggota Cluster 1 adalah kabupaten dan {kota0} dari {total_kota} kota berada di Cluster 0. Pola ini menunjukkan perbedaan karakteristik antara wilayah kota dan kabupaten pada indikator yang digunakan.
4. Perencanaan di tingkat provinsi perlu memperhatikan variasi antarwilayah di dalamnya, karena hampir seluruh provinsi memiliki wilayah di kedua cluster.
5. TPT yang lebih rendah tidak otomatis berarti kondisi ketenagakerjaan lebih baik. TPT hanya mengukur penduduk yang aktif mencari kerja dan tidak menggambarkan kualitas atau jenis pekerjaan.
"""
        )
        st.divider()

        # ---- 6. Batasan ----
        st.markdown("### 6. Batasan Interpretasi")
        evaluasi = hitung_evaluasi_k(X_scaled)
        sil_k2 = evaluasi.loc[evaluasi["K"] == 2, "Silhouette"].iloc[0]
        db_k2 = evaluasi.loc[evaluasi["K"] == 2, "Davies-Bouldin"].iloc[0]
        db_min = evaluasi["Davies-Bouldin"].min()
        k_db_min = int(evaluasi.loc[evaluasi["Davies-Bouldin"].idxmin(), "K"])

        st.markdown(
            f"""
1. K-Means hanya mengelompokkan wilayah berdasarkan kemiripan nilai indikator. Hasilnya tidak menunjukkan hubungan sebab-akibat, dan label Cluster 0 dan Cluster 1 bukan kategori resmi seperti daerah maju atau tertinggal.
2. Kualitas pemisahan cluster tergolong sedang. Silhouette Score untuk K=2 adalah {sil_k2:.3f}. Davies-Bouldin Index K=2 ({db_k2:.3f}) bukan yang terendah; nilai terendah ada pada K={k_db_min} ({db_min:.3f}). Pemilihan K=2 terutama didasarkan pada Silhouette Score dan Calinski-Harabasz Index tertinggi, bukan pada seluruh metrik secara bersamaan.
3. Rentang nilai IPM dan P0 pada kedua cluster saling tumpang tindih, sehingga batas antarcluster tidak mutlak.
4. Calon outlier pada PDRB per kapita tidak dihapus. Pengaruhnya dikurangi dengan transformasi logaritmik, namun rata-rata PDRB per kapita pada Cluster 0 tetap dipengaruhi nilai yang sangat tinggi.
5. Analisis hanya memakai empat indikator dan satu tahun (2024), sehingga tidak mencakup aspek lain seperti kesenjangan pendapatan, infrastruktur, atau perubahan dari waktu ke waktu.
6. Data bersumber dari tabel BPS tingkat provinsi. Konsistensi periode pengukuran (misalnya P0 dan TPT) dan definisi metode antarprovinsi perlu diverifikasi pada sumber resmi.
7. PDRB per kapita yang digunakan adalah atas dasar harga berlaku (ADHB), sehingga nilainya mencerminkan harga tahun berjalan dan tidak disesuaikan dengan inflasi.
"""
        )


# ============================================================
# 10. FOOTER
# ============================================================

st.caption("Final Project Data Mining | K-Means Clustering | Sumber data: Badan Pusat Statistik (BPS), 2024")