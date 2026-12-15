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
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
.stApp,.stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]){font-family:'Poppins',sans-serif!important}
.stApp{background:#FAF7F2}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.6rem;max-width:1240px}
[data-testid="stMainBlockContainer"] hr{border:none;margin:.4rem 0}
h1,h2,h3,.hd{color:#1F1B16}
h3{font-size:1.25rem!important;font-weight:600!important}
[data-testid="stSidebar"]{border-right:1px solid #E7DED3}
.brand{font-weight:700;font-size:1.1rem;color:#1F1B16;display:flex;align-items:center;margin:4px 0 22px}
.logo{display:inline-flex;width:32px;height:32px;border-radius:10px;background:linear-gradient(135deg,#E2622C,#B83A10);color:#fff;align-items:center;justify-content:center;margin-right:10px}
.lab{font-size:.58rem;letter-spacing:.18em;color:#A8998A;margin-left:6px;font-weight:500}
.side div{padding:11px 0;border-bottom:1px solid #E7DED3;font-size:.88rem;color:#4A4036;line-height:1.4}
.side div:last-child{border-bottom:none}
.side b{font-size:.74rem;color:#8A7B6C;text-transform:uppercase;letter-spacing:.06em;font-weight:600}
.hd{font-size:2.05rem;font-weight:600;letter-spacing:-.02em;margin:26px 0 4px;line-height:1.25}
.chips span{background:#F6EFE6;border-radius:999px;padding:4px 12px;margin:0 6px 8px 0;display:inline-block;font-size:.8rem;color:#4A4036}
.chips b{color:#1F1B16}
[class*="st-key-kartu_"] .stTabs [data-baseweb="tab-panel"]{border:none;padding:0;margin-top:8px}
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
        font=dict(family="Poppins, sans-serif", color="#4A4036"),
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

    # ---- bahan ----
    c0, c1 = profil_cluster.loc[0], profil_cluster.loc[1]
    m0, m1 = median_cluster.loc[0], median_cluster.loc[1]

    def jml(j, k):
        return int(komposisi_jenis.loc[j, k]) if j in komposisi_jenis.index else 0

    kota0, kota1, kab0, kab1 = jml("Kota", 0), jml("Kota", 1), jml("Kabupaten", 0), jml("Kabupaten", 1)
    sc = pd.DataFrame(X_scaled, columns=FITUR)
    sc["Cluster"] = "Cluster " + df_hasil["Cluster"].astype(str).values
    zprof = sc.groupby("Cluster")[FITUR].mean()
    ev = hitung_evaluasi_k(X_scaled)
    sil = ev.loc[ev["K"] == 2, "Silhouette"].iloc[0]
    kdb = int(ev.loc[ev["Davies-Bouldin"].idxmin(), "K"])
    if not (c0["IPM"] > c1["IPM"] and c0["P0"] < c1["P0"] and c0["PDRB_Kapita"] > c1["PDRB_Kapita"]):
        st.warning("Pola cluster berbeda dari yang diasumsikan pada teks ringkasan. Periksa kembali hasil clustering.")

    # ---- ringkasan dua cluster ----
    def kartu_ringkas(kol, no, c, m, n_wil, p, tag):
        with kol.container(key=f"kartu_cl{no}"):
            judul_kartu(f"Cluster {no} · {n_wil} wilayah ({p:.2f}%)", tag)
            st.markdown(
                f'<div class="chips"><span>IPM <b>{c["IPM"]:.2f}</b></span><span>P0 <b>{c["P0"]:.2f}%</b></span>'
                f'<span>TPT <b>{c["TPT"]:.2f}%</b></span><span>PDRB median <b>{m["PDRB_Kapita"]:,.0f}</b></span></div>',
                unsafe_allow_html=True)

    r1, r2 = st.columns(2)
    kartu_ringkas(r1, 0, c0, m0, jumlah[0], persen[0],
                  f"IPM dan PDRB tinggi, P0 rendah, TPT lebih tinggi · dominan kota ({kota0} dari {jumlah[0]})")
    kartu_ringkas(r2, 1, c1, m1, jumlah[1], persen[1],
                  f"IPM dan PDRB lebih rendah, P0 tinggi, TPT lebih rendah · dominan kabupaten ({kab1} dari {jumlah[1]})")
    st.write("")

    # ---- baris grafik 1: profil & sebaran ----
    g1, g2 = st.columns(2)
    with g1.container(key="kartu_radar"):
        judul_kartu("Profil Cluster", "Rata-rata terstandardisasi: di atas 0 berarti di atas rata-rata seluruh wilayah")
        zp = zprof.reset_index().melt(id_vars="Cluster", var_name="Indikator", value_name="z")
        fig = px.line_polar(zp, r="z", theta="Indikator", color="Cluster", line_close=True,
                            color_discrete_map=WARNA)
        fig.update_traces(fill="toself", opacity=0.55)
        st.plotly_chart(tata(fig, 340), width="stretch")
    with g2.container(key="kartu_sebaran_ind"):
        judul_kartu("Sebaran Indikator per Cluster", "Kotak yang saling bertumpuk berarti batas cluster tidak mutlak")
        pilih = st.selectbox("Indikator", FITUR, key="dash_ind", label_visibility="collapsed")
        fig = px.box(df_lbl, x="Cluster", y=pilih, color="Cluster", color_discrete_map=WARNA,
                     points="all", hover_name="Kabupaten/Kota")
        fig.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(tata(fig, 290), width="stretch")
    st.write("")

    # ---- baris grafik 2: scatter & jenis ----
    h1, h2 = st.columns([3, 2])
    with h1.container(key="kartu_scatter"):
        judul_kartu("IPM dan Persentase Penduduk Miskin", "Setiap titik adalah satu wilayah; arahkan kursor untuk melihat namanya")
        fig = px.scatter(df_lbl, x="IPM", y="P0", color="Cluster", color_discrete_map=WARNA,
                         hover_name="Kabupaten/Kota", hover_data=["Provinsi", "TPT", "PDRB_Kapita"])
        fig.update_traces(marker=dict(size=10, opacity=0.85, line=dict(width=1, color="white")))
        fig.update_yaxes(title_text="P0 (%)")
        st.plotly_chart(tata(fig, 340), width="stretch")
    with h2.container(key="kartu_jenis"):
        judul_kartu("Komposisi Jenis Wilayah", f"{kota0} dari {kota0 + kota1} kota berada di Cluster 0")
        dj = df_lbl.groupby(["Cluster", "Jenis"]).size().reset_index(name="Jumlah")
        fig = px.bar(dj, x="Cluster", y="Jumlah", color="Jenis", barmode="stack", text="Jumlah",
                     color_discrete_map={"Kabupaten": "#D6C7B5", "Kota": "#4A4036"})
        fig.update_layout(xaxis_title=None)
        st.plotly_chart(tata(fig, 340), width="stretch")
    st.write("")

    # ---- baris grafik 3: provinsi & peringkat ----
    p1, p2 = st.columns(2)
    with p1.container(key="kartu_sebaran"):
        pmax = distribusi_provinsi_persen[1].idxmax()
        judul_kartu("Sebaran Cluster per Provinsi",
                    f"Hanya DKI Jakarta yang seluruhnya Cluster 0 · Cluster 1 terbanyak: {pmax} ({distribusi_provinsi_persen.loc[pmax, 1]:.1f}%)")
        pp = distribusi_provinsi_persen.reset_index().melt(id_vars="Provinsi", var_name="Cluster", value_name="Persen")
        pp["Cluster"] = "Cluster " + pp["Cluster"].astype(str)
        fig = px.bar(pp, x="Persen", y="Provinsi", color="Cluster", orientation="h", barmode="stack",
                     color_discrete_map=WARNA, labels={"Persen": "Persentase wilayah (%)"})
        st.plotly_chart(tata(fig, 340), width="stretch")
    with p2.container(key="kartu_peringkat"):
        judul_kartu("Peringkat Wilayah", "Warna batang menunjukkan cluster")

        def topn(kol, besar):
            d = df_lbl.nlargest(10, kol) if besar else df_lbl.nsmallest(10, kol)
            f = px.bar(d, x=kol, y="Kabupaten/Kota", orientation="h", color="Cluster",
                       color_discrete_map=WARNA, hover_data=["Provinsi"])
            f.update_yaxes(categoryorder="total ascending" if besar else "total descending", title_text=None)
            f.update_layout(showlegend=False)
            return tata(f, 300)

        t1, t2, t3, t4 = st.tabs(["IPM tertinggi", "IPM terendah", "P0 tertinggi", "PDRB tertinggi"])
        with t1:
            st.plotly_chart(topn("IPM", True), width="stretch")
        with t2:
            st.plotly_chart(topn("IPM", False), width="stretch")
        with t3:
            st.plotly_chart(topn("P0", True), width="stretch")
        with t4:
            st.plotly_chart(topn("PDRB_Kapita", True), width="stretch")
    st.write("")

    # ---- implikasi & keterbatasan (singkat) ----
    i1, i2 = st.columns(2)
    with i1.container(key="kartu_implikasi"):
        judul_kartu("Implikasi")
        st.markdown(
            """
- Kondisi sosial ekonomi di Pulau Jawa tidak seragam: ada dua kelompok dengan profil berbeda.
- Cocok sebagai gambaran awal membandingkan wilayah dan menentukan prioritas kajian, bukan penentu kebijakan.
- Rata-rata provinsi dapat menyembunyikan variasi antarwilayah.
- TPT perlu dibaca hati-hati karena tidak menggambarkan kualitas pekerjaan.
""")
    with i2.container(key="kartu_batas"):
        judul_kartu("Keterbatasan")
        st.markdown(
            f"""
- Hasil bukan sebab-akibat, dan Cluster 0 atau 1 bukan kategori resmi maju atau tertinggal.
- Struktur cluster lemah hingga sedang (Silhouette {sil:.3f}); K=2 tidak dipilih dari semua metrik (Davies-Bouldin terendah di K={kdb}).
- Hanya empat indikator pada tahun 2024; outlier PDRB tidak dihapus.
""")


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



# ============================================================
# 10. FOOTER
# ============================================================

st.caption("Final Project Data Mining | K-Means Clustering | Sumber data: Badan Pusat Statistik (BPS), 2024")