import pandas as pd
import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime
from sklearn.metrics import silhouette_score
import plotly.express as px
import warnings

warnings.filterwarnings('ignore')

# --- Konfigurasi Halaman Streamlit ---
st.set_page_config(layout="wide", page_title="Segmentasi Pelanggan E-Commerce Indonesia (RFM)")
FILE_PATH = 'repeatbuyer_ecommerce_indo.csv'

# --- 1. Fungsi Preprocessing, RFM, dan Data Cleaning ---
# Diperbarui untuk mengembalikan scaler dan model KMeans default
@st.cache_data
def load_and_preprocess_data(file_path, n_clusters=4):
    st.info("Memulai pembersihan data dan pembentukan fitur RFM...")
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        return None, None, None, None, None, "File CSV tidak ditemukan. Pastikan 'repeatbuyer_ecommerce_indo.csv' ada di folder yang sama."
    except Exception as e:
        return None, None, None, None, None, f"Gagal memuat CSV: {e}"

    # 1. Cleaning & Type Conversion
    df.rename(columns={
        'Trx_Date': 'InvoiceDate', 
        'Cust_ID': 'CustomerID', 
        'Amount': 'Monetary', 
        'AREA': 'Country'
    }, inplace=True)
    
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], errors='coerce')
    
    df.dropna(subset=['CustomerID', 'InvoiceDate', 'Monetary'], inplace=True)
    
    df = df[df['Monetary'] > 0]
    
    df_clean = df.copy() 

    # 2. Hitung RFM
    snapshot_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

    rfm = df_clean.groupby('CustomerID').agg(
        Recency=('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
        Frequency=('CustomerID', 'size'), 
        Monetary=('Monetary', 'sum')
    ).reset_index()

    # 3. Scaling Data (penting untuk menyimpan Scaler)
    rfm_data = rfm[['Recency', 'Frequency', 'Monetary']]
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_data)

    # 4. Melatih Model K-Means (dengan K default)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    kmeans.fit(rfm_scaled)
    
    rfm['Cluster'] = kmeans.labels_
    
    st.success(f"Data berhasil diproses. Ditemukan {len(rfm)} pelanggan unik.")
    return rfm, rfm_scaled, df_clean, scaler, kmeans, None

# --- FUNGSI BARU: Prediksi Klaster Pelanggan Baru ---
def predict_cluster(recency, frequency, monetary, scaler, kmeans_model):
    # Buat DataFrame dari input tunggal
    new_data = pd.DataFrame([[recency, frequency, monetary]], 
                            columns=['Recency', 'Frequency', 'Monetary'])
    
    # Normalisasi menggunakan Scaler yang sudah dilatih
    new_data_scaled = scaler.transform(new_data)
    
    # Prediksi Klaster
    predicted_cluster = kmeans_model.predict(new_data_scaled)[0]
    return predicted_cluster

# --- 2. Fungsi Menghitung K Optimal (Elbow Method) ---
@st.cache_data
def calculate_optimal_k(data, max_k=10):
    sse = {} 
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto') 
        kmeans.fit(data)
        sse[k] = kmeans.inertia_
    return sse

# --- 3. Fungsi Implementasi K-Means & Profiling (Diperbarui untuk mengembalikan model) ---
@st.cache_data
def run_kmeans(rfm_df, rfm_scaled_data, n_clusters):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    kmeans.fit(rfm_scaled_data)

    rfm_df['Cluster'] = kmeans.labels_
    cluster_profile = rfm_df.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().reset_index()
    try:
        silhouette = silhouette_score(rfm_scaled_data, kmeans.labels_)
    except:
        silhouette = 0.0 

    return rfm_df, cluster_profile, silhouette, kmeans # Mengembalikan model kmeans

# --- 4. Fungsi Interpretasi Otomatis (Penamaan Segmen) ---
def interpret_clusters(cluster_profile):
    avg_recency = cluster_profile['Recency'].mean()
    avg_frequency = cluster_profile['Frequency'].mean()
    avg_monetary = cluster_profile['Monetary'].mean()

    segment_names = []
    for index, row in cluster_profile.iterrows():
        r_low = row['Recency'] < avg_recency
        f_high = row['Frequency'] > avg_frequency
        m_high = row['Monetary'] > avg_monetary

        if r_low and f_high and m_high: name = 'VIP / Pelanggan Setia 🔥'
        elif not r_low and not f_high and not m_high: name = 'Pelanggan Tidur / Berisiko Churn 😴'
        elif r_low and not f_high and not m_high: name = 'Pelanggan Baru / Sekali Beli ✨'
        elif r_low and f_high and not m_high: name = 'Pelanggan Sering tapi Hemat 🛒'
        elif not r_low and f_high and m_high: name = 'Pelanggan Setia Masa Lalu (Perlu Reaktivasi) ⌛'
        else: name = 'Pelanggan Lainnya'
        segment_names.append(name)

    cluster_profile['Nama Segmen'] = segment_names
    return cluster_profile

# --- 5. Fungsi Analisis Produk Paling Populer ---
def get_top_products_by_cluster(final_rfm_df, df_clean, top_n=3):
    if df_clean is None: return {}
    merged_df = pd.merge(df_clean, final_rfm_df[['CustomerID', 'Cluster']], on='CustomerID', how='inner')
    top_products = {}
    
    for cluster_id in sorted(merged_df['Cluster'].unique()):
        cluster_data = merged_df[merged_df['Cluster'] == cluster_id]
        product_counts = cluster_data['Product_Name'].value_counts().nlargest(top_n) 
        top_products[cluster_id] = product_counts
        
    return top_products

# --- 6. Fungsi Analisis Demografis (Usia & Gender) ---
def get_demographic_profile(final_rfm_df, df_clean):
    if df_clean is None: return None
    
    demo_df = df_clean.groupby('CustomerID').agg(
        Age=('Age', 'first'),
        Gender=('Gender', 'first')
    ).reset_index()
    
    merged_df = pd.merge(demo_df, final_rfm_df[['CustomerID', 'Cluster']], on='CustomerID', how='inner')
    
    age_profile = merged_df.groupby('Cluster')['Age'].mean().reset_index()
    age_profile.rename(columns={'Age': 'Avg_Age'}, inplace=True)
    
    gender_profile = merged_df.groupby(['Cluster', 'Gender']).size().reset_index(name='Customer_Count')
    total_per_cluster = gender_profile.groupby('Cluster')['Customer_Count'].sum()
    gender_profile['Percentage'] = gender_profile.apply(
        lambda row: (row['Customer_Count'] / total_per_cluster[row['Cluster']]) * 100, 
        axis=1
    )
    
    return age_profile, gender_profile

# --- 7. Fungsi Analisis Geografis (Country/AREA) ---
def get_geographic_profile(final_rfm_df, df_clean):
    if df_clean is None: return None
    
    geo_df = df_clean.groupby('CustomerID').agg(
        Country=('Country', 'first')
    ).reset_index()
    
    merged_df = pd.merge(geo_df, final_rfm_df[['CustomerID', 'Cluster']], on='CustomerID', how='inner')
    
    geo_profile = merged_df.groupby(['Cluster', 'Country']).size().reset_index(name='Customer_Count')
    total_per_cluster = geo_profile.groupby('Cluster')['Customer_Count'].sum()
    
    geo_profile['Percentage'] = geo_profile.apply(
        lambda row: (row['Customer_Count'] / total_per_cluster[row['Cluster']]) * 100, 
        axis=1
    )
    
    geo_profile = pd.merge(geo_profile, interpret_clusters(final_rfm_df.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean().reset_index())[['Cluster', 'Nama Segmen']], on='Cluster')

    return geo_profile

# -------------------------------------------------------------------
# --- 8. Streamlit App Utama ---
# -------------------------------------------------------------------

st.title("🇮🇩 Segmentasi Pelanggan E-Commerce Indonesia")
st.caption("Metodologi: RFM (Recency, Frequency, Monetary) + K-Means Clustering")

# Load dan Preprocessing Data (Sekarang mengembalikan scaler dan model)
# Hanya ambil scaler dari pemuatan awal
rfm_df_original, rfm_scaled_data_original, df_clean, scaler, _, error_msg = load_and_preprocess_data(FILE_PATH)

if rfm_df_original is None:
    st.error(error_msg)
    st.stop()
else:
    st.sidebar.success(f"Preprocessing Selesai.")

# Sidebar
st.sidebar.header("Pengaturan Analisis")
tab_select = st.sidebar.radio("Pilih Tampilan", ["Hasil Segmentasi & Strategi", "Analisis K Optimal", "Analisis Demografis", "Analisis Geografis"])
st.sidebar.markdown("---")

# --- Tab K Optimal ---

if tab_select == "Analisis K Optimal":
    st.header("1. Penentuan Jumlah Klaster (K) Optimal")
    st.info("Metode Elbow: Cari titik 'siku' pada grafik SSE.")
    
    sse = calculate_optimal_k(rfm_scaled_data_original)
    sse_df = pd.DataFrame(list(sse.items()), columns=['K', 'SSE'])
    
    st.dataframe(sse_df, use_container_width=True, hide_index=True)
    st.markdown("---")
    st.subheader("Visualisasi Elbow Method")
    fig_elbow = px.line(sse_df, x='K', y='SSE', title='Elbow Method (Sum of Squared Errors)', markers=True)
    st.plotly_chart(fig_elbow, use_container_width=True)


# --- Tab Hasil Segmentasi & Strategi ---

elif tab_select == "Hasil Segmentasi & Strategi":
    
    # Pengaturan K-Means
    n_clusters = st.sidebar.slider("Pilih Jumlah Klaster (K)", min_value=2, max_value=8, value=4, step=1)
    
    # Ulangi K-Means dengan K yang dipilih. Menerima model KMeans yang baru dilatih.
    final_df, cluster_profile, silhouette, kmeans_model_active = run_kmeans(rfm_df_original.copy(), rfm_scaled_data_original, n_clusters)
    cluster_profile_interpreted = interpret_clusters(cluster_profile)
    
    st.header(f"1. Profil Klaster RFM dan Strategi (K={n_clusters})")
    
    # --- PROFIL KLASTER (Full Width) ---
    st.subheader("Tabel Profil Klaster & Penamaan Segmen")
    st.info("Semua kolom klaster (Recency, Frequency, Monetary) ditampilkan dengan interpretasi segmen.")
    st.dataframe(
        cluster_profile_interpreted.style.format({
            'Recency': "{:.0f} hari",
            'Frequency': "{:.0f} transaksi",
            'Monetary': "Rp{:,.0f}".format
        }), 
        use_container_width=True
    )
    st.metric(label="Silhouette Score", value=f"{silhouette:.4f}", help="Nilai > 0.5 menunjukkan klasterisasi yang baik.")

    st.markdown("---")

    # --- ANALISIS PRODUK POPULER (Layout 2 kolom per baris) ---
    st.subheader("Analisis Produk Populer per Segmen")
    st.warning("Strategi: Gunakan wawasan ini untuk rekomendasi atau manajemen inventori.")
    
    top_products_by_cluster = get_top_products_by_cluster(final_df, df_clean)
    
    # Menggunakan loop untuk membagi tampilan menjadi baris 2 kolom (2x2 layout)
    for i in range(0, n_clusters, 2):
        # Buat 2 kolom untuk setiap baris
        col1, col2 = st.columns(2)
        
        # Klaster pertama (i)
        with col1:
            if i < n_clusters:
                nama_segmen = cluster_profile_interpreted.loc[i, 'Nama Segmen']
                st.markdown(f"**Segmen {i} ({nama_segmen.split(' / ')[0]})**")
                
                if i in top_products_by_cluster:
                    df_top = top_products_by_cluster[i].reset_index()
                    df_top.columns = ['Produk', 'Jumlah Penjualan']
                    st.dataframe(df_top, use_container_width=True, hide_index=True)
                else:
                    st.write("Tidak ada data produk yang ditemukan.")

        # Klaster kedua (i + 1)
        with col2:
            if i + 1 < n_clusters:
                j = i + 1
                nama_segmen = cluster_profile_interpreted.loc[j, 'Nama Segmen']
                st.markdown(f"**Segmen {j} ({nama_segmen.split(' / ')[0]})**")
                
                if j in top_products_by_cluster:
                    df_top = top_products_by_cluster[j].reset_index()
                    df_top.columns = ['Produk', 'Jumlah Penjualan']
                    st.dataframe(df_top, use_container_width=True, hide_index=True)
                else:
                    st.write("Tidak ada data produk yang ditemukan.")


    st.markdown("---")
    
    # VISUALISASI DAN KETERANGAN WARNA (Posisi sesuai permintaan)
    st.header(f"2. Visualisasi Sebaran Klaster (3D) dan Keterangan Warna")
    st.info("Warna pada grafik menunjukkan label Klaster (Segmen).")

    col_legend, col_vis = st.columns([1.5, 4])
    
    with col_legend:
        st.subheader("Makna Warna Klaster")
        legend_df = cluster_profile_interpreted[['Cluster', 'Nama Segmen']].copy()
        legend_df['Warna'] = legend_df['Cluster'].apply(lambda x: f'<span style="color:{px.colors.qualitative.Dark24[x % len(px.colors.qualitative.Dark24)]}; font-weight:bold;">█ Klaster {x}</span>')
        
        st.markdown(
            legend_df[['Warna', 'Nama Segmen']].to_html(escape=False, index=False), 
            unsafe_allow_html=True
        )

    with col_vis:
        fig_3d = px.scatter_3d(
            final_df, x='Recency', y='Frequency', z='Monetary', 
            color=final_df['Cluster'].astype(str),
            color_discrete_sequence=px.colors.qualitative.Dark24,
            title='Sebaran Klaster Pelanggan Berdasarkan RFM',
            labels={'Recency': 'Recency (Hari)', 'Frequency': 'Frequency (Transaksi)', 'Monetary': 'Monetary (Rp)'},
            height=700
        )
        fig_3d.update_traces(marker=dict(size=4))
        st.plotly_chart(fig_3d, use_container_width=True)

    st.markdown("---")

    # --- BAGIAN INPUT PREDIKSI KLASTER (Sesuai permintaan) ---
    st.header("3. Prediksi Segmen Pelanggan Baru")
    st.info("Masukkan data pelanggan baru (RFM) untuk memprediksi klaster segmen mereka.")

    # Ambil list AREA dan Gender unik dari data awal untuk dropdown
    # Gunakan .astype(str) untuk mencegah error jika ada NaN
    unique_areas = sorted(df_clean['Country'].dropna().astype(str).unique().tolist())
    unique_genders = sorted(df_clean['Gender'].dropna().astype(str).unique().tolist())

    # --- Formulir Input RFM (Wajib) ---
    st.subheader("Data Transaksi (RFM)")
    col_r, col_f, col_m = st.columns(3)
    with col_r:
        input_recency = st.number_input(
            "Recency (Hari sejak transaksi terakhir)", 
            min_value=0, value=30, step=1
        )
    with col_f:
        input_frequency = st.number_input(
            "Frequency (Total Jumlah Transaksi)", 
            min_value=1, value=5, step=1
        )
    with col_m:
        input_monetary = st.number_input(
            "Monetary (Total Rupiah Dibelanjakan)", 
            min_value=1000, value=500000, step=10000
        )
    
    st.markdown("---")

    # --- Formulir Input Demografi/Geografi (Opsional untuk Profiling) ---
    st.subheader("Data Demografi & Geografi")
    col_age, col_gender, col_area = st.columns(3)
    with col_age:
        input_age = st.number_input(
            "Usia (Tahun)", 
            min_value=1, value=30, max_value=100
        )
    with col_gender:
        input_gender = st.selectbox(
            "Jenis Kelamin", 
            options=unique_genders, index=0
        )
    with col_area:
        input_area = st.selectbox(
            "AREA / Kota", 
            options=unique_areas, index=0
        )


    # Tombol Prediksi
    if st.button("Prediksi Klaster Pelanggan"):
        # Cek apakah scaler dan model aktif tersedia
        if scaler and kmeans_model_active:
            
            # Prediksi Klaster menggunakan scaler global dan model aktif
            predicted_cluster_id = predict_cluster(
                input_recency, input_frequency, input_monetary, 
                scaler, kmeans_model_active
            )
            
            # Ambil Nama Segmen
            segmen_info = cluster_profile_interpreted[
                cluster_profile_interpreted['Cluster'] == predicted_cluster_id
            ].iloc[0]
            
            nama_segmen = segmen_info['Nama Segmen']
            
            # Tampilkan Hasil
            st.success(f"Prediksi Selesai!")
            st.markdown(f"### Pelanggan Ini Diprediksi Masuk ke: **Klaster {predicted_cluster_id} - {nama_segmen}**")
            
            # Tampilkan Profil Pelanggan yang Diprediksi
            st.subheader("Detail Pelanggan")
            col_pred1, col_pred2, col_pred3 = st.columns(3)
            col_pred1.metric("Recency", f"{input_recency} hari")
            col_pred2.metric("Frequency", f"{input_frequency} transaksi")
            col_pred3.metric("Monetary", f"Rp{input_monetary:,.0f}")

            st.subheader("Profil Demografi Tambahan")
            col_demo1, col_demo2, col_demo3 = st.columns(3)
            col_demo1.metric("Usia", f"{input_age} tahun")
            col_demo2.metric("Jenis Kelamin", input_gender)
            col_demo3.metric("AREA", input_area)

        else:
            st.error("Gagal memuat model atau scaler. Periksa kembali file data Anda.")


# --- Tab Analisis Demografis ---

elif tab_select == "Analisis Demografis":
    
    n_clusters = st.sidebar.slider("Pilih Jumlah Klaster (K)", min_value=2, max_value=8, value=4, step=1)
    
    final_df, cluster_profile, silhouette, _ = run_kmeans(rfm_df_original.copy(), rfm_scaled_data_original, n_clusters)
    cluster_profile_interpreted = interpret_clusters(cluster_profile)
    age_profile, gender_profile = get_demographic_profile(final_df, df_clean)
    
    st.header("1. Profil Demografis Segmen (Usia & Jenis Kelamin)")
    st.info("Menggunakan kolom **Age** dan **Gender** untuk memahami karakteristik non-transaksional dari setiap segmen.")
    
    col_age, col_gender = st.columns(2)
    
    # Analisis Usia
    with col_age:
        st.subheader("Rata-rata Usia per Segmen")
        age_merged = pd.merge(age_profile, cluster_profile_interpreted[['Cluster', 'Nama Segmen']], on='Cluster')
        st.dataframe(
            age_merged[['Nama Segmen', 'Avg_Age']].style.format({'Avg_Age': "{:.1f} tahun"}), 
            use_container_width=True, hide_index=True
        )
        fig_age = px.bar(age_merged, x='Nama Segmen', y='Avg_Age', 
                         title='Rata-Rata Usia Segmen', color='Avg_Age')
        st.plotly_chart(fig_age, use_container_width=True)
        st.warning("Strategi: Sesuaikan konten promosi dengan kelompok usia yang dominan.")
        
    # Analisis Gender
    with col_gender:
        st.subheader("Distribusi Jenis Kelamin per Segmen")
        gender_merged = pd.merge(gender_profile, cluster_profile_interpreted[['Cluster', 'Nama Segmen']], on='Cluster')
        
        # Tampilkan tabel persentase
        st.dataframe(
            gender_merged[['Nama Segmen', 'Gender', 'Percentage']].pivot(
                index='Nama Segmen', columns='Gender', values='Percentage'
            ).fillna(0).style.format("{:.1f}%"), 
            use_container_width=True
        )
        
        fig_gender = px.bar(gender_merged, x='Nama Segmen', y='Percentage', color='Gender',
                            title='Distribusi Gender Segmen', barmode='group')
        st.plotly_chart(fig_gender, use_container_width=True)


# --- Tab Analisis Geografis ---

elif tab_select == "Analisis Geografis":
    
    n_clusters = st.sidebar.slider("Pilih Jumlah Klaster (K)", min_value=2, max_value=8, value=4, step=1)
    
    final_df, cluster_profile, silhouette, _ = run_kmeans(rfm_df_original.copy(), rfm_scaled_data_original, n_clusters)
    
    st.header("1. Profil Geografis Segmen")
    st.info("Menggunakan kolom **AREA** (Country) untuk melihat konsentrasi segmen di berbagai wilayah.")
    
    geo_profile = get_geographic_profile(final_df, df_clean)
    
    # Mengelompokkan berdasarkan nama segmen untuk memvisualisasikan satu per satu
    for cluster_id in sorted(geo_profile['Cluster'].unique()):
        
        cluster_data = geo_profile[geo_profile['Cluster'] == cluster_id].sort_values('Percentage', ascending=False)
        
        nama_segmen = cluster_data['Nama Segmen'].iloc[0].split(' / ')[0]
        
        st.markdown(f"#### Segmen {cluster_id}: {nama_segmen}")
        
        col_tabel, col_grafik = st.columns([1, 2])
        
        with col_tabel:
            st.markdown("##### Distribusi Wilayah")
            st.dataframe(
                cluster_data[['Country', 'Percentage']].style.format({'Percentage': "{:.1f}%"}), 
                hide_index=True, use_container_width=True
            )
            st.warning("Strategi: Fokuskan iklan digital dan stok barang di wilayah dengan persentase tertinggi.")
            
        with col_grafik:
            fig_geo = px.bar(
                cluster_data.head(10), x='Country', y='Percentage', 
                title=f'Top 10 Wilayah untuk Segmen {nama_segmen}',
                color='Percentage'
            )
            st.plotly_chart(fig_geo, use_container_width=True)
            
        st.markdown("---")