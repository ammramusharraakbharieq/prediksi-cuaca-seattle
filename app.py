import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. SETUP HALAMAN & LOAD FILE ---
st.set_page_config(page_title="Prediksi Cuaca Seattle", page_icon="🌦️")

@st.cache_resource
def load_assets():
    try:
        model = joblib.load('xgb_final_model.pkl')
        scaler = joblib.load('scaler.pkl')
        cols = joblib.load('feature_columns.pkl')
        # Load data historis untuk grafik
        df_history = pd.read_csv('seattle-weather.csv')
        df_history['date'] = pd.to_datetime(df_history['date'])
        return model, scaler, cols, df_history
    except Exception as e:
        return None, None, None, None

model, scaler, feature_columns, df_hist = load_assets()

# --- 2. JUDUL APLIKASI ---
st.title("🌦️ Prediksi Suhu Maksimum (Temp Max)")
st.markdown("Aplikasi ini memprediksi suhu maksimum dan **membandingkannya dengan data historis**.")

# Cek file
if model is None:
    st.error("⚠️ File pendukung hilang! Pastikan .pkl dan 'seattle-weather.csv' ada di folder.")
    st.stop()

# --- 3. SIDEBAR INPUT ---
st.sidebar.header("🔧 Input Parameter")

with st.sidebar.form("input_form"):
    # Input Tanggal
    input_date = st.date_input("Pilih Tanggal")
    
    st.subheader("Kondisi Alam")
    precip = st.number_input("Curah Hujan (mm)", 0.0, value=1.5)
    temp_min = st.number_input("Suhu Minimum (°C)", value=8.0)
    wind = st.number_input("Kecepatan Angin", 0.0, value=3.5)
    
    st.subheader("Fitur Lag")
    temp_lag = st.number_input("Suhu Max KEMARIN (°C)", value=12.0)
    
    st.subheader("Kondisi Langit")
    weather = st.selectbox("Cuaca", ["Drizzle", "Fog", "Rain", "Snow", "Sun"])
    
    submit = st.form_submit_button("🚀 Analisis & Prediksi")

# --- 4. PROSES PREDIKSI & GRAFIK ---
if submit:
    # A. PREPROCESSING INPUT
    day_of_year = pd.to_datetime(input_date).dayofyear
    day_sin = np.sin(2 * np.pi * day_of_year / 365.25)
    day_cos = np.cos(2 * np.pi * day_of_year / 365.25)
    
    # One Hot Encoding
    w_fog, w_rain, w_snow, w_sun = 0, 0, 0, 0
    if "Fog" in weather: w_fog = 1
    elif "Rain" in weather: w_rain = 1
    elif "Snow" in weather: w_snow = 1
    elif "Sun" in weather: w_sun = 1
    
    # Susun DataFrame
    input_dict = {
        'precipitation': precip, 'temp_min': temp_min, 'wind': wind,
        'day_sin': day_sin, 'day_cos': day_cos,
        'weather_fog': w_fog, 'weather_rain': w_rain, 
        'weather_snow': w_snow, 'weather_sun': w_sun,
        'temp_max_lag1': temp_lag
    }
    
    df_input = pd.DataFrame([input_dict])
    df_input = df_input[feature_columns] # Urutkan kolom
    
    # Scaling & Prediksi
    X_scaled = scaler.transform(df_input)
    prediksi = model.predict(X_scaled)[0]
    
    # --- B. TAMPILKAN HASIL PREDIKSI ---
    st.divider()
    col_hasil1, col_hasil2 = st.columns([1, 2])
    
    with col_hasil1:
        st.success("### Hasil Prediksi")
        st.metric(label="Suhu Maksimum", value=f"{prediksi:.2f} °C")
        
        if prediksi > 25:
            st.warning("🔥 Cuaca Panas")
        elif prediksi < 10:
            st.info("❄️ Cuaca Dingin")
        else:
            st.success("☁️ Cuaca Sejuk")

    # --- C. MEMBUAT GRAFIK (VISUALISASI) ---
    with col_hasil2:
        st.write("### 📊 Analisis Grafik")
        
        # 1. Ambil data historis bulan yang sama
        bulan_pilihan = pd.to_datetime(input_date).month
        nama_bulan = pd.to_datetime(input_date).strftime("%B")
        
        # Filter data CSV: Ambil semua tanggal di bulan tersebut dari tahun-tahun lalu
        data_bulan_ini = df_hist[df_hist['date'].dt.month == bulan_pilihan]
        rata_rata_historis = data_bulan_ini['temp_max'].mean()
        max_historis = data_bulan_ini['temp_max'].max()
        min_historis = data_bulan_ini['temp_max'].min()

        # 2. Plotting menggunakan Matplotlib
        fig, ax = plt.subplots(figsize=(6, 4))
        
        # Data untuk grafik
        kategori = ['Min Record', 'Rata-rata Historis', 'PREDIKSI KAMU', 'Max Record']
        nilai = [min_historis, rata_rata_historis, prediksi, max_historis]
        warna = ['gray', 'lightblue', 'red', 'gray'] # Merah untuk prediksi agar menonjol
        
        # Gambar Bar Chart
        bars = ax.bar(kategori, nilai, color=warna)
        
        # Hiasan Grafik
        ax.set_title(f"Posisi Prediksi di Bulan {nama_bulan}", fontsize=12, fontweight='bold')
        ax.set_ylabel("Suhu (°C)")
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Tambahkan label angka di atas batang
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{height:.1f}°C', ha='center', va='bottom', fontsize=10)

        # Tampilkan di Streamlit
        st.pyplot(fig)
        
    # Penjelasan Grafik untuk Dosen
    st.caption(f"""
    **Penjelasan Grafik:** Batang **MERAH** adalah hasil prediksi model untuk tanggal yang kamu pilih.
    Batang **BIRU** adalah rata-rata suhu bulan {nama_bulan} dari data masa lalu.
    Ini menunjukkan apakah prediksi hari ini lebih panas atau lebih dingin dari biasanya.
    """)