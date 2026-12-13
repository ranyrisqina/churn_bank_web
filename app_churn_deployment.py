import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import joblib
import os

# ==========================================
# 1. KONFIGURASI HALAMAN & CUSTOM CSS
# ==========================================
st.set_page_config(
    page_title="BankGuard AI — Churn Early Warning System",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #CBD5E1;
        margin-top: 0.45rem;
        margin-bottom: 0;
    }
    .ui-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .section-label {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #1E40AF;
        margin-bottom: 0.75rem;
        border-bottom: 2px solid #EFF6FF;
        padding-bottom: 0.4rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
    }
    .kpi-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .sop-box {
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-top: 0.85rem;
        line-height: 1.55;
        font-size: 0.92rem;
    }
    .sop-red {
        background-color: #FEF2F2;
        border-left: 5px solid #DC2626;
        color: #7F1D1D;
    }
    .sop-yellow {
        background-color: #FFFBEB;
        border-left: 5px solid #D97706;
        color: #78350F;
    }
    .sop-green {
        background-color: #ECFDF5;
        border-left: 5px solid #059669;
        color: #064E3B;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EFF6FF !important;
        color: #1D4ED8 !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. LOAD ARTEFAK & PREPROCESSING PIPELINE
# ==========================================
@st.cache_resource
def load_artifacts():
    model = joblib.load('lgb_calibrated.joblib')
    imputer = joblib.load('imputer.joblib')
    scaler = joblib.load('scaler.joblib')
    eval_summary = joblib.load('eval_summary.joblib') if os.path.exists('eval_summary.joblib') else None
    return model, imputer, scaler, eval_summary

def compute_engineered_features(df_raw):
    df_feat = df_raw.copy()
    df_feat['BalanceToSalaryRatio'] = df_feat['Balance'] / (df_feat['EstimatedSalary'] + 1e-9)
    df_feat['BalanceToProductRatio'] = df_feat['Balance'] / (df_feat['NumOfProducts'] + 1e-9)
    df_feat['TenureToAge'] = df_feat['Tenure'] / (df_feat['Age'] + 1e-9)
    return df_feat

def preprocess_input(df_raw, imputer, scaler):
    df_proc = df_raw.copy()
    drop_cols = [c for c in ['RowNumber', 'CustomerId', 'Surname', 'Exited'] if c in df_proc.columns]
    if drop_cols:
        df_proc = df_proc.drop(columns=drop_cols)

    df_proc = compute_engineered_features(df_proc)

    # Custom Encoding (kompatibel pandas 2.x & 3.x)
    if not pd.api.types.is_numeric_dtype(df_proc['Gender']):
        df_proc['Gender'] = df_proc['Gender'].map({'Male': 1, 'Female': 0})
    if not pd.api.types.is_numeric_dtype(df_proc['Geography']):
        df_proc['Geography'] = df_proc['Geography'].map({'Spain': 0, 'France': 1, 'Germany': 2})

    df_proc['HasCrCard'] = df_proc['HasCrCard'].replace(0, -1)
    df_proc['IsActiveMember'] = df_proc['IsActiveMember'].replace(0, -1)

    expected_cols = list(getattr(imputer, 'feature_names_in_', [
        'CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance',
        'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
        'BalanceToSalaryRatio', 'BalanceToProductRatio', 'TenureToAge'
    ]))
    df_proc = df_proc[expected_cols].astype(float)

    # Imputasi aman lintas versi scikit-learn
    if hasattr(imputer, 'statistics_'):
        fill_map = dict(zip(expected_cols, imputer.statistics_))
        df_imp = df_proc.fillna(fill_map)
    else:
        df_imp = pd.DataFrame(imputer.transform(df_proc), columns=expected_cols)

    # MinMax Scaling aman lintas versi scikit-learn
    try:
        df_scaled = pd.DataFrame(scaler.transform(df_imp), columns=expected_cols)
    except AttributeError:
        scaled_vals = df_imp.to_numpy(dtype=float) * scaler.scale_ + scaler.min_
        df_scaled = pd.DataFrame(scaled_vals, columns=expected_cols)

    return df_scaled

def predict_churn_proba(model, X_ready):
    try:
        return model.predict_proba(X_ready)[:, 1]
    except AttributeError:
        probs_folds = []
        for cal_clf in model.calibrated_classifiers_:
            base_est = getattr(cal_clf, 'estimator', getattr(cal_clf, 'base_estimator', None))
            uncal_p = base_est.predict_proba(X_ready)[:, 1]
            cal_p = cal_clf.calibrators[0].predict(uncal_p)
            probs_folds.append(cal_p)
        return np.mean(probs_folds, axis=0)

try:
    model, imputer, scaler, eval_summary = load_artifacts()
except Exception as e:
    st.error(f"Gagal memuat artefak model: {e}. Pastikan semua file .joblib ada di folder yang sama.")
    st.stop()

# ==========================================
# 3. SIDEBAR: PRESET PROFIL & INFO MODEL
# ==========================================
with st.sidebar:
    st.markdown("### 🏦 BankGuard AI")
    st.caption("Sistem Peringatan Dini Retensi Nasabah")
    st.divider()

    st.markdown("**Simulasi Cepat (Preset Profil):**")
    preset_choice = st.radio(
        "Pilih skenario uji untuk Tab 1:",
        options=[
            "🔴 Risiko Tinggi (Zona Merah)",
            "🟡 Risiko Menengah (Zona Kuning)",
            "🟢 Nasabah Loyal (Zona Hijau)"
        ],
        index=0
    )

    if "Zona Merah" in preset_choice:
        preset = dict(score=610, geo="Germany", gender="Female", age=48, tenure=3,
                      balance=125000.0, products=1, salary=80000.0, card="Ya", active="Tidak")
    elif "Zona Kuning" in preset_choice:
        preset = dict(score=650, geo="Spain", gender="Male", age=42, tenure=4,
                      balance=95000.0, products=1, salary=90000.0, card="Ya", active="Ya")
    else:
        preset = dict(score=740, geo="France", gender="Male", age=31, tenure=7,
                      balance=65000.0, products=2, salary=110000.0, card="Ya", active="Ya")

    st.divider()
    st.markdown("**Spesifikasi Pipeline ML:**")
    st.markdown(
        "- **Algoritma:** LightGBM Classifier\n"
        "- **Kalibrasi:** Isotonic Regression\n"
        "- **Balancing:** SMOTETomek (Train Only)\n"
        "- **Total Fitur:** 13 (10 Asli + 3 Rasio)\n"
        "- **Decision Threshold:** `50.0%`"
    )

# ==========================================
# 4. HERO HEADER BANNER
# ==========================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">CRISP-DM FASE 6 • DEPLOYMENT &amp; RETENTION ANALYTICS</div>
    <h1 class="hero-title">Sistem Peringatan Dini Churn Nasabah Bank</h1>
    <p class="hero-subtitle">Prediksi Probabilitas Berbasis LightGBM Terkalibrasi (Isotonic Regression) untuk Prioritas Intervensi Retensi Nasabah</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🎯 Testing Prediksi Individu (Real-Time)",
    "📂 Batch Testing via Upload CSV",
    "📊 Ringkasan Evaluasi & Kalibrasi Model"
])

# ==========================================
# TAB 1: PREDIKSI INDIVIDU (REAL-TIME)
# ==========================================
with tab1:
    col_form, col_result = st.columns([1.2, 1], gap="large")

    with col_form:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">1. Profil Demografi &amp; Skor Kredit</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            credit_score = st.number_input("Credit Score (300–850)", min_value=300, max_value=850, value=preset["score"])
            geo_opts = ["France", "Spain", "Germany"]
            geography = st.selectbox("Negara (Geography)", options=geo_opts, index=geo_opts.index(preset["geo"]))
            gen_opts = ["Female", "Male"]
            gender = st.selectbox("Jenis Kelamin (Gender)", options=gen_opts, index=gen_opts.index(preset["gender"]))
        with c2:
            age = st.number_input("Usia Nasabah (Age)", min_value=18, max_value=100, value=preset["age"])
            tenure = st.slider("Lama Menjadi Nasabah / Tenure (Tahun)", min_value=0, max_value=10, value=preset["tenure"])

        st.markdown('<div class="section-label" style="margin-top:1rem;">2. Portofolio Saldo &amp; Keaktifan Rekening</div>', unsafe_allow_html=True)
        c3, c4 = st.columns(2)
        with c3:
            balance = st.number_input("Saldo Rekening (Balance)", min_value=0.0, value=preset["balance"], step=1000.0)
            prod_opts = [1, 2, 3, 4]
            num_of_products = st.selectbox("Jumlah Produk Bank (NumOfProducts)", options=prod_opts, index=prod_opts.index(preset["products"]))
            estimated_salary = st.number_input("Estimasi Gaji Tahunan (EstimatedSalary)", min_value=0.0, value=preset["salary"], step=1000.0)
        with c4:
            yn_opts = ["Ya", "Tidak"]
            has_cr_card = st.selectbox("Memiliki Kartu Kredit? (HasCrCard)", options=yn_opts, index=yn_opts.index(preset["card"]))
            is_active_member = st.selectbox("Anggota Aktif? (IsActiveMember)", options=yn_opts, index=yn_opts.index(preset["active"]))

        bal_sal_ratio = balance / (estimated_salary + 1e-9)
        bal_prod_ratio = balance / (num_of_products + 1e-9)
        ten_age_ratio = tenure / (age + 1e-9)

        st.markdown('<div class="section-label" style="margin-top:1rem;">3. Fitur Rasio Turunan (Otomatis Dihitung Sistem)</div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        r1.metric("Balance / Salary", f"{bal_sal_ratio:.2f}x")
        r2.metric("Balance / Product", f"{bal_prod_ratio:,.0f}")
        r3.metric("Tenure / Age", f"{ten_age_ratio:.3f}")

        st.write("")
        run_pred = st.button("🚀 Jalankan Analisis & Prediksi Risiko Churn", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_result:
        st.markdown('<div class="ui-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">Hasil Inferensi &amp; Rekomendasi Retensi</div>', unsafe_allow_html=True)

        df_input = pd.DataFrame([{
            'CreditScore': credit_score,
            'Geography': geography,
            'Gender': gender,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_of_products,
            'HasCrCard': 1 if has_cr_card == "Ya" else 0,
            'IsActiveMember': 1 if is_active_member == "Ya" else 0,
            'EstimatedSalary': estimated_salary
        }])

        X_ready = preprocess_input(df_input, imputer, scaler)
        prob = float(predict_churn_proba(model, X_ready)[0])
        pred = int(prob >= 0.5)
        prob_pct = prob * 100

        if prob > 0.7:
            bar_color = "#DC2626"
            badge_bg = "#FEE2E2"
            badge_txt = "#991B1B"
            status_label = "BERISIKO CHURN TINGGI (Exited = 1)"
            zone_name = "ZONA MERAH"
        elif prob >= 0.5:
            bar_color = "#D97706"
            badge_bg = "#FEF3C7"
            badge_txt = "#92400E"
            status_label = "BERISIKO CHURN MENENGAH (Exited = 1)"
            zone_name = "ZONA KUNING"
        elif prob > 0.4:
            bar_color = "#F59E0B"
            badge_bg = "#FEF3C7"
            badge_txt = "#92400E"
            status_label = "WASPADA / BORDERLINE (Exited = 0)"
            zone_name = "ZONA KUNING"
        else:
            bar_color = "#059669"
            badge_bg = "#D1FAE5"
            badge_txt = "#065F46"
            status_label = "NASABAH BERTAHAN (Exited = 0)"
            zone_name = "ZONA HIJAU"

        st.markdown(f"""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:12px; padding:1.25rem; text-align:center;">
            <span style="background:{badge_bg}; color:{badge_txt}; padding:0.3rem 0.85rem; border-radius:999px; font-size:0.8rem; font-weight:700;">
                {zone_name} • {status_label}
            </span>
            <div style="font-size:3rem; font-weight:800; color:{bar_color}; margin:0.6rem 0 0.2rem 0; line-height:1;">
                {prob_pct:.2f}%
            </div>
            <div style="font-size:0.85rem; color:#64748B; margin-bottom:1rem;">
                Probabilitas Churn Terkalibrasi (Batas Keputusan: 50.0%)
            </div>
            <div style="background:#E2E8F0; border-radius:999px; height:14px; width:100%; overflow:hidden; position:relative;">
                <div style="background:{bar_color}; width:{min(prob_pct, 100):.1f}%; height:100%; border-radius:999px; transition:width 0.4s ease;"></div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#64748B; margin-top:0.35rem;">
                <span>0% (Aman)</span>
                <span>40% (Waspada)</span>
                <span>70% (Kritis)</span>
                <span>100%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if prob > 0.7:
            st.markdown("""
            <div class="sop-box sop-red">
                <strong>🚨 SOP Intervensi Prioritas Tinggi (≤ 2x24 Jam)</strong>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                    <li>Jadwalkan panggilan personal oleh <em>Relationship Manager</em> Senior.</li>
                    <li>Tawarkan pembebasan biaya administrasi atau suku bunga simpanan khusus.</li>
                    <li>Audit keluhan transaksi dan tawarkan <em>bundling</em> produk kedua.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        elif prob > 0.4:
            st.markdown("""
            <div class="sop-box sop-yellow">
                <strong>⚠️ SOP Intervensi Preventif (≤ 5 Hari Kerja)</strong>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                    <li>Kirimkan survei kepuasan layanan digital &amp; penawaran <em>cashback</em>.</li>
                    <li>Aktifkan program <em>loyalty points</em> untuk meningkatkan frekuensi transaksi.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="sop-box sop-green">
                <strong>✅ SOP Pemeliharaan Reguler (Risiko Rendah)</strong>
                <ul style="margin:0.4rem 0 0 1.1rem; padding:0;">
                    <li>Pertahankan kualitas layanan perbankan standar dan notifikasi promo berkala.</li>
                    <li>Tawarkan produk investasi ringan saat saldo mengalami kenaikan.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("🔍 Inspeksi Payload Data (10 Fitur Asli + 3 Rasio)"):
            st.dataframe(compute_engineered_features(df_input), use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# TAB 2: PREDIKSI BATCH (UPLOAD CSV)
# ==========================================
with tab2:
    st.markdown('<div class="ui-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Pengujian Massal (Batch Scoring) Data Nasabah</div>', unsafe_allow_html=True)

    col_up, col_sample = st.columns([2.2, 1])
    with col_up:
        uploaded_file = st.file_uploader("Unggah file CSV nasabah (format kolom Churn_Modelling.csv)", type=["csv"])
    with col_sample:
        st.write("")
        st.write("")
        use_sample = st.checkbox("Gunakan 15 Sampel Data Uji Bawaan", value=True)

    df_batch = None
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
    elif use_sample and os.path.exists('sample_nasabah_uji.csv'):
        df_batch = pd.read_csv('sample_nasabah_uji.csv')

    if df_batch is not None:
        try:
            X_batch_ready = preprocess_input(df_batch, imputer, scaler)
            probs_batch = predict_churn_proba(model, X_batch_ready)
            preds_batch = (probs_batch >= 0.5).astype(int)

            df_hasil = df_batch.copy()
            df_hasil['Probabilitas_Churn (%)'] = np.round(probs_batch * 100, 2)
            df_hasil['Prediksi_Status'] = np.where(preds_batch == 1, 'CHURN', 'BERTAHAN')
            df_hasil['Zona_Risiko'] = np.where(
                probs_batch > 0.7, '🔴 Zona Merah (>70%)',
                np.where(probs_batch > 0.4, '🟡 Zona Kuning (40–70%)', '🟢 Zona Hijau (<40%)')
            )

            total_n = len(df_hasil)
            churn_n = int((preds_batch == 1).sum())
            red_n = int((probs_batch > 0.7).sum())
            stay_n = int((preds_batch == 0).sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="kpi-card" style="border-left:4px solid #1E40AF;"><div class="kpi-title">TOTAL NASABAH DIUJI</div><div class="kpi-value">{total_n}</div><div class="kpi-sub">Baris data tervalidasi</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi-card" style="border-left:4px solid #DC2626;"><div class="kpi-title">TERDETEKSI CHURN</div><div class="kpi-value" style="color:#DC2626;">{churn_n}</div><div class="kpi-sub">{(churn_n/total_n*100):.1f}% dari populasi uji</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi-card" style="border-left:4px solid #D97706;"><div class="kpi-title">PRIORITAS ZONA MERAH</div><div class="kpi-value" style="color:#D97706;">{red_n}</div><div class="kpi-sub">Probabilitas &gt; 70%</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="kpi-card" style="border-left:4px solid #059669;"><div class="kpi-title">STATUS BERTAHAN</div><div class="kpi-value" style="color:#059669;">{stay_n}</div><div class="kpi-sub">{(stay_n/total_n*100):.1f}% dari populasi uji</div></div>', unsafe_allow_html=True)

            st.write("")
            c_chart, c_tbl = st.columns([1, 2.2], gap="large")

            with c_chart:
                st.markdown("**Distribusi Zona Risiko**")
                zone_counts = df_hasil['Zona_Risiko'].value_counts().reset_index()
                zone_counts.columns = ['Zona', 'Jumlah']
                bar_chart = alt.Chart(zone_counts).mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
                    x=alt.X('Jumlah:Q', title='Jumlah Nasabah'),
                    y=alt.Y('Zona:N', sort='-x', title=None),
                    color=alt.Color('Zona:N', scale=alt.Scale(
                        domain=['🔴 Zona Merah (>70%)', '🟡 Zona Kuning (40–70%)', '🟢 Zona Hijau (<40%)'],
                        range=['#DC2626', '#F59E0B', '#10B981']
                    ), legend=None),
                    tooltip=['Zona', 'Jumlah']
                ).properties(height=230)
                st.altair_chart(bar_chart, use_container_width=True)

            with c_tbl:
                st.markdown("**Daftar Prioritas Penanganan Nasabah (Diurutkan dari Risiko Tertinggi)**")
                df_sorted = df_hasil.sort_values(by='Probabilitas_Churn (%)', ascending=False)
                st.dataframe(
                    df_sorted,
                    use_container_width=True,
                    column_config={
                        "Probabilitas_Churn (%)": st.column_config.ProgressColumn(
                            "Probabilitas Churn (%)",
                            format="%.2f%%",
                            min_value=0,
                            max_value=100,
                        )
                    }
                )

            csv_out = df_sorted.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Unduh Laporan Hasil Prediksi Massal (.CSV)",
                data=csv_out,
                file_name="hasil_prediksi_churn_nasabah.csv",
                mime="text/csv",
                type="primary"
            )
        except Exception as e:
            st.error(f"Format kolom CSV tidak sesuai: {e}")
    else:
        st.warning("Silakan unggah file CSV atau centang opsi sampel data uji bawaan.")
    st.markdown('</div>', unsafe_allow_html=True)

# ==========================================
# TAB 3: RINGKASAN EVALUASI & KALIBRASI MODEL
# ==========================================
with tab3:
    if eval_summary is not None:
        df_eval = eval_summary['df_eval']
        cm = eval_summary['cm_lgb_cal']
        row_cal = df_eval[df_eval['Model'] == 'LGBM (Calibrated)'].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f'<div class="kpi-card" style="border-left:4px solid #1E40AF;"><div class="kpi-title">TEST ACCURACY</div><div class="kpi-value">{row_cal["Accuracy"]*100:.2f}%</div><div class="kpi-sub">Hold-Out Test Set (2.000 data)</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-card" style="border-left:4px solid #2563EB;"><div class="kpi-title">TEST F1-SCORE</div><div class="kpi-value">{row_cal["F1-Score"]:.4f}</div><div class="kpi-sub">Keseimbangan Precision &amp; Recall</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-card" style="border-left:4px solid #059669;"><div class="kpi-title">TEST ROC-AUC</div><div class="kpi-value">{row_cal["ROC-AUC"]:.4f}</div><div class="kpi-sub">Daya diskriminasi kelas</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="kpi-card" style="border-left:4px solid #7C3AED;"><div class="kpi-title">BRIER SCORE (KALIBRASI)</div><div class="kpi-value">{row_cal["Brier Score"]:.4f}</div><div class="kpi-sub">Mendekati 0 = semakin akurat</div></div>', unsafe_allow_html=True)

        st.write("")
        c_cm, c_comp = st.columns([1, 1.45], gap="large")

        with c_cm:
            st.markdown('<div class="ui-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Confusion Matrix — LGBM Terkalibrasi</div>', unsafe_allow_html=True)

            cm_records = [
                {"Aktual": "Bertahan (0)", "Prediksi": "Bertahan (0)", "Jumlah": int(cm[0][0]), "Label": f"TN: {int(cm[0][0])}"},
                {"Aktual": "Bertahan (0)", "Prediksi": "Churn (1)", "Jumlah": int(cm[0][1]), "Label": f"FP: {int(cm[0][1])}"},
                {"Aktual": "Churn (1)", "Prediksi": "Bertahan (0)", "Jumlah": int(cm[1][0]), "Label": f"FN: {int(cm[1][0])}"},
                {"Aktual": "Churn (1)", "Prediksi": "Churn (1)", "Jumlah": int(cm[1][1]), "Label": f"TP: {int(cm[1][1])}"},
            ]
            df_cm_plot = pd.DataFrame(cm_records)

            base_cm = alt.Chart(df_cm_plot).encode(
                x=alt.X('Prediksi:N', title='Prediksi Model'),
                y=alt.Y('Aktual:N', title='Status Aktual')
            )
            heatmap = base_cm.mark_rect(cornerRadius=6).encode(
                color=alt.Color('Jumlah:Q', scale=alt.Scale(scheme='blues'), legend=None),
                tooltip=['Aktual', 'Prediksi', 'Jumlah']
            )
            text_cm = base_cm.mark_text(fontSize=16, fontWeight='bold').encode(
                text='Label:N',
                color=alt.condition(alt.datum.Jumlah > 500, alt.value('white'), alt.value('#0F172A'))
            )
            st.altair_chart((heatmap + text_cm).properties(height=270), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with c_comp:
            st.markdown('<div class="ui-card">', unsafe_allow_html=True)
            st.markdown('<div class="section-label">Komparasi Performa &amp; Kalibrasi Model</div>', unsafe_allow_html=True)
            st.dataframe(df_eval.round(4), use_container_width=True)

            df_melt = df_eval.melt(
                id_vars=['Model'],
                value_vars=['Accuracy', 'F1-Score', 'ROC-AUC'],
                var_name='Metrik',
                value_name='Skor'
            )
            comp_chart = alt.Chart(df_melt).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X('Model:N', title=None, axis=alt.Axis(labelAngle=-15)),
                y=alt.Y('Skor:Q', scale=alt.Scale(domain=[0, 1]), title='Nilai Skor'),
                color=alt.Color('Metrik:N', scale=alt.Scale(range=['#1E3A8A', '#2563EB', '#10B981'])),
                xOffset='Metrik:N',
                tooltip=['Model', 'Metrik', alt.Tooltip('Skor:Q', format='.4f')]
            ).properties(height=220)
            st.altair_chart(comp_chart, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("File `eval_summary.joblib` belum ditemukan di folder proyek.")