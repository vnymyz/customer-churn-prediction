import streamlit as st
import pandas as pd
import pickle

# ======================
# Page Config
# ======================
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered"
)

# ======================
# Load model & scaler
# ======================
with open("logistic_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ======================
# Helper Function
# ======================
def prepare_input_data(user_df: pd.DataFrame, model):
    expected_cols = model.feature_names_in_
    for col in expected_cols:
        if col not in user_df.columns:
            user_df[col] = 0
    return user_df[expected_cols]

# ======================
# Title
# ======================
st.title("📊 Customer Churn Prediction")
st.write(
    "Aplikasi ini memprediksi **risiko pelanggan berhenti berlangganan (churn)** "
    "berdasarkan data historis pelanggan."
)

st.markdown("---")

# ======================
# Sidebar Input
# ======================
with st.sidebar:
    st.header("🧾 Input Data Pelanggan")

    st.subheader("📌 Informasi Pelanggan")
    tenure = st.slider(
        "Tenure (bulan)",
        0, 72, 12,
        help="Lama pelanggan sudah berlangganan (dalam bulan)"
    )

    senior = st.selectbox(
        "Senior Citizen?",
        ["No", "Yes"],
        help="Apakah pelanggan termasuk warga senior (usia ≥ 65 tahun)"
    )

    st.subheader("💳 Informasi Pembayaran")
    monthly_charges = st.slider(
        "Monthly Charges (USD)",
        0, 150, 70,
        help="Biaya langganan bulanan pelanggan"
    )

    # 🔹 TOTAL CHARGES OTOMATIS
    total_charges = tenure * monthly_charges
    st.markdown("**Total Charges (USD)**")
    st.info(f"${total_charges:,.2f}")
    st.caption("Dihitung otomatis dari Tenure × Monthly Charges")

    st.subheader("📡 Informasi Layanan")
    contract = st.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"],
        help=(
            "Jenis kontrak pelanggan.\n\n"
            "• Month-to-month → paling fleksibel, risiko churn tinggi\n"
            "• One year → lebih stabil\n"
            "• Two year → paling loyal"
        )
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"],
        help="Jenis layanan internet yang digunakan pelanggan"
    )

    predict_button = st.button("🔍 Prediksi Risiko Churn")

# ======================
# Encode Input
# ======================
input_data = pd.DataFrame({
    "SeniorCitizen": [1 if senior == "Yes" else 0],
    "tenure": [tenure],
    "MonthlyCharges": [monthly_charges],
    "TotalCharges": [total_charges],
    "Contract_One year": [1 if contract == "One year" else 0],
    "Contract_Two year": [1 if contract == "Two year" else 0],
    "InternetService_Fiber optic": [1 if internet_service == "Fiber optic" else 0],
    "InternetService_No": [1 if internet_service == "No" else 0],
})

# ======================
# Scaling
# ======================
num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
input_data[num_cols] = scaler.transform(input_data[num_cols])

# ======================
# Align Feature
# ======================
input_data = prepare_input_data(input_data, model)

# ======================
# Prediction & UX Output
# ======================
if predict_button:
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.markdown("## 📌 Hasil Prediksi")

    # Risk Indicator
    if probability < 0.4:
        st.success(f"🟢 Risiko churn RENDAH (Probabilitas: {probability:.2f})")
    elif probability < 0.6:
        st.warning(f"🟡 Risiko churn SEDANG (Probabilitas: {probability:.2f})")
    else:
        st.error(f"🔴 Risiko churn TINGGI (Probabilitas: {probability:.2f})")

    # ======================
    # Visualization 1: Probability
    # ======================
    st.subheader("📊 Probabilitas Churn")

    prob_df = pd.DataFrame({
        "Status": ["Tidak Churn", "Churn"],
        "Probabilitas": [1 - probability, probability]
    })

    st.bar_chart(prob_df.set_index("Status"))

    # ======================
    # Visualization 2: Comparison
    # ======================
    st.subheader("📊 Perbandingan dengan Rata-rata Pelanggan")

    AVG_TENURE = 32
    AVG_MONTHLY = 65

    compare_df = pd.DataFrame({
        "Pelanggan Ini": [tenure, monthly_charges],
        "Rata-rata": [AVG_TENURE, AVG_MONTHLY]
    }, index=["Tenure (bulan)", "Monthly Charges (USD)"])

    st.bar_chart(compare_df)

    # ======================
    # Explanation
    # ======================
    st.subheader("🧠 Faktor yang Mempengaruhi Prediksi")

    explanations = []

    if tenure < 12:
        explanations.append("🔴 Pelanggan masih baru (tenure rendah)")

    if contract == "Month-to-month":
        explanations.append("🔴 Kontrak bulanan memiliki risiko churn paling tinggi")

    if contract == "Two year":
        explanations.append("🟢 Kontrak dua tahun cenderung lebih loyal")

    if monthly_charges > 80:
        explanations.append("🔴 Biaya bulanan relatif tinggi")

    if internet_service == "Fiber optic":
        explanations.append("🟠 Pengguna fiber optic memiliki churn lebih tinggi di data")

    if not explanations:
        explanations.append("🟢 Tidak ada faktor risiko besar yang terdeteksi")

    for e in explanations:
        st.write(e)
