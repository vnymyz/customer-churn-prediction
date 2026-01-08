# 📊 Customer Churn Prediction – End-to-End Machine Learning

Project ini merupakan **contoh implementasi end-to-end Machine Learning** untuk memprediksi apakah seorang pelanggan **berpotensi berhenti berlangganan (churn)** atau tidak, menggunakan dataset *Telco Customer Churn*.

Project ini dirancang untuk:

* Pemula Data Science
* Demo Machine Learning end-to-end
* Portfolio
* Materi edukasi (kelas / video)

---

## 🚀 Tujuan Project

Tujuan utama project ini adalah:

> **Membantu perusahaan memprediksi pelanggan yang berpotensi churn lebih awal**, sehingga dapat dilakukan tindakan preventif seperti promo, peningkatan layanan, atau pendekatan khusus.

---

## 🧠 Problem Statement

Perusahaan telekomunikasi memiliki masalah **tingginya tingkat churn pelanggan**.

Pertanyaan utama:

* Pelanggan mana yang kemungkinan besar akan churn?
* Faktor apa saja yang memengaruhi churn?

Masalah ini diselesaikan menggunakan **Supervised Machine Learning (Classification)**.

---

## 📂 Dataset

**Nama Dataset:** Telco Customer Churn
**Sumber:** Kaggle
**Link:** [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Dataset berisi data pelanggan perusahaan telekomunikasi dengan berbagai informasi layanan, kontrak, dan biaya.

---

## 🧾 Fitur Utama

Beberapa fitur penting yang digunakan dalam project ini:

| Fitur           | Deskripsi                                |
| --------------- | ---------------------------------------- |
| tenure          | Lama pelanggan berlangganan (bulan)      |
| MonthlyCharges  | Biaya bulanan pelanggan (USD)            |
| TotalCharges    | Total biaya yang sudah dibayarkan (USD)  |
| SeniorCitizen   | Apakah pelanggan termasuk senior citizen |
| Contract        | Jenis kontrak pelanggan                  |
| InternetService | Jenis layanan internet                   |

**Target Variable:**

* `Churn` → Yes / No

---

## 🧹 Data Cleaning

Tahapan data cleaning yang dilakukan:

* Konversi kolom `TotalCharges` ke numerik
* Menangani missing value
* Menghapus kolom tidak relevan (`customerID`)
* Encoding target (`Churn` → 0/1)

---

## 📊 Exploratory Data Analysis (EDA)

Analisis eksplorasi data dilakukan untuk memahami pola churn:

* Churn rate pelanggan
* Churn berdasarkan jenis kontrak
* Churn vs tenure
* Churn vs monthly charges
* Korelasi fitur numerik

**Insight utama:**

* Pelanggan dengan kontrak *month-to-month* lebih sering churn
* Pelanggan baru lebih berisiko churn
* Biaya bulanan tinggi meningkatkan risiko churn

---

## 🏗 Feature Engineering

Tahapan feature engineering:

* One-Hot Encoding untuk fitur kategorikal
* Scaling fitur numerik menggunakan `StandardScaler`
* Pemisahan data train dan test (80:20)

---

## 🤖 Machine Learning Model

Model yang digunakan:

1. **Logistic Regression** *(Model utama)*
2. Decision Tree *(Perbandingan)*

Alasan memilih Logistic Regression:

* Stabil
* Mudah dijelaskan
* Cocok untuk edukasi dan demo

---

## 📈 Model Evaluation

Evaluasi model menggunakan:

* Accuracy
* Confusion Matrix
* Precision & Recall

Fokus evaluasi:

* **Recall churn**, karena lebih penting menangkap pelanggan yang benar-benar churn

---

## 🖥 Deployment dengan Streamlit

Model yang sudah dilatih kemudian dideploy menggunakan **Streamlit**.

Fitur aplikasi:

* Input data pelanggan
* Prediksi churn (Yes / No)
* Probabilitas churn

### Contoh Input:

* Tenure: 3 bulan
* Monthly Charges: 95 USD
* Contract: Month-to-month

### Output:

```
Pelanggan berpotensi CHURN 🔴 (Probabilitas: 0.75)
```

---

## 🗂 Struktur Project

```
project/
├── app.py
├── logistic_model.pkl
├── scaler.pkl
├── notebook.ipynb
├── README.md
```

---

## 🧠 Insight Penting

* Machine Learning tidak hanya soal model, tetapi **pipeline data yang konsisten**
* Masalah umum di deployment adalah **feature mismatch**
* Project ini mencerminkan masalah ML di dunia nyata

---

## ✅ Kesimpulan

Project ini menunjukkan alur lengkap Data Science:

1. Problem definition
2. Data preprocessing
3. Exploratory Data Analysis
4. Machine Learning modeling
5. Evaluation
6. Deployment

Project ini cocok untuk:

* Portfolio Data Scientist pemula
* Materi pembelajaran end-to-end
* Demo aplikasi Machine Learning

---

## 📌 Catatan

Dataset menggunakan **USD (Dollar)** sebagai satuan biaya.

---

## 👤 Author

Dibuat sebagai bagian dari materi pembelajaran **End-to-End Machine Learning dengan Python & Streamlit**.

---

✨ *Feel free to fork, modify, and improve this project.*
