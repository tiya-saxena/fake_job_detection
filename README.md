# 🛡️ Career Shield — Fake Job Detection System

## Live Demo

https://fakejobdetection-3dt7xkjkdwqx955xqmre6x.streamlit.app/

## GitHub Repository

https://github.com/tiyasaxena/fake_job_detection

> **Your Shield Against Job Scams**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![ML](https://img.shields.io/badge/ML-RandomForest-green)
![Accuracy](https://img.shields.io/badge/Accuracy-98%25-brightgreen)
![Chrome Extension](https://img.shields.io/badge/Chrome-Extension-yellow)
![BCA Project](https://img.shields.io/badge/BCA-Final%20Project-purple)

---

## 📌 About The Project

**Career Shield** is a Machine Learning powered web application built as part of my **BCA Final Year Project**. It analyzes job postings and detects whether they are **REAL or FAKE** — protecting job seekers from online scams.

With over **17,880 job postings** trained, the model uses a combination of **TF-IDF text features** and **10 numeric signal features** to identify fraudulent job listings with ~98% accuracy.

> 💡 *Inspired by the rising number of fake job scams targeting students and fresh graduates in India.*

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🤖 ML Detection | Random Forest — 98% accuracy |
| 📊 Fraud Risk Score | Visual gauge chart 0–100 |
| 💡 Explainable AI | Explains WHY job is fake/real |
| 🌐 Website Checker | Verify if company website is live |
| 📧 Email Checker | Free email vs company domain |
| 📞 Phone Validator | Indian/US/International validation |
| 🔗 Job Portal Verifier | 14 trusted portals verified |
| 🌍 Domain Age Checker | New domain = suspicious |
| 📊 Job Completeness Score | 7 parameter 100-point scoring |
| 📄 PDF Report | Download full analysis |
| 🔊 Voice Verdict | Text-to-speech result |
| 📈 Session History | Track all analyses |
| 🧩 Chrome Extension | Analyze on LinkedIn/Naukri directly |

---

## 🧠 How The ML Model Works

```
Dataset: fake_job_postings.csv (17,880 records)
              ↓
   Text Preparation
   title + description combined
              ↓
   Two Types of Features:
   ┌─────────────────────────────────┐
   │ 1. TF-IDF (5,000 text features) │
   │    Words → Numbers              │
   │    Detects scam words           │
   │                                 │
   │ 2. Numeric (10 features)        │
   │    Exclamation count            │
   │    CAPS ratio                   │
   │    Red flag phrases (19)        │
   │    Missing salary/company info  │
   └─────────────────────────────────┘
              ↓
   Combined: 5,010 total features
              ↓
   Random Forest (200 trees)
   Majority voting → REAL or FAKE
              ↓
   Saved: fake_job_pipeline.pkl
```

---

## 📁 Project Structure

```
fake_job_detection/
│
├── app.py                     ← Main Streamlit web app
├── train.py                   ← Model training script
├── fake_job_postings.csv      ← Dataset
├── fake_job_pipeline.pkl      ← Trained model (auto-generated)
├── ml_stats.pkl               ← Model stats (auto-generated)
├── requirements.txt           ← Dependencies
├── prediction_log.csv         ← History log
│
└── Career_Shield_Extension/   ← Chrome Extension
    ├── manifest.json
    ├── popup.html
    ├── popup.js
    ├── content.js
    ├── icon16.png
    ├── icon48.png
    └── icon128.png
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| ✅ Accuracy | ~98% |
| 🎯 Precision | ~95% |
| 🔍 Recall | ~90% |
| ⚖️ F1 Score | ~92% |
| 📈 ROC AUC | ~97% |

---

## 🔍 Scam Phrase Detection

19 red flag phrases detected automatically:

`work from home` `earn money` `guaranteed` `no experience needed`
`unlimited income` `weekly pay` `easy money` `make money fast`
`be your own boss` `no degree` `investment required` `pay to work`
and more!

---

## 🧩 Chrome Extension

Analyze jobs **directly in your browser** without opening the app!

**Supported Sites:**
- LinkedIn Jobs
- Naukri.com
- Indeed.com
- Glassdoor.com
- Shine.com
- Internshala.com

**Install Steps:**
```
1. Open chrome://extensions
2. Enable Developer Mode (top right)
3. Click Load unpacked
4. Select Career_Shield_Extension folder
5. Pin the extension 🛡️
```

---

## ⚙️ How To Run Locally

**Step 1 — Install libraries**
```bash
pip install -r requirements.txt
```

**Step 2 — Train the model**
```bash
python train.py
```

**Step 3 — Run the app**
```bash
streamlit run app.py
```

**Step 4 — Open in browser**
```
http://localhost:8501
```

---

## 📦 Requirements

```
streamlit
scikit-learn
pandas
numpy
plotly
joblib
scipy
reportlab
```

---

## 📂 Dataset

| | |
|---|---|
| Source | Kaggle — Fake Job Postings Dataset |
| Total Records | 17,880 |
| Real Jobs | 17,014 (95.2%) |
| Fake Jobs | 866 (4.8%) |

---

## 💻 Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Core language |
| Streamlit | Web app framework |
| Scikit-learn | ML model training |
| Pandas / NumPy | Data processing |
| Plotly | Charts & visualizations |
| ReportLab | PDF generation |
| JavaScript | Chrome Extension |
| Web Speech API | Voice verdict |

---

## 👩‍💻 About Me

**Tiyas**
BCA Student | Passionate about Machine Learning & Web Development

---

## 📄 License

This project is made for educational purposes as part of BCA curriculum.

---

*🛡️ Career Shield — Protecting Job Seekers from Scams*
