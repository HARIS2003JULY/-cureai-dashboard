# 🫀 CureAI – Healthcare Analytics Dashboard

A **professional ML-powered healthcare dashboard** built with Python + Streamlit.  
Predicts heart disease risk using Logistic Regression and Random Forest.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4+-orange?logo=scikit-learn)

---

## Features
- 🏠 **Dashboard** — KPI cards, admission trends, resource utilisation, anomaly charts
- 🔬 **Prediction Engine** — Age / Cholesterol / Max HR → risk score, confidence gauge
- 📊 **Analytics** — Population distributions, scatter plots, feature importance
- 📋 **History** — Session log with all predictions and a live risk trend chart
- 🌙 **Dark professional theme** built entirely in Streamlit + CSS

---

## File Structure
```
cureai-dashboard/
├── app.py            ← entire application (single file)
├── requirements.txt  ← Python dependencies
└── README.md
```

---

## 🚀 Deployment Guide

### Step 1 – Run Locally (optional test)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open http://localhost:8501 in your browser.

---

### Step 2 – Create a GitHub Repository

1. Go to **https://github.com** and sign in (or create a free account).
2. Click the **+** icon → **New repository**.
3. Name it: `cureai-dashboard`
4. Set visibility to **Public**.
5. Click **Create repository**.

---

### Step 3 – Upload Files to GitHub

**Option A – GitHub Web UI (easiest)**

1. Open your new repository page.
2. Click **Add file → Upload files**.
3. Drag and drop **`app.py`**, **`requirements.txt`**, and **`README.md`**.
4. Write a commit message: `Initial commit – CureAI dashboard`.
5. Click **Commit changes**.

**Option B – Git CLI**
```bash
git init
git add app.py requirements.txt README.md
git commit -m "Initial commit – CureAI dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/cureai-dashboard.git
git push -u origin main
```

---

### Step 4 – Deploy on Streamlit Community Cloud

1. Go to **https://share.streamlit.io** and sign in with GitHub.
2. Click **New app**.
3. Fill in:
   - **Repository:** `YOUR_USERNAME/cureai-dashboard`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!**

Streamlit will install dependencies automatically from `requirements.txt`.  
Deployment takes ~1–2 minutes.

---

### Step 5 – Get Your Public URL

After deployment, Streamlit gives you a permanent public URL:
```
https://YOUR_USERNAME-cureai-dashboard-app-XXXX.streamlit.app
```
Share this link in your Final Year Project presentation! 🎉

---

## Tech Stack
| Library | Purpose |
|---|---|
| Streamlit | Web UI framework |
| scikit-learn | ML models (LR + Random Forest) |
| Plotly | Interactive charts |
| NumPy | Numerical computations |
| Pandas | Data manipulation |

---

## Disclaimer
Built for educational / FYP demonstration purposes only.  
Not intended for clinical or medical decision-making.
