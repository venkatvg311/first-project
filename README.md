# Airline Passenger Satisfaction — End-to-End ML & React Web App

An end-to-end machine learning project that trains and compares four classification models on 129,880 airline passenger survey records, selects the top-performing model (**XGBoost**, 96.54% test accuracy), serves real-time predictions via a **FastAPI** backend, and provides an interactive **React (Vite)** web interface.

---

## Project Structure

```text
airline_website/
├── data/                  # Raw dataset CSV (airline_passenger_satisfaction (1).csv)
├── notebooks/             # ml_pipeline.py — all 11 numbered ML pipeline steps
├── eda_charts/            # Saved EDA, model comparison, ROC, and feature importance PNGs
├── models/                # Persisted best model, scaler, encoders, feature list, metadata
├── backend/               # FastAPI inference API (main.py) + backend requirements.txt
├── frontend/              # React + Vite interactive web application
├── requirements.txt       # Full Python dependency list with pinned versions
└── README.md              # Project documentation
```

---

## Setup & Installation

### 1. Python Environment (ML Pipeline & Backend)

Install all Python dependencies (using Anaconda Python 3.13 or your local Python environment):

```powershell
pip install -r requirements.txt
```

*(Optional)* Re-run the full 11-step ML pipeline to regenerate charts and model artifacts:

```powershell
python notebooks/ml_pipeline.py
```

### 2. Frontend Dependencies (React + Vite)

Ensure Node.js (LTS) and `npm` are installed, then install frontend packages:

```powershell
cd frontend
npm install
```

---

## Running the Application Locally

Start the **Backend API** and **Frontend Dev Server** in two separate terminals:

### Terminal 1 — FastAPI Backend (`http://localhost:8000`)

```powershell
cd backend
uvicorn main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health` → `{"status": "ok", "model": "XGBoost"}`
- Prediction endpoint: `POST http://localhost:8000/predict`

### Terminal 2 — React Vite Frontend (`http://localhost:5173`)

```powershell
cd frontend
npm install && npm run dev
```

Open **http://localhost:5173** in your browser to adjust passenger profile dropdowns, numeric sliders, and 0–5 service ratings and get live satisfaction predictions.

---

## Model Comparison Results (80/20 Stratified Test Set, n = 25,976)

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (Winner)** | **0.9720** | **0.9654** | **+0.0065** | **0.9745** | **0.9452** | **0.9596** | **0.9954** |
| Random Forest | 0.9686 | 0.9580 | +0.0106 | 0.9626 | 0.9398 | 0.9511 | 0.9932 |
| Decision Tree | 0.9571 | 0.9518 | +0.0053 | 0.9594 | 0.9283 | 0.9436 | 0.9874 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

All four models show negligible train-test gaps (at most ~1.06%), confirming strong generalization without overfitting or underfitting.

---

## Top Satisfaction Drivers (Step 11)

Across both the winning **XGBoost** classifier and **Random Forest**:

1. **Online Boarding** (`0.2627` XGBoost importance) — the #1 strongest predictor of satisfaction.
2. **Cabin Class (`Class_Business`)** (`0.1541`) and **Type of Travel** (`0.1099`) — Business-class and business-purpose travelers exhibit substantially higher satisfaction rates.
3. **In-flight Wifi Service** (`0.1297`) — the top in-flight digital amenity driver.
4. **Customer Type** (`0.0611`) — returning/loyal passengers report notably higher satisfaction than first-time flyers.
5. **In-flight Entertainment** (`0.0564`), followed by **Check-in Service** (`0.0285`), **Ease of Online Booking** (`0.0275`), **Leg Room Service** (`0.0236`), and **Cleanliness** (`0.0233`).

In summary, digital pre-flight convenience (online boarding, booking, and check-in), cabin/travel tier, and in-flight connectivity/entertainment dominate passenger satisfaction, while physical comfort reinforces sentiment and flight delays exert a smaller direct effect once service ratings are known.
