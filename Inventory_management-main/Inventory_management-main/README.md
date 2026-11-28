# IMS: Inventory Management System

[![Python](https://img.shields.io/badge/Python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask%202.x-black.svg)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent, data-driven web application that transforms standard inventory spreadsheets (CSV) into actionable operational intelligence: instant restock warnings, perishable expiration tracking, row-level revenue analytics, and sequential machine learning stock forecasting.

---

## 📌 Project Overview

Most small-to-medium businesses and warehouse operations manage inventory using disconnected spreadsheets. This workflow introduces two severe vulnerabilities:
1. **Stockouts:** In-demand items deplete unnoticed, causing immediate revenue loss.
2. **Spoilage & Wastage:** Perishable products pass their expiration date on shelves without prior warning.

**IMS** solves this by providing a lightweight, responsive interface powered by **Flask**, **Pandas**, and **Scikit-Learn**. There are no heavy database migrations, enterprise paywalls, or complex authentication barriers—simply upload your spreadsheet and receive real-time operational insights.

---

## ✨ Core Features & Module Walkthrough

| Module | Route | What It Does |
|---|---|---|
| 🏠 **Home / Dashboard** | `/` | **Real-Time KPIs & Ingestion:** Displays top-level counts (Total Products, Low Stock, Gross Revenue, Near Expiry). Includes an interactive drag-and-drop CSV uploader and on-demand KPI refresh. |
| 📦 **Inventory Operations** | `/inventory` | **Proactive Alerts:** Filters inventory records to highlight products requiring urgent replenishment ($\le 300$ units) and perishable items expiring within 7 days. |
| 📊 **Sales & Stock Analytics** | `/analytics` | **Visual Performance Insights:** Visualizes row-by-row revenue progression using an interactive **Chart.js** line chart. Ranks top 5 and bottom 5 inventory reserves. |
| 🔮 **Predictive Forecasting** | `/predict` | **Machine Learning Engine:** Features an on-demand model trainer and a 3-period sequential inference form to forecast the next inventory level based on demand velocity. |

---

## 🛠️ Architecture & Tech Stack

* **Backend:** Python 3, Flask (REST API endpoints & Jinja2 server-side rendering).
* **Data Processing:** Pandas & NumPy (data transformation, vector calculations, sliding-window sequence building).
* **Machine Learning:** Scikit-Learn (`MLPRegressor` multi-layer perceptron neural network with `Ridge` regression fallback for small sample sizes).
* **Frontend:** Semantic HTML5, CSS3 with modern SaaS design language (Plus Jakarta Sans typography, responsive layout), and **Chart.js** for client-side visualizations.
* **Storage & Persistence:** Ingests standard `.csv` spreadsheets; persists trained model weights via Python `pickle` (`trained_model.pkl`).

---

## 📋 Data Schema Requirements

The application reads from [`data_set/data.csv`](data_set/data.csv) (a default sample is included). Custom CSV uploads should follow this structure:

| Column Name | Type | Example | Description |
|---|---|---|---|
| `product_id` | String | `P00143` or `101` | Unique SKU identifier (alphanumeric or numeric). |
| `product_name` | String | `Juice 1kg` | Descriptive label of the merchandise. |
| `quantity_stock` | Integer / Float | `254` | Current quantity available in warehouse. |
| `minimum_stock_level` | Integer | `67` | Minimum safety buffer before reorder. |
| `total_revenue` | Float | `4774.70` | Cumulative revenue recorded for this row. |
| `expiry_date` | Date String | `2026-12-13` or `13/12/26` | Perishable expiration timestamp. |

---

## 🚀 Installation & Setup Guide

### Prerequisites
* **Python 3.9 or higher** installed on your system.
* **Git** installed on your system.

---

### 💻 Windows Installation

#### Option A: Using PowerShell / Command Prompt

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/jonathanrao99/Inventory-Management-System.git
   cd Inventory-Management-System
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
   *(If PowerShell displays an `Execution_Policies` error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and retry).*

3. **Install dependencies:**
   ```powershell
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```powershell
   python app.py
   # OR
   python run.py
   ```

#### Option B: One-Click Startup (Command Prompt)
Double-click [`start.bat`](start.bat) or run from Command Prompt:
```cmd
start.bat
```

---

### 🍎 macOS & 🐧 Linux Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jonathanrao99/Inventory-Management-System.git
   cd Inventory-Management-System
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   python app.py
   # OR
   python run.py
   ```

---

### 🌐 Accessing the Application

Once launched, open your web browser and navigate to:
```
http://127.0.0.1:5000
```
*(or `http://localhost:5000`)*

> **Optional (Legacy ML Extensions):**
> If you plan to run legacy LSTM / TensorFlow experiments:
> ```bash
> pip install -r requirements-ml.txt
> ```

---

## 🧠 Machine Learning Forecasting Pipeline

The forecasting tab (`/predict`) uses a sequential time-series regression methodology:
1. **Sliding Window Preprocessing:** Sorts the stock series by product and structures inputs into fixed sliding sequences of length $T = 3$:
   $$X = [S_{t-2}, S_{t-1}, S_t] \quad \longrightarrow \quad y = S_{t+1}$$
2. **Adaptive Model Architecture:**
   * **Normal Datasets ($N \ge 4$):** Fits a Multi-Layer Perceptron neural network (`MLPRegressor(hidden_layer_sizes=(64, 32))`).
   * **Small Datasets ($N < 4$):** Automatically steps down to L2-regularized **Ridge Regression** to eliminate overfitting.
3. **Resilient Dual-Tier Inference:**
   * **Primary:** Runs inference against `trained_model.pkl`.
   * **Graceful Degradation:** If the model file is absent or uninitialized, the system automatically switches to a weighted rolling moving average:
     $$\text{Estimate} = (0.2 \times S_{t-2}) + (0.3 \times S_{t-1}) + (0.5 \times S_t)$$

---

## 📁 Project Directory Map

```text
Inventory-Management-System/
├── app.py                     # Main Flask application (routes & REST APIs)
├── run.py                     # Health-check CLI startup script
├── start.bat                  # One-click Windows batch launcher
├── paths.py                   # Environment path manager (handles local vs. cloud /tmp)
├── utils.py                   # Business logic (filtering, expiry math, KPI metrics)
├── Prediction.py              # Machine learning training pipeline & sequence builder
├── requirements.txt           # Core application dependencies
├── requirements-ml.txt        # Optional deep learning dependencies
├── trained_model.pkl          # Serialized scikit-learn model weights
├── data_set/
│   ├── data.csv               # Active inventory spreadsheet
│   └── data_random.csv        # Sample baseline dataset
├── plots/
│   └── sales_prediction_plot.png # Training evaluation chart
├── templates/                 # Jinja2 views
│   ├── base.html              # Shell layout & navigation header
│   ├── index.html             # Home dashboard & CSV upload dropzone
│   ├── inventory.html         # Restock alerts & expiry radar tables
│   ├── analytics.html         # Revenue line chart & top/bottom stock
│   ├── prediction.html        # ML training trigger & stock forecast form
│   └── error.html             # Contextual user error fallback
└── public/static/             # Static UI assets
    ├── css/style.css          # Modern SaaS CSS stylesheet
    └── js/app.js              # Client-side AJAX interactions & drag-and-drop
```

---

## ⚙️ Configuration & Deployment

### Environment Variables
No configuration files are required. You can optionally customize behavior using environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `IMS` | Short logo brand mark displayed in header |
| `APP_FULL_NAME` | `Inventory Management System` | Full application title in navbar and footer |
| `VERCEL` | *(unset)* | When set to `1` or `true`, switches file I/O to `/tmp` for serverless environments |

### Deploying to Vercel
1. Link your repository in the Vercel dashboard.
2. In project settings, add the environment variable `VERCEL=1`.
3. Deploy. The application automatically re-routes CSV and model writes to `/tmp`.

---

## 🤝 Contributing

Contributions and feedback are welcome!
1. **Fork** the repository and create your branch: `git checkout -b feature/my-feature`
2. **Smoke-test** changes across all routes (`/`, `/inventory`, `/analytics`, `/predict`).
3. **Commit** your changes: `git commit -m "feat: add my new feature"`
4. **Push** to the branch: `git push origin feature/my-feature`
5. Open a **Pull Request**.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for complete details.

Copyright (c) 2024 Jonathan Thota.
