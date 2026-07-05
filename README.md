# 🔥 Calories Burnt Prediction System
> B.E./B.Tech Artificial Intelligence & Machine Learning — Mini Project

---

## 📌 Overview
An end-to-end machine learning web application that predicts the number of **kilocalories burned** during exercise based on physiological inputs.  
Built with **Python · scikit-learn · Flask · HTML/CSS**.

---

## ⚡ Quick Start

```bash
# 1 — Install dependencies
pip install -r requirements.txt

# 2 — Train the model  (creates model.pkl)
python model/train_model.py

# 3 — Start the web server
python app.py

# 4 — Open in browser
#     http://127.0.0.1:5000
```

---

## 🗂️ Project Structure

```
Calories-Burnt-Prediction/
│
├── dataset/
│   ├── generate_data.py     # Synthetic dataset generator
│   └── calories.csv         # 15,000-row training dataset
│
├── model/
│   └── train_model.py       # ML training & evaluation script
│
├── templates/
│   └── index.html           # Jinja2 HTML template (Flask)
│
├── static/
│   └── style.css            # Responsive stylesheet
│
├── app.py                   # Flask web application
├── model.pkl                # Serialised trained model bundle
├── requirements.txt         # Python package dependencies
├── README.md                # This file
└── Calories_Prediction_Report.docx  # Project report (B.E./B.Tech)
```

---

## 🧠 Model Details

| Property            | Value                      |
|---------------------|----------------------------|
| Algorithm           | Random Forest Regressor    |
| Trees (n_estimators)| 200                        |
| Train / Test Split  | 80% / 20%                  |
| R² Score            | **0.9983**                 |
| MAE                 | **7.90 kcal**              |
| RMSE                | **13.49 kcal**             |

---

## 📥 Input Features

| Feature          | Unit    | Range          |
|------------------|---------|----------------|
| Gender           | —       | Male / Female  |
| Age              | years   | 1 – 120        |
| Height           | cm      | 50 – 250       |
| Weight           | kg      | 10 – 300       |
| Duration         | minutes | 1 – 300        |
| Heart Rate       | bpm     | 30 – 220       |
| Body Temperature | °C      | 35 – 45        |

**Target:** Calories Burned (kcal)

---

## 🛠️ Tech Stack

- **Language:** Python 3.9+
- **ML Library:** scikit-learn (Random Forest Regressor)
- **Data:** pandas, NumPy
- **Backend:** Flask 3.0
- **Frontend:** HTML5, CSS3 (no JS frameworks)
- **Model Persistence:** pickle

---

## 📋 Requirements

```
flask==3.0.3
scikit-learn==1.5.2
pandas==2.2.3
numpy==1.26.4
```

---

## 📄 Documentation
Full project report (12 sections, tables, feature importance analysis):  
`Calories_Prediction_Report.docx`

---

*Calories Burnt Prediction System · AI & ML Mini Project · 2024–2025*
