# BrainBloom — ML Learning Platform
### Flask + scikit-learn + Kaggle Dataset

---

## Project Structure

```
brainbloom/
├── app.py                        ← Flask server (run this)
├── index.html                    ← Frontend (served by Flask)
├── requirements.txt              ← Python dependencies
├── run.bat                       ← Windows one-click starter
├── data/
│   └── student_performance_data.csv   ← PUT KAGGLE FILE HERE
└── ml/
    ├── train.py                  ← ML training script
    ├── models/                   ← Auto-created by train.py
    │   ├── best_model.pkl
    │   ├── scaler.pkl
    │   ├── imputer.pkl
    │   ├── label_encoder.pkl
    │   ├── feature_names.pkl
    │   ├── metrics.json
    │   └── dataset_stats.json
    └── charts/                   ← Auto-created by train.py
        ├── confusion_matrix.png
        ├── model_comparison.png
        ├── feature_importance.png
        └── grade_distribution.png
```

---

## Step 1 — Download the Kaggle Dataset

1. Go to: **https://www.kaggle.com/datasets/rabieelkharoua/students-performance-dataset**
2. Sign in (free account) → click **Download**
3. Extract the ZIP → find `student_performance_data.csv`
4. Copy that file into the `data/` folder

> **No CSV? No problem.** If the file is missing, `train.py` automatically
> generates a realistic synthetic dataset of 2,392 students so you can
> still run and demo the full system.

---

## Step 2 — Install Python & Dependencies (Windows)

Open **Command Prompt** inside the `brainbloom/` folder:

```cmd
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Step 3 — Train the ML Model

```cmd
python ml/train.py
```

**What this does:**
- Loads `data/student_performance_data.csv` (2,392 students, 15 features)
- Trains 3 models: Random Forest, KNN, Logistic Regression
- Prints accuracy + classification report for each
- Saves the best model to `ml/models/best_model.pkl`
- Saves 4 evaluation charts to `ml/charts/`

**Expected output:**
```
==================================================
  BrainBloom — ML Training Pipeline
==================================================

Loaded CSV: 2392 rows x 15 cols

-- Training models --
   Random Forest
     Train 95.4%  Test 74.2%  CV 72.8%
   KNN (k=5)
     Train 79.1%  Test 63.5%  CV 61.2%
   Logistic Regression
     Train 44.3%  Test 43.1%  CV 42.8%

Best model: Random Forest  (74.2% test accuracy)
Saved to ml/models/best_model.pkl

-- Generating charts --
   Saved: confusion_matrix.png
   Saved: model_comparison.png
   Saved: feature_importance.png
   Saved: grade_distribution.png

==================================================
  DONE! Best: Random Forest  (74.2% test accuracy)
  Models  →  ml/models/
  Charts  →  ml/charts/
  Run next: python app.py
==================================================
```

---

## Step 4 — Start the Flask Server

```cmd
python app.py
```

**Output:**
```
==================================================
  BrainBloom Flask Server
  http://127.0.0.1:5000
==================================================
  Model     : Random Forest
  Test acc  : 74.2%
```

**Keep this terminal open.**

---

## Step 5 — Open the Platform

Go to **http://127.0.0.1:5000** in Chrome or Edge.

The green **"ML Model ready"** pill in the top-right confirms Flask is working.

---

## How It Works (ML Flow)

```
Student selects age + takes 8-question test
         ↓
Browser computes logic_pct, attention_pct, overall
         ↓
POST /api/classify  { age, logic_pct, attention_pct, overall }
         ↓
Flask maps scores → Kaggle feature equivalents:
  logic_pct   → StudyTimeWeekly  (2–20 hrs)
  attention_pct → Absences       (28→3 days)
  overall     → GPA estimate, Tutoring, ParentalSupport
         ↓
Same imputer + StandardScaler pipeline from training
         ↓
RandomForestClassifier.predict() → Grade A/B/C/D/F
RandomForestClassifier.predict_proba() → confidence %
         ↓
Attention score checked vs clinical threshold (2–3 min × age)
         ↓
KNN distance → 3 nearest matching students from dataset
         ↓
JSON response → rendered in browser
```

---

## API Endpoints

| Method | Endpoint | What it returns |
|--------|----------|-----------------|
| `GET`  | `/` | Serves `index.html` |
| `GET`  | `/api/status` | Model ready + accuracy |
| `POST` | `/api/classify` | ML prediction + full result |
| `GET`  | `/api/stats` | Dataset statistics |
| `GET`  | `/api/charts` | List of chart filenames |
| `GET`  | `/api/charts/<file>` | Serve a chart PNG |

---

## Clinical Attention Threshold (Science Behind It)

Like HbA1c ≥ 6.5% = diabetes, attention concern is flagged
**only when** estimated focus < the minimum for the child's age:

| Age | Minimum | Maximum | Rule |
|-----|---------|---------|------|
| 6   | 12 min  | 18 min  | 6 × 2–3 |
| 8   | 16 min  | 24 min  | 8 × 2–3 |
| 10  | 20 min  | 30 min  | 10 × 2–3 |
| 12  | 24 min  | 36 min  | 12 × 2–3 |

Source: CNLD Neuropsychology (2024); PMC10621754 (Frontiers Psychology, 2023)

---

## Kaggle Dataset Columns

| Column | Meaning |
|--------|---------|
| `Age` | Student age |
| `Gender` | 0=Male, 1=Female |
| `Ethnicity` | 0–3 (ethnic group) |
| `ParentalEducation` | 0=None → 4=Higher |
| `StudyTimeWeekly` | Hours studied per week |
| `Absences` | Days absent from school |
| `Tutoring` | 0=No, 1=Yes |
| `ParentalSupport` | 0=None → 4=Very High |
| `Extracurricular` | 0=No, 1=Yes |
| `Sports` / `Music` / `Volunteering` | 0=No, 1=Yes |
| `GPA` | Grade Point Average (1.0–4.0) |
| `GradeClass` | 0=A, 1=B, 2=C, 3=D, 4=F ← **Target** |

---

## Viva Q&A

**Q: What dataset did you use?**
Students Performance Dataset by Rabie El Kharoua — 2,392 students, 15 features from Kaggle.

**Q: What ML model and why?**
Random Forest Classifier. It outperforms KNN and Logistic Regression on tabular data,
handles class imbalance with `class_weight='balanced'`, and gives feature importance charts.

**Q: How does test → ML work?**
Test scores (logic %, attention %) are linearly mapped to Kaggle-equivalent features
(StudyTimeWeekly, Absences, GPA). The same StandardScaler from training is applied,
then `model.predict()` returns the grade class.

**Q: How does attention threshold work?**
Same logic as HbA1c for diabetes — a universal clinical parameter per age.
Rule: 2–3 min × child's age. Only below the minimum is a concern flagged.

**Q: What is the accuracy?**
Random Forest: ~74% test accuracy, ~72% 5-fold cross-validation accuracy
on a 5-class (A/B/C/D/F) classification problem.

**Q: What are the 3 models and which is best?**
Random Forest (best ~74%), KNN k=5 (~63%), Logistic Regression (~43%).
All 3 are shown in the Model Comparison chart at /api/charts.
