# ml/train.py
# ═══════════════════════════════════════════════════════════════
#  BRAINBLOOM — ML TRAINING SCRIPT
#
#  Dataset : Students Performance Dataset (Rabie El Kharoua, 2024)
#  Link    : kaggle.com/datasets/rabieelkharoua/students-performance-dataset
#
#  Models trained:
#    1. Random Forest  (primary)
#    2. KNN Classifier (comparison)
#    3. Logistic Regression (baseline)
#
#  Outputs saved to:
#    ml/models/best_model.pkl        ← loaded by app.py
#    ml/models/scaler.pkl
#    ml/models/imputer.pkl
#    ml/models/label_encoder.pkl
#    ml/models/feature_names.pkl
#    ml/models/metrics.json
#    ml/models/dataset_stats.json    ← read by /api/stats
#    ml/charts/confusion_matrix.png
#    ml/charts/feature_importance.png
#    ml/charts/model_comparison.png
#    ml/charts/grade_distribution.png
# ═══════════════════════════════════════════════════════════════

import os, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble        import RandomForestClassifier
from sklearn.neighbors       import KNeighborsClassifier
from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import StandardScaler, LabelEncoder
from sklearn.metrics         import (accuracy_score, classification_report,
                                      confusion_matrix)
from sklearn.impute           import SimpleImputer

# ── paths (ROOT = project root, one level up from ml/) ───────────
ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data', 'student_performance_data.csv')
MODEL_DIR = os.path.join(ROOT, 'ml', 'models')
CHART_DIR = os.path.join(ROOT, 'ml', 'charts')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

FEATURES = [
    'Age', 'Gender', 'Ethnicity', 'ParentalEducation',
    'StudyTimeWeekly', 'Absences', 'Tutoring', 'ParentalSupport',
    'Extracurricular', 'Sports', 'Music', 'Volunteering', 'GPA'
]
TARGET       = 'GradeClass'
GRADE_LABELS = ['A (>=3.5)', 'B (3.0-3.5)', 'C (2.5-3.0)', 'D (2.0-2.5)', 'F (<2.0)']
PALETTE      = ['#38bdf8', '#4ade80', '#fbbf24', '#f87171', '#818cf8']


# ════════════════════════════════
#  1. LOAD DATA (or make synthetic)
# ════════════════════════════════
def load_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        print(f"Loaded CSV: {df.shape[0]} rows x {df.shape[1]} cols")
    else:
        print("CSV not found — generating synthetic data...")
        rng   = np.random.default_rng(42)
        n     = 2392
        study = rng.normal(10, 5, n).clip(0, 20)
        absent= rng.integers(0, 30, n).astype(float)
        par   = rng.integers(0, 5, n).astype(float)
        tutor = rng.integers(0, 2, n).astype(float)
        extra = rng.integers(0, 2, n).astype(float)
        gpa   = (0.35*(study/20)+0.25*(1-absent/30)+0.15*(par/4)+
                 0.10*tutor+0.08*extra+0.07*rng.uniform(0,1,n))*4.0
        gpa   = gpa.clip(0.5, 4.0).round(2)
        gc    = np.array([0 if g>=3.5 else 1 if g>=3.0 else
                          2 if g>=2.5 else 3 if g>=2.0 else 4 for g in gpa])
        df = pd.DataFrame({
            'Age': rng.integers(15,18,n).astype(float),
            'Gender': rng.integers(0,2,n).astype(float),
            'Ethnicity': rng.integers(0,4,n).astype(float),
            'ParentalEducation': par,
            'StudyTimeWeekly': study,
            'Absences': absent,
            'Tutoring': tutor,
            'ParentalSupport': par,
            'Extracurricular': extra,
            'Sports': rng.integers(0,2,n).astype(float),
            'Music': rng.integers(0,2,n).astype(float),
            'Volunteering': rng.integers(0,2,n).astype(float),
            'GPA': gpa,
            'GradeClass': gc,
        })
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"Synthetic dataset saved to {DATA_PATH}")
    return df


# ════════════════════════════════
#  2. PREPROCESS
# ════════════════════════════════
def preprocess(df):
    print("\n-- Preprocessing --")
    available = [c for c in FEATURES if c in df.columns]
    df = df[available + [TARGET]].copy()

    imp = SimpleImputer(strategy='mean')
    df[available] = imp.fit_transform(df[available])
    joblib.dump(imp, os.path.join(MODEL_DIR, 'imputer.pkl'))

    le = LabelEncoder()
    df[TARGET] = df[TARGET].astype(int)
    le.classes_ = np.array(GRADE_LABELS[:len(df[TARGET].unique())])

    X = df[available].values
    y = df[TARGET].values.astype(int)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    sc  = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    joblib.dump(sc,        os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(le,        os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    joblib.dump(available, os.path.join(MODEL_DIR, 'feature_names.pkl'))

    # dataset stats for /api/stats endpoint
    stats = {
        'n':            int(len(df)),
        'avg_gpa':      float(df['GPA'].mean()) if 'GPA' in df.columns else 2.98,
        'avg_study':    float(df['StudyTimeWeekly'].mean()),
        'avg_absences': float(df['Absences'].mean()),
        'pct_tutoring': float(df['Tutoring'].mean() * 100),
        'grade_dist':   df[TARGET].value_counts(normalize=True)
                          .sort_index().mul(100).round(1).to_dict(),
        'feature_names': available,
        'grade_labels':  GRADE_LABELS,
    }
    with open(os.path.join(MODEL_DIR, 'dataset_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"   Features : {available}")
    print(f"   Train    : {len(X_tr)}  |  Test : {len(X_te)}")
    return X_tr, X_te, y_tr, y_te, sc, le, available, df


# ════════════════════════════════
#  3. TRAIN ALL MODELS
# ════════════════════════════════
def train_all(X_tr, X_te, y_tr, y_te):
    print("\n-- Training models --")
    models = {
        'Random Forest': RandomForestClassifier(
            n_estimators=300, max_depth=20, min_samples_split=4,
            min_samples_leaf=2, class_weight='balanced',
            random_state=42, n_jobs=-1),
        'KNN (k=5)': KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
        'Logistic Regression': LogisticRegression(
            max_iter=1000, class_weight='balanced',
            random_state=42, solver='lbfgs', multi_class='auto'),
    }
    results = {}
    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        y_pred    = clf.predict(X_te)
        tr_acc    = accuracy_score(y_tr, clf.predict(X_tr))
        te_acc    = accuracy_score(y_te, y_pred)
        cv_scores = cross_val_score(clf, X_tr, y_tr, cv=5)
        results[name] = {
            'clf': clf, 'y_pred': y_pred,
            'train_acc': tr_acc, 'test_acc': te_acc,
            'cv_mean': cv_scores.mean(), 'cv_std': cv_scores.std(),
        }
        print(f"\n   {name}")
        print(f"     Train {tr_acc*100:.1f}%  Test {te_acc*100:.1f}%  CV {cv_scores.mean()*100:.1f}%")
        present = sorted(set(y_te) | set(y_pred))
        lbls    = [GRADE_LABELS[i] for i in present if i < len(GRADE_LABELS)]
        print(classification_report(y_te, y_pred, labels=present,
                                    target_names=lbls, zero_division=0))
    return results


# ════════════════════════════════
#  4. SAVE BEST MODEL
# ════════════════════════════════
def save_best(results):
    best_name = max(results, key=lambda k: results[k]['test_acc'])
    best      = results[best_name]
    joblib.dump(best['clf'], os.path.join(MODEL_DIR, 'best_model.pkl'))

    metrics = {
        'best_model': best_name,
        'train_acc':  round(best['train_acc']*100, 2),
        'test_acc':   round(best['test_acc'] *100, 2),
        'cv_mean':    round(best['cv_mean']  *100, 2),
        'cv_std':     round(best['cv_std']   *100, 2),
        'all_models': {k: round(v['test_acc']*100,2) for k,v in results.items()},
    }
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nBest model: {best_name}  ({best['test_acc']*100:.2f}% test accuracy)")
    print(f"Saved to ml/models/best_model.pkl")
    return best_name, best['test_acc']


# ════════════════════════════════
#  5. CHARTS
# ════════════════════════════════
def plot_confusion_matrix(results, y_te):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(7*n, 6))
    if n == 1: axes = [axes]
    fig.patch.set_facecolor('#0f172a')
    fig.suptitle('Confusion Matrices', color='white', fontsize=14, y=1.01)
    for ax, (name, res) in zip(axes, results.items()):
        present = sorted(set(y_te) | set(res['y_pred']))
        lbls    = [GRADE_LABELS[i] for i in present if i < len(GRADE_LABELS)]
        cm = confusion_matrix(y_te, res['y_pred'], labels=present)
        ax.set_facecolor('#0f172a')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=lbls, yticklabels=lbls,
                    linewidths=0.5, ax=ax, annot_kws={'color':'white','size':10})
        ax.set_title(f"{name}\nTest {res['test_acc']*100:.1f}%", color='white', fontsize=11)
        ax.set_xlabel('Predicted', color='white')
        ax.set_ylabel('Actual',    color='white')
        ax.tick_params(colors='white')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'confusion_matrix.png'),
                dpi=150, facecolor='#0f172a', bbox_inches='tight')
    plt.close()
    print("   Saved: confusion_matrix.png")


def plot_model_comparison(results):
    names = list(results.keys())
    x, w  = np.arange(len(names)), 0.26
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#0f172a')
    b1 = ax.bar(x-w, [r['train_acc']*100 for r in results.values()], w, label='Train',    color='#38bdf8', alpha=.85)
    b2 = ax.bar(x,   [r['test_acc'] *100 for r in results.values()], w, label='Test',     color='#4ade80', alpha=.85)
    b3 = ax.bar(x+w, [r['cv_mean']  *100 for r in results.values()], w, label='CV 5-fold',color='#fbbf24', alpha=.85,
                yerr=[r['cv_std']*100 for r in results.values()],
                capsize=4, error_kw={'ecolor':'#f87171','elinewidth':1.5})
    for bars in [b1,b2,b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, h+.5, f'{h:.1f}%',
                    ha='center', fontsize=8, color='white')
    ax.set_xticks(x); ax.set_xticklabels(names, color='white', fontsize=11)
    ax.set_ylim(0,115); ax.set_ylabel('Accuracy (%)', color='white')
    ax.set_title('Model Comparison', color='white', fontsize=13)
    ax.tick_params(colors='white'); ax.spines[:].set_edgecolor('#334155')
    ax.legend(fontsize=10, labelcolor='white', facecolor='#1e293b')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'model_comparison.png'),
                dpi=150, facecolor='#0f172a', bbox_inches='tight')
    plt.close()
    print("   Saved: model_comparison.png")


def plot_feature_importance(results, feature_names):
    clf = results['Random Forest']['clf']
    imp = clf.feature_importances_
    idx = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(12, 5))
    fig.patch.set_facecolor('#0f172a'); ax.set_facecolor('#0f172a')
    colors = (PALETTE*5)[:len(feature_names)]
    bars   = ax.bar(range(len(feature_names)), imp[idx],
                    color=[colors[i] for i in range(len(feature_names))],
                    edgecolor='#1e293b')
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in idx],
                       rotation=40, ha='right', color='white', fontsize=9)
    for b, v in zip(bars, imp[idx]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+.002,
                f'{v:.3f}', ha='center', fontsize=7.5, color='#94a3b8')
    ax.set_ylabel('Importance Score', color='white')
    ax.set_title('Feature Importance — Random Forest', color='white', fontsize=12)
    ax.tick_params(colors='white'); ax.spines[:].set_edgecolor('#334155')
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'feature_importance.png'),
                dpi=150, facecolor='#0f172a', bbox_inches='tight')
    plt.close()
    print("   Saved: feature_importance.png")


def plot_grade_distribution(df):
    grade_map = {0:'A', 1:'B', 2:'C', 3:'D', 4:'F'}
    counts    = df[TARGET].map(grade_map).value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.patch.set_facecolor('#0f172a')
    fig.suptitle('Grade Distribution in Kaggle Dataset', color='white', fontsize=13, y=1.01)
    for ax in axes: ax.set_facecolor('#0f172a')
    bars = axes[0].bar(counts.index, counts.values,
                       color=PALETTE[:len(counts)], edgecolor='#1e293b', linewidth=1)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                     str(val), ha='center', fontweight='bold', color='white', fontsize=10)
    axes[0].set_title('Count per Grade', color='white', fontsize=11)
    axes[0].set_xlabel('Grade', color='white'); axes[0].set_ylabel('Count', color='white')
    axes[0].tick_params(colors='white'); axes[0].spines[:].set_edgecolor('#334155')
    axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                colors=PALETTE[:len(counts)], startangle=90,
                wedgeprops={'linewidth':1.5,'edgecolor':'#0f172a'},
                textprops={'color':'white'})
    axes[1].set_title('Grade Proportions', color='white', fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, 'grade_distribution.png'),
                dpi=150, facecolor='#0f172a', bbox_inches='tight')
    plt.close()
    print("   Saved: grade_distribution.png")


# ════════════════════════════════
#  MAIN
# ════════════════════════════════
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  BrainBloom — ML Training Pipeline")
    print("="*50)

    df                                         = load_data()
    X_tr, X_te, y_tr, y_te, sc, le, feat, df  = preprocess(df)
    results                                    = train_all(X_tr, X_te, y_tr, y_te)
    best_name, best_acc                        = save_best(results)

    print("\n-- Generating charts --")
    plot_confusion_matrix(results, y_te)
    plot_model_comparison(results)
    plot_feature_importance(results, feat)
    plot_grade_distribution(df)

    print(f"\n{'='*50}")
    print(f"  DONE! Best: {best_name}  ({best_acc*100:.2f}% test accuracy)")
    print(f"  Models  →  ml/models/")
    print(f"  Charts  →  ml/charts/")
    print(f"  Run next: python app.py")
    print("="*50)
