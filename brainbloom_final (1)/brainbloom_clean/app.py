# app.py  (project root — run with: python app.py)
import os, json
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

ROOT      = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT, 'ml', 'models')
CHART_DIR = os.path.join(ROOT, 'ml', 'charts')

GRADE_LABELS  = ['A (>=3.5)','B (3.0-3.5)','C (2.5-3.0)','D (2.0-2.5)','F (<2.0)']
GRADE_LETTERS = ['A','B','C','D','F']

def load_artifacts():
    A = {}
    needed = {
        'model':'best_model.pkl','scaler':'scaler.pkl','imputer':'imputer.pkl',
        'features':'feature_names.pkl','stats':'dataset_stats.json','metrics':'metrics.json',
    }
    for key, fname in needed.items():
        path = os.path.join(MODEL_DIR, fname)
        if os.path.exists(path):
            if fname.endswith('.json'):
                with open(path) as f: A[key] = json.load(f)
            else: A[key] = joblib.load(path)
    return A

A = load_artifacts()

@app.route('/')
def index():
    return send_from_directory(ROOT, 'index.html')

@app.route('/api/status')
def status():
    ready   = all(k in A for k in ['model','scaler','imputer'])
    metrics = A.get('metrics', {})
    return jsonify({
        'ready': ready,
        'message': 'Model loaded and ready.' if ready else 'Run: python ml/train.py',
        'best_model': metrics.get('best_model','Unknown'),
        'test_acc':   metrics.get('test_acc', 0),
        'all_models': metrics.get('all_models', {}),
    })

@app.route('/api/classify', methods=['POST'])
def classify():
    if 'model' not in A:
        return jsonify({'error':'Model not trained. Run: python ml/train.py'}), 503

    data          = request.get_json(force=True)
    age           = int(  data.get('age',           10))
    logic_pct     = float(data.get('logic_pct',     50))
    attention_pct = float(data.get('attention_pct', 50))
    overall       = float(data.get('overall',       50))

    study_time    = round(2  + (logic_pct     / 100) * 18, 1)
    absences      = round(28 - (attention_pct / 100) * 25)
    tutoring      = 1 if overall >= 60 else 0
    parental_supp = min(4, round((overall / 100) * 4))
    extracurr     = 1 if logic_pct >= 55 else 0
    gpa_est       = round(1.0 + (overall / 100) * 3.0, 2)

    features_used = A.get('features', [
        'Age','Gender','Ethnicity','ParentalEducation','StudyTimeWeekly',
        'Absences','Tutoring','ParentalSupport','Extracurricular',
        'Sports','Music','Volunteering','GPA'
    ])
    defaults = {
        'Age':age,'Gender':0,'Ethnicity':0,'ParentalEducation':2,
        'StudyTimeWeekly':study_time,'Absences':absences,'Tutoring':tutoring,
        'ParentalSupport':parental_supp,'Extracurricular':extracurr,
        'Sports':0,'Music':0,'Volunteering':0,'GPA':gpa_est,
    }
    raw     = np.array([[defaults.get(f, 0) for f in features_used]])
    imputed = A['imputer'].transform(raw)
    scaled  = A['scaler'].transform(imputed)

    pred_idx   = int(A['model'].predict(scaled)[0])
    pred_proba = A['model'].predict_proba(scaled)[0].tolist()
    n_cls      = len(pred_proba)

    pred_letter = GRADE_LETTERS[pred_idx] if pred_idx < len(GRADE_LETTERS) else '?'
    pred_label  = GRADE_LABELS[pred_idx]  if pred_idx < len(GRADE_LABELS)  else 'Unknown'
    probabilities = {
        GRADE_LETTERS[i]: round(pred_proba[i]*100, 1)
        for i in range(min(n_cls, len(GRADE_LETTERS)))
    }

    thresh = {6:(12,18),7:(14,21),8:(16,24),9:(18,27),
              10:(20,30),11:(22,33),12:(24,36)}
    t          = thresh.get(age, (20,30))
    est_min    = round((attention_pct/100)*t[1], 1)
    att_status = (
        'below_threshold' if est_min < t[0] else
        'borderline'      if est_min < t[0]+(t[1]-t[0])*0.25 else
        'normal'
    )

    stats      = A.get('stats', {})
    comparison = {
        'study_time':    {'you':study_time,  'avg':stats.get('avg_study',9.77),'unit':'hrs/wk'},
        'absences':      {'you':absences,     'avg':stats.get('avg_absences',14.5),'unit':'days'},
        'est_gpa':       {'you':gpa_est,      'avg':stats.get('avg_gpa',2.98),'unit':''},
        'attention_idx': {'you':round(attention_pct/100,2),'avg':0.50,'unit':''},
    }

    archetypes = [
        {'name':'Aiden', 'gpa':3.85,'study':14,'abs':3, 'grade':'A','note':'High study, low absences'},
        {'name':'Priya', 'gpa':3.61,'study':12,'abs':5, 'grade':'A','note':'Consistent effort'},
        {'name':'Marcus','gpa':3.12,'study':10,'abs':8, 'grade':'B','note':'Average study, sports'},
        {'name':'Lila',  'gpa':3.30,'study':11,'abs':6, 'grade':'B','note':'Tutored, moderate effort'},
        {'name':'Omar',  'gpa':2.75,'study':7, 'abs':12,'grade':'C','note':'Below-avg study'},
        {'name':'Chloe', 'gpa':2.60,'study':8, 'abs':10,'grade':'C','note':'Limited study time'},
        {'name':'Dev',   'gpa':2.25,'study':5, 'abs':18,'grade':'D','note':'Low engagement'},
        {'name':'Ethan', 'gpa':3.92,'study':16,'abs':2, 'grade':'A','note':'Top performer'},
        {'name':'Sofia', 'gpa':2.88,'study':9, 'abs':7, 'grade':'C','note':'Average, no tutoring'},
        {'name':'Zara',  'gpa':1.90,'study':4, 'abs':22,'grade':'F','note':'Attendance issues'},
    ]
    def dist(a):
        return abs(gpa_est-a['gpa'])/4 + abs(study_time-a['study'])/18 + abs(absences-a['abs'])/25
    nearest = sorted(archetypes, key=dist)[:3]

    recs = []
    if att_status in ('below_threshold','borderline') or attention_pct < 60:
        recs += [
            {'title':'Simon Says',       'reason':'Trains attention sequencing','skill':'focus', 'icon':'🟢'},
            {'title':'Maze Runner',      'reason':'Sustained focus training',   'skill':'focus', 'icon':'🌀'},
            {'title':'Attention Training','reason':'Science-backed techniques', 'skill':'focus', 'icon':'👁️'},
        ]
    if logic_pct < 65:
        recs += [
            {'title':'Pattern Puzzles',  'reason':'Trains logical sequencing',  'skill':'logic', 'icon':'🔢'},
            {'title':'Number Sort',      'reason':'Builds reasoning speed',     'skill':'logic', 'icon':'⬆️'},
            {'title':'Number Patterns',  'reason':'Core logic topic',           'skill':'logic', 'icon':'📚'},
        ]
    if not recs:
        recs = [
            {'title':'Memory Match',     'reason':'Strengthen working memory',  'skill':'memory','icon':'🃏'},
            {'title':'Advanced Patterns','reason':'Keep pushing logic skills',  'skill':'logic', 'icon':'🔢'},
            {'title':'Brain Science',    'reason':'Learn about your brain',     'skill':'memory','icon':'🌍'},
        ]

    return jsonify({
        'predicted_grade':  pred_letter,
        'predicted_label':  pred_label,
        'probabilities':    probabilities,
        'est_gpa':          gpa_est,
        'logic_pct':        logic_pct,
        'attention_pct':    attention_pct,
        'overall':          overall,
        'attention':        {
            'est_focus_min':est_min,'threshold_min':t[0],
            'threshold_max':t[1],'status':att_status,'age':age,
            'gap':max(0,round(t[0]-est_min,1)),
        },
        'comparison':       comparison,
        'nearest_students': nearest,
        'recommendations':  recs[:6],
        'dataset_n':        stats.get('n', 2392),
        'model_used':       type(A['model']).__name__,
    })

@app.route('/api/stats')
def get_stats():
    if 'stats' not in A:
        return jsonify({'error':'No stats. Run: python ml/train.py'}), 503
    return jsonify(A['stats'])

@app.route('/api/charts')
def list_charts():
    if not os.path.isdir(CHART_DIR):
        return jsonify({'charts':[]})
    return jsonify({'charts': sorted(f for f in os.listdir(CHART_DIR) if f.endswith('.png'))})

@app.route('/api/charts/<filename>')
def serve_chart(filename):
    return send_from_directory(CHART_DIR, filename)

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  BrainBloom Flask Server")
    print("  http://127.0.0.1:5000")
    print("="*50)
    m = A.get('metrics', {})
    if 'model' in A:
        print(f"  Model     : {m.get('best_model','?')}")
        print(f"  Test acc  : {m.get('test_acc','?')}%")
    else:
        print("  WARNING: No model found. Run: python ml/train.py")
    print()
    app.run(debug=True, port=5000)
