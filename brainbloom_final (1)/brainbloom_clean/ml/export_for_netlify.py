# ml/export_for_netlify.py
# Netlify cannot run Flask/scikit-learn, so this exports the trained model to
# JSON for the function in netlify/functions/api. Re-run after ml/train.py:
#   python ml/export_for_netlify.py
import os, json
import joblib

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'ml', 'models')
OUT       = os.path.join(ROOT, '..', '..', 'netlify', 'functions', 'api', 'model.json')

load = lambda f: joblib.load(os.path.join(MODEL_DIR, f))
def load_json(f):
    with open(os.path.join(MODEL_DIR, f)) as fh: return json.load(fh)

model, scaler = load('best_model.pkl'), load('scaler.pkl')
if type(model).__name__ != 'RandomForestClassifier':
    raise SystemExit(f'Only RandomForestClassifier is supported, got {type(model).__name__}')

trees = []
for est in model.estimators_:
    t = est.tree_
    # Leaves have feature -2. "value" holds an index into "leaves".
    leaves, leaf_idx = [], []
    for i in range(t.node_count):
        if t.children_left[i] == -1:
            v = t.value[i][0]
            leaf_idx.append(len(leaves))
            leaves.append((v / v.sum()).tolist())
        else:
            leaf_idx.append(-1)
    trees.append({
        'feature': t.feature.tolist(), 'threshold': t.threshold.tolist(),
        'left': t.children_left.tolist(), 'right': t.children_right.tolist(),
        'leaf': leaf_idx, 'leaves': leaves,
    })

with open(OUT, 'w') as f:
    json.dump({
        'model_used': type(model).__name__,
        'classes':  model.classes_.tolist(),
        'features': list(load('feature_names.pkl')),
        'mean':     scaler.mean_.tolist(),
        'scale':    scaler.scale_.tolist(),
        'trees':    trees,
        'stats':    load_json('dataset_stats.json'),
        'metrics':  load_json('metrics.json'),
    }, f, separators=(',', ':'))
print(f'Saved {os.path.normpath(OUT)} ({os.path.getsize(OUT)/1e6:.1f} MB)')
