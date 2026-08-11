This folder is auto-created when you run: python ml/train.py

It will contain:
  best_model.pkl       - Trained Random Forest model
  scaler.pkl           - StandardScaler (fitted on training data)
  imputer.pkl          - SimpleImputer for missing values
  label_encoder.pkl    - LabelEncoder for grade classes
  feature_names.pkl    - List of feature column names
  metrics.json         - Accuracy scores for all 3 models
  dataset_stats.json   - Dataset statistics (used by /api/stats)
