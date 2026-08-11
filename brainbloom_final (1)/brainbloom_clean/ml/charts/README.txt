This folder is auto-created when you run: python ml/train.py

It will contain:
  confusion_matrix.png    - Confusion matrices for all 3 models
  model_comparison.png    - Train/Test/CV accuracy bar chart
  feature_importance.png  - Which features predict grade best
  grade_distribution.png  - Grade distribution in the dataset

These charts are served by Flask at /api/charts/<filename>
and displayed in the platform under the "ML Charts" tab.
