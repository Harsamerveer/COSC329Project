COSC 329 Final Project - Predicting At-Risk Students at Midterm (OULAD)
Author: Harsamerveer Singh

1. Project Overview
This project predicts whether online students are at risk of failing or withdrawing by the 50% midterm point of their course, using the Open University Learning Analytics Dataset (OULAD).

Target variable: 1 = At-Risk (Fail or Withdrawn), 0 = Not At-Risk (Pass or Distinction).

3. Project & Bug Status
- Status: Complete. All three pipeline scripts run end-to-end and export the summary CSVs and charts.
- Known issues / notes:
  - The raw studentVle.csv file is very large, so step2_build_features.py reads it in 1,000,000-row chunks to avoid memory issues.
  - In step3_train_models.py, DEMO_MODE is currently set to True so it runs a quick 1-trial x 5-fold CV in ~15 seconds for live demo purposes. Change DEMO_MODE = False at the top of the file to reproduce the full 25-trial x 10-fold CV results from the report (this takes a few minutes).
  - The "10-20" IMD band in the raw OULAD data is missing a "%" sign; this is cleaned automatically in step2.

3. File Structure
- step1_audit.py: Checks the 7 raw OULAD CSV files in data/ for row counts, columns, and missing values.
- step2_build_features.py: Filters out students who dropped before the 50% midterm cut-off, chunks studentVle.csv, engineers 33 features (clicks, forums, early assessments, demographics, course modules), and saves data/features_midterm.csv.
- step3_train_models.py: Runs repeated stratified k-fold CV with StandardScaler and SMOTE inside an imblearn Pipeline across 5 models (XGBoost, Random Forest, Logistic Regression, Linear SVM, Naive Bayes). Saves metrics CSVs, bar chart, and ROC curve to results/, and prints sample holdout predictions.
- data/: Folder where the 7 raw OULAD CSV files and the generated features_midterm.csv go.
- results/: Output folder containing all_fold_scores.csv, model_metrics_summary.csv, metrics_comparison.png, and roc_curves.png.
- Results.docx: Saved copy of terminal outputs and benchmark results.

4. Dataset
Open University Learning Analytics Dataset (OULAD)
Download link: https://analyse.kmi.open.ac.uk/open_dataset
(Also available on UCI: https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)
Place all 7 CSV files (courses.csv, studentInfo.csv, studentRegistration.csv, assessments.csv, studentAssessment.csv, vle.csv, studentVle.csv) inside the data/ folder before running.

5. How to Run
Requires Python 3 with the following packages:
pip install numpy pandas scikit-learn imbalanced-learn xgboost matplotlib

Run the scripts in order from the project root folder:
1. python step1_audit.py
2. python step2_build_features.py
3. python step3_train_models.py

6. Testing & Validation Criteria
- Data integrity checks: Verified 24,601 active students remain after filtering out 7,992 pre-midterm dropouts (out of 32,593 total), 33 numeric features generated, and 0 missing values left in features_midterm.csv.
- Model evaluation criteria: 25-trial x 10-fold repeated stratified cross-validation (250 test folds per model) measured on Precision, Recall, F1-Score, and ROC-AUC.
- Holdout test: 80/20 stratified train-test split used to verify ROC-AUC (~0.90 for top 4 models) and check sample student predictions (correct catches, correct passes, false alarms, and missed late drops).

7. Generative AI Disclosure
In accordance with the course policy on Generative AI, Google Gemini was used to assist in writing and structuring the Python scripts for data preprocessing, feature engineering, and model evaluation.

All methodological decisions:
Including the 50% midterm cut-off, feature selection, handling of class imbalance via SMOTE inside cross-validation folds, and model selection were directed, reviewed, and verified by the author. All outputs, metrics, and visualizations were independently run, tested, and interpreted for the final presentation and report.
