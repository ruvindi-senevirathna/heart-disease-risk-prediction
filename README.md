# Heart Disease Risk Prediction

Data preprocessing, exploratory analysis and a six-model comparison for predicting heart disease, built for **SLIIT IT2011: Artificial Intelligence and Machine Learning** (group of six, one model each).

**Tools:** Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Jupyter.

## The headline finding

The group was assigned a **10,000-record** Kaggle dataset (21 columns). After a full preprocessing pipeline, **all six models stalled at the majority-class baseline**: 78-80% accuracy, which is what you get by almost always predicting "No", ROC-AUC around 0.5 (0.49 to 0.52), and recall for the "Yes" class between 0% and 2%.

Rather than present an 80% accuracy as a success, the group repeated the modelling on a second, **918-record clinical dataset** (age, sex, chest pain type, resting BP, cholesterol, max heart rate, ST slope and so on), where the same workflow produced useful models.

> Interpretation: on the assigned dataset, the features carried little detectable signal for the target. I have not investigated the cause (for example synthetic data or label noise), so this is an observation, not a proven explanation.

## Results on the clinical dataset (20% held-out test set, n = 184)

| Model | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **SVM (RBF), my model** | **0.891** | 0.880 | **0.931** | **0.905** |
| k-Nearest Neighbours | 0.891 | 0.902 | 0.902 | 0.902 |
| Random Forest | 0.886 | 0.879 | 0.922 | 0.900 |
| Logistic Regression | 0.880 | 0.877 | 0.912 | 0.894 (AUC 0.921) |
| Decision Tree | 0.826 | 0.843 | 0.843 | 0.843 |
| MLP (neural network) | 0.826 | 0.850 | 0.833 | 0.842 |

Recall matters most in a screening setting, because a missed positive is costlier than a false alarm. My SVM had the highest recall and F1 of the six models.

### My part

- **Preprocessing:** outlier detection and capping with the IQR rule across nine numeric clinical columns. Values were **capped, not dropped**, because an extreme reading usually reflects a genuinely high-risk patient rather than a data error.
- **Modelling (SVM):** five variants (linear and RBF kernels; C = 0.1, 1, 10; gamma = scale / auto) tuned with `GridSearchCV` on 5-fold stratified cross-validation, with the test set held out until the final evaluation. Best variant: RBF, C = 1, gamma = scale (CV accuracy 0.861, test accuracy 0.891).
- **Limitations noted in the notebook:** small dataset, results vary with the split, and accuracy alone does not capture clinical risk.

## Repository structure

```
01_preprocessing/            six member notebooks + group_pipeline.ipynb, EDA charts, run log
02_modelling/
  assigned_dataset_10k/      six model notebooks on the assigned dataset (baseline-level results)
  clinical_dataset_918/      six model notebooks on the clinical dataset + confusion matrices
data/README.md               where to get the datasets (not committed)
```

## Preprocessing pipeline (six steps)

1. Missing data handling: explicit "None" category for alcohol, mode for categoricals, median for numerics
2. Categorical encoding: binary and ordinal encodings
3. Outlier capping: IQR (Q1 - 1.5 x IQR, Q3 + 1.5 x IQR)
4. Feature engineering: `Risk Factor Count` (sum of six binary risk flags)
5. Normalisation: Min-Max scaling to [0, 1]
6. Feature selection and PCA: analysis step to inform modelling

## Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Download the datasets (see [`data/README.md`](data/README.md)) and place the processed CSV where each notebook expects it (`data/processed/`, or next to the notebook). Each notebook's loader cell lists the paths it checks.

## Team

Bandara J.M.O.N (missing data), Meewathura I.N (encoding), **Senevirathna B.S.M.R.S (outliers, SVM)**, Dayananda H.D.B.P (feature engineering, MLP), Ranatunga Y.U.K (normalisation, KNN), Herathnayake H.M.D.L (feature selection and PCA, decision tree). Random Forest and Logistic Regression were built by Bandara and Meewathura respectively.

## License

Code: MIT, see [LICENSE](LICENSE). Datasets belong to their original publishers.
