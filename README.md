# Titanic Survival Prediction Using Machine Learning
A concise notebook-based project demonstrating data exploration, preprocessing, and binary classification to predict passenger survival on the Titanic.

---

## Project Overview
The Titanic Survival Prediction problem is a binary classification task: predict whether a passenger survived the 1912 Titanic sinking based on passenger features. This problem is widely used for learning and demonstrating practical machine learning workflows.

Why it matters:
- Teaches core ML concepts: EDA, preprocessing, model training and evaluation.
- Illustrates handling real-world data issues (missing values, categorical encoding).
What this project accomplishes:
- Performs exploratory data analysis (visualizations).
- Cleans and engineers features from the Kaggle Titanic dataset.
- Trains and evaluates classification models to predict `Survived`.
Machine learning objective: Binary classification (Survived = 0 or 1).

---

## Features
- Data loading from titanic.csv
- Exploratory Data Analysis (EDA) with plots:
  - Count plots for `Pclass`, `Sex`, `SibSp`, `Parch`
  - Histograms for `Age` and `Fare`
  - Boxplot of `Age` by `Sex`
  - Missing-values heatmap
- Data preprocessing:
  - Drop unused columns (`Cabin`, `Name`, `Ticket`, `Embarked`, `PassengerId`)
  - Missing value handling for `Age` (filled using mean)
  - Categorical encoding of `Sex` → binary `male` column
- Train/test split (80/20) with `sklearn.model_selection.train_test_split`
- Model training:
  - Logistic Regression (`sklearn.linear_model.LogisticRegression`)
  - Multinomial Naive Bayes (`sklearn.naive_bayes.MultinomialNB`)
- Model evaluation:
  - Confusion matrix (visualized with seaborn heatmap)
  - Classification report (`precision`, `recall`, `f1-score`)
- Notebook-first workflow (interactive exploration & modeling)

---

## Tech Stack
- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- jupyterthemes
- scikit-learn
- Jupyter Notebook

---

## Project Structure
```
Titanic-Survival-Prediction-Using-Machine-Learning/
│
├── titanic.csv
├── titanic.ipynb
├── titanic.executed.ipynb
└── README.md
```

---

## Dataset
- Source: Kaggle Titanic dataset (https://www.kaggle.com/c/titanic) — copy included as titanic.csv.
- Number of samples: 891 rows (passengers).
- Columns / features:
  - `PassengerId`, `Survived` (target), `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
- Target variable: `Survived` (0 = no, 1 = yes)
- Missing values observed: `Cabin` extensively missing; some missing values in `Age`; occasional missing `Embarked`.
- Preprocessing performed (see next section).

---

## Data Preprocessing (as implemented)
- Removed columns considered unnecessary or too sparse:
  - Dropped `Cabin`, `Name`, `Ticket`, `Embarked`, `PassengerId`.
- Missing value handling:
  - `Age` missing values filled with the column mean (`t_df['Age'].fillna(t_df['Age'].mean())`).
- Encoding:
  - `Sex` encoded via `pd.get_dummies(..., drop_first=True)` and the resulting binary column `male` concatenated to the DataFrame.
- Feature selection / final features:
  - Model input `X` constructed by dropping `Survived` from the processed DataFrame. Typical feature order used in the notebook: `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `male`.
- Train/test split:
  - `train_test_split(X, y, test_size=0.2, random_state=10)`
- Notes:
  - No feature scaling was applied in the notebook.
  - No cross-validation or hyperparameter tuning implemented (single split + single model fit).

---

## Exploratory Data Analysis (EDA)
The notebook produces the following visualizations (created with Matplotlib / Seaborn):
- Missing-values heatmap (shows where data is null)
- Count plots:
  - `Pclass` distribution and `Pclass` vs `Survived`
  - `SibSp` distribution and `SibSp` vs `Survived`
  - `Parch` distribution and `Parch` vs `Survived`
  - `Sex` distribution and `Sex` vs `Survived`
- Histograms:
  - `Age` histogram
  - `Fare` histogram
- Boxplot:
  - `Age` distribution by `Sex`
- Confusion matrix heatmaps for model evaluation

(If you want these plots embedded into the README, add exported images to an `images/` folder and I will embed them here.)

---

## Machine Learning Pipeline (workflow)
1. Load dataset (titanic.csv) into a pandas DataFrame.
2. Perform EDA and visualize distributions, relationships, and missingness.
3. Drop sparse or non-predictive columns (`Cabin`, `Name`, `Ticket`, `Embarked`, `PassengerId`).
4. Fill missing `Age` values with the mean age.
5. Encode `Sex` into a binary column (`male`).
6. Build feature matrix `X` and target vector `y`.
7. Split data: 80% train, 20% test (`random_state=10`).
8. Train models (Logistic Regression, Multinomial Naive Bayes).
9. Predict using the test set and evaluate with confusion matrix and classification report.

---

## Models Implemented
- Logistic Regression
  - Why selected: Standard baseline linear classifier for binary classification; interpretable coefficients and fast training.
  - Advantages: Robust baseline, works well when classes are linearly separable or approximately so.
  - Important parameters used: `LogisticRegression(random_state=0)` (default solver and hyperparameters in the notebook).
- Multinomial Naive Bayes (MultinomialNB)
  - Why selected: Lightweight probabilistic classifier that can sometimes work well on discrete/count features.
  - Advantages: Fast to train, low variance, simple baseline.
  - Important parameters used: defaults from `sklearn.naive_bayes.MultinomialNB()` in the notebook.

Model comparison: the notebook trains both models sequentially and prints evaluation outputs (confusion matrix + classification report). The project does not persist trained model files to disk.

---

## Model Evaluation
Evaluation methods used in the notebook:
- Confusion matrix (visualized using seaborn heatmap)
- Classification report (precision, recall, f1-score, support) via `sklearn.metrics.classification_report`

Note: The notebook prints classification reports for the test set for both Logistic Regression and MultinomialNB. No consolidated numerical summary table is saved to disk in the repository.

---

## Results
The notebook produces:
- Confusion matrices (plotted) for each evaluated model
- Classification reports printed to the notebook output

(Exact numeric scores are shown in the notebook outputs. To include a results table here, run the notebook and paste the printed metrics or let me extract them programmatically and I will update this README.)

---

## Installation
Clone the repository and install dependencies.

```bash
git clone https://github.com/MuhammadSaad1424/Titanic-Survival-Prediction-Using-Machine-Learning.git
cd Titanic-Survival-Prediction-Using-Machine-Learning
```

Install required Python packages (no `requirements.txt` present; install from imports used in the notebook):

```bash
pip install pandas numpy matplotlib seaborn jupyter jupyterthemes scikit-learn
```

(Optional) Create a virtual environment before installing:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn jupyter jupyterthemes scikit-learn
```

---

## Usage
Run the interactive notebook:

```bash
jupyter notebook titanic.ipynb
```

Open the notebook in your browser and run cells top-to-bottom to reproduce the EDA, preprocessing, model training, and evaluation.

Alternatively, open titanic.executed.ipynb to see an executed history with outputs (if present).

---

## Example Prediction (based on notebook workflow)
The notebook trains a model in-memory as `classifier`. Example predicting survival for a single passenger (feature order: `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `male`):

```python
import numpy as np

# Example: third-class, 22 years old, 1 sibling/spouse, 0 parents/children, fare 7.25, male = 1
sample = np.array([[3, 22.0, 1, 0, 7.25, 1]])
prediction = classifier.predict(sample)   # classifier is the trained model in the notebook
print("Predicted Survived:", int(prediction[0]))  # 0 = not survived, 1 = survived
```

Note: The above assumes you run the notebook and the `classifier` object exists in the kernel.


## License
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

(The full MIT text above is the standard license for this repository.)

---

## Author
- Name: Muhammad Saad
- LinkedIn: https://www.linkedin.com/in/muhammadsaad1424/
- GitHub: https://github.com/MuhammadSaad1424
- Email: khawajasaad1424@gmail.com
