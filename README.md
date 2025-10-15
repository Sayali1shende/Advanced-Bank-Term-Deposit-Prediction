# Advanced-Bank-Term-Deposit-Prediction
Predicting bank term deposit subscriptions using machine learning and data analysis.

# Overview

This project analyzes customer behavior to determine whether a client will subscribe to a term deposit offered by a bank.
The notebook demonstrates a full supervised machine learning workflow — from data cleaning and preprocessing to model building, evaluation, and interpretation.

# Project Files
File	Description
Advanced_bank_term_deposit.ipynb	Jupyter Notebook containing data analysis, preprocessing, and model training.
data.csv	Raw dataset used for model building.
bank_predictions.csv	Predicted outputs generated from the model.
README.md	Project documentation.

# Dataset Overview

Source: Bank Marketing Dataset (inspired by UCI repository)
Target column: y (converted to binary as y_bin)
| Feature                                                                 | Description                                     |
| ----------------------------------------------------------------------- | ----------------------------------------------- |
| `age`                                                                   | Client’s age                                    |
| `job`                                                                   | Type of job (admin, technician, services, etc.) |
| `marital`                                                               | Marital status                                  |
| `education`                                                             | Education level                                 |
| `balance`                                                               | Yearly average account balance                  |
| `housing`                                                               | Has housing loan (yes/no)                       |
| `loan`                                                                  | Has personal loan (yes/no)                      |
| `contact`                                                               | Communication type                              |
| `day`, `month`, `duration`, `campaign`, `pdays`, `previous`, `poutcome` | Campaign-related attributes                     |
| `y`                                                                     | Whether the client subscribed to a term deposit |
| `y_bin`                                                                 | Binary encoded target (`yes` → 1, `no` → 0)     |

# Workflow Summary
1️.Data Loading and Preprocessing

Imported CSV using Pandas

Checked for missing values

Converted categorical values to numeric using LabelEncoder / OneHotEncoder

Standardized numerical columns using StandardScaler


2️.Exploratory Data Analysis (EDA)

Used Seaborn and Matplotlib for:

Distribution of numeric variables

Relationship between job, education, and deposit subscription

Correlation heatmap


3️.Feature Engineering
Created binary column y_bin from the target

Split dataset into training and testing sets



4️.Model Building

Two models were trained:

Logistic Regression

Random Forest Classifier

Each model was trained using a Pipeline that handled:

Missing values (via SimpleImputer)

Encoding (via OneHotEncoder)

Scaling (via StandardScaler)



5️.Model Evaluation

Evaluated using:

Accuracy

Precision, Recall, F1-Score

ROC-AUC Score

Confusion Matrix

ROC Curve Visualization

# Example code used:
print(classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_pred))

6️.Results Export

Predictions were saved as:
pred_df.to_csv("bank_predictions.csv", index=False)

# Model Performance (example results)
Model	Accuracy	ROC-AUC
Logistic Regression	~87%	~0.89
Random Forest	~91%	~0.93

(Replace with your actual notebook results if different)

# Technologies Used

Python (Pandas, NumPy, Scikit-learn)

Matplotlib, Seaborn

Jupyter Notebook (Google Colab)

# Future Improvements

Use GridSearchCV for hyperparameter tuning

Add XGBoost or CatBoost models

Build a Streamlit web dashboard for predictions

 Author

Sayali Shende
Aspiring Data Analyst | Python | SQL | Power BI | Machine Learning
[http://www.linkedin.com/in/sayali-shende-a17633252]





