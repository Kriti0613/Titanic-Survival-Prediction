# Titanic Survival Prediction

An exploratory data analysis and data preprocessing project using the Titanic passenger dataset, focused on preparing structured data for machine learning applications.

## Project Overview

The sinking of the RMS Titanic is one of the most widely studied datasets in data science. This project explores passenger information and develops a structured preprocessing workflow to prepare the data for a machine learning classification task.

The primary objective is to predict passenger survival (`Survived`) using demographic and travel-related features.

**Current project focus:** Data inspection, preprocessing, missing-value treatment, categorical encoding, and numerical feature preparation.

## Dataset

- **Source:** [Titanic Dataset – Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset)
- **Task:** Binary Classification
- **Target Variable:** `Survived`
  - `0` – Did not survive
  - `1` – Survived

### Key Features

| Feature | Description |
|---|---|
| PassengerId | Unique passenger identifier |
| Pclass | Passenger ticket class |
| Name | Passenger name |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Ticket | Ticket number |
| Fare | Passenger fare |
| Cabin | Cabin identifier |
| Embarked | Port of embarkation |
| Survived | Survival outcome (target) |

## Technical Stack

- **Python**
- **Pandas & NumPy** – Data manipulation and numerical operations
- **Matplotlib & Seaborn** – Data visualization and exploratory analysis
- **Scikit-learn** – Data preprocessing and feature transformation

## Workflow

The project follows a structured machine learning preprocessing workflow:

1. **Data Loading & Inspection**
   - Loading the dataset using Pandas.
   - Examining data dimensions, feature types and statistical summaries.
   - Identifying missing values and duplicate records.

2. **Exploratory Data Analysis**
   - Understanding numerical and categorical feature distributions.
   - Identifying potential outliers.
   - Examining correlations and feature relationships.

3. **Missing Value Treatment**
   - Numerical feature imputation using median values.
   - Categorical feature imputation using the most frequent value or a constant placeholder, where appropriate.

4. **Categorical Feature Encoding**
   - Converting categorical variables into numerical representations.
   - Applying appropriate encoding techniques.

5. **Numerical Feature Scaling**
   - Applying standardization or normalization where required.
   - Preparing numerical features for scale-sensitive machine learning algorithms.

6. **Preprocessing Pipeline**
   - Using Scikit-learn's `SimpleImputer`, `ColumnTransformer` and `Pipeline`.
   - Maintaining consistent transformations across training and validation data.
   - Preventing data leakage by fitting preprocessing transformations only on training data.

## Repository Structure

```text
Titanic-Survival-Prediction/
│
├── Titanic_Survival_Prediction/
│   └── preprocessing.ipynb
│
└── README.md
```

*The notebook filename and directory structure can be adjusted to match the actual repository.*

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Kriti0613/Titanic-Survival-Prediction.git
```

Install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset) and place the CSV in the appropriate working directory.

Open the notebook:

```bash
jupyter notebook
```

## Project Status

**Current Stage:** Data preprocessing.

The repository currently focuses on building a reliable preprocessing foundation. Model development, classification experiments, performance evaluation and survival prediction are potential next stages.

## Learning Objectives

- Developing a systematic approach to data preprocessing.
- Understanding missing-data treatment and feature transformation.
- Applying Scikit-learn preprocessing utilities.
- Building reusable preprocessing pipelines.
- Understanding the importance of preventing data leakage in machine learning workflows.

## Author

**Kriti**

GitHub: [@Kriti0613](https://github.com/Kriti0613)
