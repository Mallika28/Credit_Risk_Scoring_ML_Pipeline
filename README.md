`# Credit Risk Scoring & Customer Segmentation
_End-to-End Machine Learning Project_

This repository presents a complete machine learning solution for **credit risk assessment and customer segmentation** using real-world financial datasets.  
The project is designed to demonstrate both **analytical depth** and **engineering best practices** followed in industry-level data science projects.

---

## Project Motivation

Financial institutions need reliable models to:
- Evaluate customer creditworthiness
- Reduce loan default risk
- Identify customer behavior patterns for targeted marketing

This project solves these problems using two complementary approaches:
1. **Supervised Learning** for credit score prediction  
2. **Unsupervised Learning** for customer segmentation

---

## Part 1: Credit Score Classification

### Objective
Predict customer credit scores into the following categories:
- **Good**
- **Standard**
- **Poor**

This classification helps financial institutions make informed lending decisions.

### Workflow
- Exploratory Data Analysis (EDA)
- Extensive data cleaning and validation
- Handling missing and inconsistent values
- Encoding categorical features
- Feature scaling
- Handling class imbalance using **SMOTE**
- Model training and evaluation

### Models Implemented
- Decision Tree
- Random Forest
- K-Nearest Neighbors
- Naive Bayes
- XGBoost

**Final Model Selected:** Random Forest  
(based on accuracy, precision, recall, and F1-score)

### Output
Predicted credit scores for unseen data:

`outputs/predictions.csv`


---

## Part 2: CreditCluster – Customer Segmentation

### Objective
Segment credit card customers based on their spending behavior and credit usage patterns to support:
- Personalized marketing
- Risk profiling
- Customer value analysis

### Workflow
- Missing value handling using median imputation
- Log transformation to handle skewed distributions
- Feature standardization
- Dimensionality reduction using **PCA (95% variance retained)**
- Clustering using **KMeans**

**Optimal Clusters:** 4

### Output
Customer records with assigned cluster labels:

`outputs/customer_segments.csv`


---

## Project Structure
Credit_Risk_Scoring_ML_Pipeline/
│
├── data/
│ └── raw/ # Raw datasets
│
├── notebooks/ # EDA and visual analysis (Kaggle-style)
│
├── src/ # Production-ready ML pipelines
│ ├── classification_train.py
│ ├── classification_predict.py
│ ├── clustering_train.py
│ └── clustering_assign.py
│
├── artifacts/ # Saved models and preprocessing objects
│
├── outputs/ # Model predictions and cluster results
│
├── requirements.txt
└── README.md

---

## How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt

Train Models
python `src/classification_train.py`
python `src/clustering_train.py`

Generate Predictions
python `src/classification_predict.py`
python `src/clustering_assign.py`


Key Highlights
 * End-to-end ML pipelines (not notebook-only)
 * Real-world data cleaning challenges handled
 * Both supervised and unsupervised learning
 * Industry-style project structure
 * Reproducible and modular codebase