# Job Acceptance Prediction System 📊🤖

## 📌 Project Overview

The **Job Acceptance Prediction System** is a data-driven analytics and machine learning project designed to analyze candidate performance and predict job placement outcomes. This project combines **Exploratory Data Analysis (EDA)** and **Machine Learning (ML)** techniques to extract insights and build predictive models based on academic, technical, and behavioral attributes of candidates.

The system helps identify:

* Factors influencing job placement
* Candidate dropout risks
* Impact of skills, certifications, and company tier on acceptance

---

## 🎯 Objectives

* Perform in-depth **EDA** to understand relationships between features
* Apply **ML models** to predict placement status
* Analyze **feature importance** and operational insights
* Provide actionable insights for recruiters and training institutes

---

## 🗂️ Project Structure

```
Job-Acceptance-Prediction-System/
│
├── data/
│   └── Raw_Data.csv
│
├── notebooks/
│   └── Job_Acceptance_Analysis.ipynb
│
├── README.md
├── requirements.txt
```

---

## 📊 Dataset Description

The dataset contains candidate-level information including:

* Academic Scores (SSC, HSC, Degree)
* Technical, Aptitude, and Communication Scores
* Skills Match Percentage
* Certifications
* Company Tier
* Placement Status (Target Variable)

**Target Variable:**

* `status` → Placed / Not Placed

---

## 🔍 Exploratory Data Analysis (EDA)

### 1️⃣ Candidate Performance Analysis

* Academic scores vs placement outcome (Boxplots)
* Skills match vs interview performance (Scatter plots)
* Certification impact on job acceptance (Bar charts)

### 2️⃣ Interview & Evaluation Analysis

* Interview score vs placement probability
* Employability test score distribution

### 3️⃣ Operational Insights

* Dropout risk identification
* Feature importance analysis
* Bias-aware demographic analysis

EDA techniques used:

* Boxplots
* Scatter plots
* Count plots
* Correlation heatmaps

---

## 🧠 Feature Engineering

* Created a **combined interview score** using weighted averages
* Standardized categorical variables
* Encoded target variables for ML models
* Created dropout risk labels using threshold logic

---

## 🤖 Machine Learning Analytics

### Models Implemented

* Logistic Regression
* Random Forest Classifier

### ML Tasks

* Predict placement outcome
* Analyze feature coefficients and importance
* Compare performance metrics

### Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

---

## 📈 Key Insights

* Skills match percentage has a strong impact on placement
* Interview performance is highly correlated with acceptance
* Academic scores alone are weak predictors
* Certifications improve acceptance probability
* High dropout risk candidates show low placement rates

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Jupyter Notebook

---

## ⚙ Installation
Install the required dependencies using:
pip install-r requirements.txt

## 📌 Use Cases
*Placement analytics for training institutes
*Candidate evaluation for recruiters
*Academic machine learning projects
*Data science portfolio demonstration

## 💻 Author
Franklin Roy
Data Science Enthusiast | Machine Learning Learner

