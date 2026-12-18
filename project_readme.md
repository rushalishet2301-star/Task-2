# 🤖 DecodeLabs AI Internship — Project 2: Data Classification Using AI

> **"We do not write the rules. We provide history, and the machine derives the logic."**
>
> A complete, end-to-end **Supervised Learning** classification pipeline built on the **Iris Benchmark Dataset** using **K-Nearest Neighbors (KNN)**, featuring leakage-free preprocessing, hyperparameter tuning, and multi-metric validation.

## 📌 Project Overview

As part of the **DecodeLabs Industrial Training Kit (Batch 2026)**, this project demonstrates the foundational machine learning workflow required to move from rule-based logic to data-driven intelligence.

### 🎯 Objectives Achieved

* Loaded, inspected, and verified class balance on the **Iris Benchmark Dataset**.

* Engineered a clean, **shuffled & stratified 80/20 train-test split** to eliminate order and class bias.

* Applied **StandardScaler** ($\mu = 0, \sigma^2 = 1$) fitted *strictly on the training set* to prevent data leakage.

* Tuned the hyperparameter $K$ across $K \in [1, 20]$ using the **Elbow Method** (Error Rate vs. $K$).

* Trained and validated a **K-Nearest Neighbors (`KNeighborsClassifier`)** model using **Accuracy**, **Confusion Matrix**, **Precision**, **Recall**, and **Macro F1 Score**.

## 🏗️ Pipeline Architecture (IPO Framework)

```
[ INPUT ]                     [ PROCESS ]                          [ OUTPUT ]
Iris Dataset (150 x 4)   -->  80/20 Stratified Split          -->  Accuracy: 93.33%
3 Balanced Classes            StandardScaler (Fit Train Only)      Macro F1: 0.9327
(Setosa, Versicolor,          K-Tuning (Elbow Method: 1..20)       Confusion Matrix Plot
 Virginica)                   KNN Classifier (K = 5)               Elbow Curve Plot

```

## 📂 Repository Structure

| File | Description | 
| ----- | ----- | 
| `iris_classification.py` | Main Python script containing the full ML pipeline, evaluation, and sample inference. | 
| `requirements.txt` | Python dependencies required to reproduce the environment. | 
| `k_value_elbow.png` | Generated plot showing Error Rate vs. $K$ value ($K = 1$ to $20$). | 
| `confusion_matrix.png` | Generated heatmap visualizing model predictions against true labels. | 
| `README.md` | Project documentation and results summary. | 

## ⚙️ How to Run Locally

### 1. Clone the Repository

```
git clone https://github.com/<rushalishet2301-star>/<Data-Classification Using AI>.git
cd <Data-Classification Using AI>

```

### 2. Install Dependencies

```
pip install numpy pandas matplotlib scikit-learn

```

*(Or if using the requirements file: `pip install -r requirements.txt`)*

### 3. Execute the Pipeline

```
python iris_classification.py

```

Running the script prints the dataset overview, evaluation metrics, and a live prediction on an unseen sample, while automatically saving `k_value_elbow.png` and `confusion_matrix.png`.

## 📊 Experimental Results (`K = 5`)

Because accuracy alone can be misleading (*the "Accuracy Mirage"*), the model is validated across multiple classification metrics:

| Metric | Score | 
| ----- | ----- | 
| **Accuracy** | **93.33%** (`0.9333`) | 
| **Macro F1 Score** | **0.9327** | 

### Confusion Matrix (Test Set: 30 Samples)

| True \\ Predicted | `setosa` | `versicolor` | `virginica` | 
| ----- | ----- | ----- | ----- | 
| **`setosa`** | **10** | 0 | 0 | 
| **`versicolor`** | 0 | **10** | 0 | 
| **`virginica`** | 0 | 2 | **8** | 

> *Observation:* The model separates `setosa` and `versicolor` with **100% precision/recall** on the test split. The only 2 misclassifications occur along the natural boundary between `versicolor` and `virginica`.

### Visualizations

| Error Rate vs. K Value (Elbow Method) | Confusion Matrix (KNN, K=5) | 
| ----- | ----- | 
|  |  | 

### Sample Inference

* **Input Features:** `[5.1, 3.5, 1.4, 0.2]` *(Sepal Length, Sepal Width, Petal Length, Petal Width)*

* **Predicted Species:** **`setosa`**

## 💡 Key Takeaways

* **Scaling Matters for Distance Models:** KNN relies on Euclidean distance; without `StandardScaler`, features with larger numeric ranges dominate neighbor selection.

* **No Data Leakage:** Fitting the scaler exclusively on `X_train` and transforming `X_test` ensures an honest evaluation of real-world generalization.

* **Balancing Bias & Variance:** Tuning $K$ prevents both overfitting ($K = 1$) and underfitting (very large $K$).

## 🔮 Next Steps

* Compare KNN against other classifiers (Logistic Regression, Decision Trees, SVM, Random Forest).

* Implement $k$-fold Cross-Validation (`cross_val_score`) for more robust evaluation on small datasets.

## 👤 Author

**\[Rushali P S\]**

AI Engineering Intern — **DecodeLabs (Batch 2026)**

*Connect with me:* [GitHub](https://github.com/<your-username>) • [LinkedIn](https://linkedin.com/in/<your-profile>)