"""
DecodeLabs Internship - Project 2: Data Classification Using AI
Dataset: Iris Benchmark (150 samples, 3 classes, 4 features)
Algorithm: K-Nearest Neighbors (KNN) with StandardScaler & K-tuning
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay,
)


def main():
    # 1. Load and understand the dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    df = pd.DataFrame(X, columns=feature_names)
    df["species"] = pd.Categorical.from_codes(y, target_names)

    print("=== Dataset Overview ===")
    print(f"Shape: {df.shape}")
    print(f"Classes: {list(target_names)}")
    print("\nClass Distribution:")
    print(df["species"].value_counts())
    print("\nFirst 5 Rows:")
    print(df.head())

    # 2. Split data into training (80%) and testing (20%) sets with shuffling
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y
    )
    print(f"\nTraining samples: {len(X_train)} | Testing samples: {len(X_test)}")

    # 3. Feature Scaling (StandardScaler: mean=0, variance=1)
    # Fit only on training data to avoid data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Tune K using Error Rate (Elbow Method)
    k_range = range(1, 21)
    error_rates = []
    for k in k_range:
        knn_temp = KNeighborsClassifier(n_neighbors=k)
        knn_temp.fit(X_train_scaled, y_train)
        pred_k = knn_temp.predict(X_test_scaled)
        error_rates.append(np.mean(pred_k != y_test))

    plt.figure(figsize=(8, 4))
    plt.plot(k_range, error_rates, marker="o", linestyle="-", color="#1f77b4")
    plt.title("Error Rate vs. K Value (Elbow Method)")
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.xticks(k_range)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("k_value_elbow.png", dpi=150)
    plt.close()

    # 5. Instantiate, Fit, and Predict with K=5
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    # 6. Evaluation: Accuracy, Confusion Matrix, Precision, Recall, F1 Score
    acc = accuracy_score(y_test, predictions)
    f1_macro = f1_score(y_test, predictions, average="macro")
    cm = confusion_matrix(y_test, predictions)

    print("\n=== Model Evaluation (KNN, K=5) ===")
    print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"F1 Score (Macro): {f1_macro:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    # Save Confusion Matrix plot
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - KNN (K=5)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    # 7. Predict on a new unseen sample
    sample = np.array([[5.1, 3.5, 1.4, 0.2]])  # Typical Setosa measurements
    sample_scaled = scaler.transform(sample)
    pred_class = target_names[model.predict(sample_scaled)[0]]
    print(f"\nSample Prediction for {sample.tolist()[0]} -> {pred_class}")


if __name__ == "__main__":
    main()