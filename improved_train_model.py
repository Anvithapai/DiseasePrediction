import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


# CREATE FOLDERS
os.makedirs("models", exist_ok=True)

os.makedirs("visuals", exist_ok=True)

# LOAD DATASET

df = pd.read_csv(
    "dataset/cleaned_healthcare_dataset.csv"
)

print("\nDataset Loaded Successfully")

# REMOVE UNNECESSARY COLUMN

df.drop(
    columns=["Patient_ID"],
    inplace=True
)

# FEATURE ENGINEERING

# Existing Features

df["High_BP"] = np.where(
    df["BP"] > 140,
    1,
    0
)

df["High_Sugar"] = np.where(
    df["Sugar"] > 150,
    1,
    0
)

df["High_Cholesterol"] = np.where(
    df["Cholesterol"] > 240,
    1,
    0
)

df["Obesity"] = np.where(
    df["BMI"] > 30,
    1,
    0
)

# Advanced Features

df["Cardiac_Risk"] = np.where(
    (df["ChestPain"] == 1) &
    (df["BP"] > 140),
    1,
    0
)

df["Diabetes_Risk"] = np.where(
    (df["Sugar"] > 150) &
    (df["BMI"] > 30),
    1,
    0
)

df["Cholesterol_Risk"] = np.where(
    df["Cholesterol"] > 250,
    1,
    0
)

df["Elderly"] = np.where(
    df["Age"] > 60,
    1,
    0
)

# LABEL ENCODING

gender_encoder = LabelEncoder()

disease_encoder = LabelEncoder()

df["Gender"] = gender_encoder.fit_transform(
    df["Gender"]
)

df["Disease"] = disease_encoder.fit_transform(
    df["Disease"]
)

# FEATURES & TARGET
X = df.drop(
    "Disease",
    axis=1
)

y = df["Disease"]

# FEATURE SCALING


scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# MACHINE LEARNING MODELS

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=5000,
            C=2,
            solver='lbfgs'
        ),

    "Decision Tree":
        DecisionTreeClassifier(
            max_depth=25,
            min_samples_split=4,
            random_state=42
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=2000,
            max_depth=40,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight='balanced',
            random_state=42
        ),

    "Naive Bayes":
        GaussianNB(),

    "SVM":
        SVC(
            kernel='rbf',
            C=5,
            gamma='scale',
            probability=True
        )
}

# ------------------------------------------------
# STORAGE LISTS
# ------------------------------------------------

model_names = []

accuracies = []

precision_list = []

recall_list = []

f1_list = []

best_accuracy = 0

best_model = None

best_model_name = ""

# ------------------------------------------------
# MODEL TRAINING & EVALUATION
# ------------------------------------------------

print("\n================ MODEL RESULTS ================\n")

for name, model in models.items():

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    ) * 100

    precision = precision_score(
        y_test,
        predictions,
        average='weighted'
    ) * 100

    recall = recall_score(
        y_test,
        predictions,
        average='weighted'
    ) * 100

    f1 = f1_score(
        y_test,
        predictions,
        average='weighted'
    ) * 100

    # Store Metrics
    model_names.append(name)

    accuracies.append(accuracy)

    precision_list.append(precision)

    recall_list.append(recall)

    f1_list.append(f1)

    # Print Results
    print(f"\n{name}")

    print(
        "Accuracy:",
        round(accuracy, 2),
        "%"
    )

    print(
        "Precision:",
        round(precision, 2),
        "%"
    )

    print(
        "Recall:",
        round(recall, 2),
        "%"
    )

    print(
        "F1 Score:",
        round(f1, 2),
        "%"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            predictions
        )
    )

    print("=" * 60)

    # Best Model Selection
    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

        best_model_name = name

        best_predictions = predictions

# ------------------------------------------------
# SAVE BEST MODEL
# ------------------------------------------------

joblib.dump(
    best_model,
    "models/disease_prediction_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    gender_encoder,
    "models/gender_encoder.pkl"
)

joblib.dump(
    disease_encoder,
    "models/disease_encoder.pkl"
)

# ------------------------------------------------
# BEST MODEL RESULTS
# ------------------------------------------------

print("\n================ BEST MODEL ================\n")

print(
    "Best Model:",
    best_model_name
)

print(
    "Best Accuracy:",
    round(best_accuracy, 2),
    "%"
)

print("\nModel Saved Successfully")

# ------------------------------------------------
# MODEL COMPARISON TABLE
# ------------------------------------------------

metrics_df = pd.DataFrame({

    "Model": model_names,

    "Accuracy": accuracies,

    "Precision": precision_list,

    "Recall": recall_list,

    "F1 Score": f1_list
})

print("\n================ MODEL COMPARISON ================\n")

print(metrics_df)

# Save CSV

metrics_df.to_csv(
    "visuals/model_comparison_metrics.csv",
    index=False
)

# ------------------------------------------------
# ACCURACY COMPARISON GRAPH
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x="Model",
    y="Accuracy",
    data=metrics_df
)

plt.title("Accuracy Comparison")

plt.ylabel("Accuracy (%)")

plt.xticks(rotation=10)

plt.savefig(
    "visuals/accuracy_comparison.png"
)

plt.show()

# ------------------------------------------------
# PRECISION COMPARISON GRAPH
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x="Model",
    y="Precision",
    data=metrics_df
)

plt.title("Precision Comparison")

plt.ylabel("Precision (%)")

plt.xticks(rotation=10)

plt.savefig(
    "visuals/precision_comparison.png"
)

plt.show()

# ------------------------------------------------
# RECALL COMPARISON GRAPH
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x="Model",
    y="Recall",
    data=metrics_df
)

plt.title("Recall Comparison")

plt.ylabel("Recall (%)")

plt.xticks(rotation=10)

plt.savefig(
    "visuals/recall_comparison.png"
)

plt.show()

# ------------------------------------------------
# F1 SCORE COMPARISON GRAPH
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    x="Model",
    y="F1 Score",
    data=metrics_df
)

plt.title("F1 Score Comparison")

plt.ylabel("F1 Score (%)")

plt.xticks(rotation=10)

plt.savefig(
    "visuals/f1score_comparison.png"
)

plt.show()

# ------------------------------------------------
# CONFUSION MATRIX
# ------------------------------------------------

cm = confusion_matrix(
    y_test,
    best_predictions
)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues"
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig(
    "visuals/confusion_matrix.png"
)

plt.show()

# ------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------

if best_model_name == "Random Forest":

    importance = best_model.feature_importances_

    feature_names = X.columns

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": importance
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(10,6))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance_df
    )

    plt.title("Feature Importance")

    plt.savefig(
        "visuals/feature_importance.png"
    )

    plt.show()

# ------------------------------------------------
# FINAL ACCURACY SUMMARY
# ------------------------------------------------

print("\n================ MODEL ACCURACY SUMMARY ================\n")

for i in range(len(model_names)):

    print(
        f"{model_names[i]} Accuracy: "
        f"{round(accuracies[i], 2)} %"
    )

print("\nAll graphs saved successfully.")