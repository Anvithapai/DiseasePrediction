import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ------------------------------------------------
# CREATE VISUALS FOLDER
# ------------------------------------------------

os.makedirs("visuals", exist_ok=True)

# ------------------------------------------------
# LOAD DATASET
# ------------------------------------------------

df = pd.read_csv(
    "dataset/cleaned_healthcare_dataset.csv"
)

# ------------------------------------------------
# DISEASE DISTRIBUTION
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.countplot(
    x="Disease",
    data=df
)

plt.title("Disease Distribution")

plt.savefig(
    "visuals/disease_distribution.png"
)

plt.show()

# ------------------------------------------------
# AGE DISTRIBUTION
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.histplot(
    df["Age"],
    bins=20,
    kde=True
)

plt.title("Age Distribution")

plt.savefig(
    "visuals/age_distribution.png"
)

plt.show()

# ------------------------------------------------
# SUGAR VS DISEASE
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.boxplot(
    x="Disease",
    y="Sugar",
    data=df
)

plt.title("Sugar Level vs Disease")

plt.xticks(rotation=15)

plt.savefig(
    "visuals/sugar_vs_disease.png"
)

plt.show()

# ------------------------------------------------
# BP VS DISEASE
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.boxplot(
    x="Disease",
    y="BP",
    data=df
)

plt.title("Blood Pressure vs Disease")

plt.xticks(rotation=15)

plt.savefig(
    "visuals/bp_vs_disease.png"
)

plt.show()

# ------------------------------------------------
# CHOLESTEROL VS DISEASE
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.boxplot(
    x="Disease",
    y="Cholesterol",
    data=df
)

plt.title("Cholesterol vs Disease")

plt.xticks(rotation=15)

plt.savefig(
    "visuals/cholesterol_vs_disease.png"
)

plt.show()

# ------------------------------------------------
# BMI DISTRIBUTION
# ------------------------------------------------

plt.figure(figsize=(10,6))

sns.histplot(
    df["BMI"],
    bins=20,
    kde=True
)

plt.title("BMI Distribution")

plt.savefig(
    "visuals/bmi_distribution.png"
)

plt.show()


# CORRELATION HEATMAP


numeric_df = df.select_dtypes(
    include=['int64', 'float64']
)

plt.figure(figsize=(12,8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.savefig(
    "visuals/correlation_heatmap.png"
)

plt.show()


# GENDER DISTRIBUTION


plt.figure(figsize=(6,6))

df["Gender"].value_counts().plot(
    kind="pie",
    autopct='%1.1f%%'
)

plt.title("Gender Distribution")

plt.ylabel("")

plt.savefig(
    "visuals/gender_distribution.png"
)

plt.show()


# SMOKING VS DISEASE
plt.figure(figsize=(10,6))

sns.countplot(
    x="Disease",
    hue="Smoking",
    data=df
)

plt.title("Smoking vs Disease")

plt.xticks(rotation=15)

plt.savefig(
    "visuals/smoking_vs_disease.png"
)

plt.show()


# ALCOHOL VS DISEASE
plt.figure(figsize=(10,6))

sns.countplot(
    x="Disease",
    hue="Alcohol",
    data=df
)

plt.title("Alcohol vs Disease")

plt.xticks(rotation=15)

plt.savefig(
    "visuals/alcohol_vs_disease.png"
)
plt.show()
print("\nAll graphs saved in visuals folder.")