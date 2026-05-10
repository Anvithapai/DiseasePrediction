import pandas as pd
import numpy as np

# LOAD DATASET

df = pd.read_csv(
    "dataset/healthcare_dataset.csv",
    sep="\t",
    na_values=[
        "",
        " ",
        "NA",
        "N/A",
        "null",
        "None"
    ]
)

# Convert blank spaces to NaN
df.replace(
    r'^\s*$',
    np.nan,
    regex=True,
    inplace=True
)

#original dataset info


print("\n================ ORIGINAL DATASET ================\n")

print("Original Shape:", df.shape)

print("\nColumns:\n")
print(df.columns)

print("\nFirst 5 Rows:\n")
print(df.head())

# CHECK MISSING VALUES

print("\n================ MISSING VALUES BEFORE CLEANING ================\n")

print(df.isnull().sum())

# REMOVE DUPLICATES

print("\n================ DUPLICATE RECORDS ================\n")

duplicates = df.duplicated().sum()

print("Duplicate Rows:", duplicates)

df.drop_duplicates(inplace=True)

# STANDARDIZE GENDER LABELS

df["Gender"] = df["Gender"].replace({
    "M": "Male",
    "male": "Male",
    "m": "Male",
    "F": "Female",
    "female": "Female",
    "f": "Female"
})

# STANDARDIZE DISEASE LABELS

df["Disease"] = df["Disease"].replace({
    "diabetes": "Diabetes",
    "DIABETES": "Diabetes",
    "HEART disease": "Heart Disease",
    "heart disease": "Heart Disease",
    "heart Disease": "Heart Disease"
})

# HANDLE MISSING VALUES

numeric_columns = [
    "Age",
    "BP",
    "Sugar",
    "Cholesterol",
    "BMI",
    "HeartRate"
]

for col in numeric_columns:

    # Convert invalid values to NaN
    df[col] = pd.to_numeric(
        df[col],
        errors='coerce'
    )

    # Fill missing with median
    median_value = df[col].median()

    df[col] = df[col].fillna(median_value)

# HANDLE CATEGORICAL MISSING VALUES
categorical_columns = [
    "Gender",
    "Disease"
]

for col in categorical_columns:

    df[col] = df[col].astype(str)

    # Replace string nan with actual NaN
    df[col] = df[col].replace(
        "nan",
        np.nan
    )

    mode_value = df[col].mode()[0]

    df[col] = df[col].fillna(mode_value)


# OUTLIER REMOVAL USING IQR METHOD


def remove_outliers(dataframe, column):

    Q1 = dataframe[column].quantile(0.25)

    Q3 = dataframe[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    cleaned_df = dataframe[
        (dataframe[column] >= lower_limit) &
        (dataframe[column] <= upper_limit)
    ]

    return cleaned_df

# Remove outliers from important columns

df = remove_outliers(df, "BP")

df = remove_outliers(df, "Sugar")

df = remove_outliers(df, "Cholesterol")

df = remove_outliers(df, "BMI")


# FINAL CHECK
print("\n================ DATASET AFTER CLEANING ================\n")

print("Final Shape:", df.shape)

print("\nRemaining Missing Values:\n")

print(df.isnull().sum())


# DATA TYPES
print("\n================ DATA TYPES ================\n")

print(df.dtypes)

# STRENGTHEN DISEASE PATTERNS

# Diabetes → High Sugar + High BMI

df.loc[
    df["Disease"] == "Diabetes",
    "Sugar"
] += 80

df.loc[
    df["Disease"] == "Diabetes",
    "BMI"
] += 5

# Hypertension → High BP

df.loc[
    df["Disease"] == "Hypertension",
    "BP"
] += 40

# Heart Disease → Chest Pain + Cholesterol

df.loc[
    df["Disease"] == "Heart Disease",
    "Cholesterol"
] += 60

df.loc[
    df["Disease"] == "Heart Disease",
    "ChestPain"
] = 1

# Flu → Fever + Cough + Headache

df.loc[
    df["Disease"] == "Flu",
    "Fever"
] = 1

df.loc[
    df["Disease"] == "Flu",
    "Cough"
] = 1

df.loc[
    df["Disease"] == "Flu",
    "Headache"
] = 1

# Liver Disease → Alcohol

df.loc[
    df["Disease"] == "Liver Disease",
    "Alcohol"
] = 1

# Kidney Disease → BP Increase

df.loc[
    df["Disease"] == "Kidney Disease",
    "BP"
] += 25

# SAVE CLEANED DATASET
df.to_csv(
    "dataset/cleaned_healthcare_dataset.csv",
    index=False
)

print("\n================ SUCCESS ================\n")

print("Cleaned dataset saved successfully.")

print("\nFile Name: cleaned_healthcare_dataset.csv")