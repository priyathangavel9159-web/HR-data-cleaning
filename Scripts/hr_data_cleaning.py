
import pandas as pd
import numpy as np

# Import the HR dataset
df = pd.read_csv("raw_hr_employee_dataset.csv")

# Display first five records
print("First Five Records:")
print(df.head())

# Display dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Display column information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())


# STEP 1: Check duplicate records

print("\nDuplicate Records Before Cleaning:")
print(df.duplicated().sum())

# STEP 2: Remove duplicate records

df = df.drop_duplicates()

# STEP 3: Check duplicates after cleaning

print("\nDuplicate Records After Cleaning:")
print(df.duplicated().sum())

# Display updated dataset shape

print("\nDataset Shape After Removing Duplicates:")
print(df.shape)


# Check missing values in each column

print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# Calculate total missing values

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Calculate missing value percentage

print("\nMissing Value Percentage:")
print((df.isnull().sum() / len(df)) * 100)


# STEP 4: HANDLE MISSING AND INVALID VALUES

# 1. Convert numerical columns into numeric data types
numeric_columns = [
    "Age",
    "MonthlySalary",
    "PerformanceRating",
    "ExperienceYears"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# 2. Identify invalid numerical values

# Age should be between 18 and 65
df.loc[~df["Age"].between(18, 65), "Age"] = np.nan

# Salary must be positive and within a reasonable range
df.loc[
    (df["MonthlySalary"] <= 0) |
    (df["MonthlySalary"] > 500000),
    "MonthlySalary"
] = np.nan

# Performance rating should be between 1 and 5
df.loc[
    ~df["PerformanceRating"].between(1, 5),
    "PerformanceRating"
] = np.nan

# Experience should be between 0 and 45 years
df.loc[
    ~df["ExperienceYears"].between(0, 45),
    "ExperienceYears"
] = np.nan


# 3. Fill numerical missing values using median

for col in numeric_columns:
    median_value = df[col].median()
    df[col] = df[col].fillna(median_value)


# 4. Fill categorical missing values with Unknown

categorical_columns = [
    "Gender",
    "Department",
    "EmploymentStatus"
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")


# 5. Convert joining date into datetime format

df["JoiningDate"] = pd.to_datetime(
    df["JoiningDate"],
    format="mixed",
    dayfirst=True,
    errors="coerce"
)


# 6. Check missing values after cleaning

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nUpdated Dataset Shape:")
print(df.shape)


# STEP 5: STANDARDIZE TEXT FORMATS

# Remove unnecessary spaces and standardize employee names
df["Name"] = df["Name"].str.strip().str.title()

# Standardize Employee IDs
df["EmployeeID"] = df["EmployeeID"].str.strip().str.upper()

# Standardize Gender
df["Gender"] = df["Gender"].str.strip().str.title()

# Standardize Department
df["Department"] = df["Department"].str.strip().str.title()

# Standardize Job Role
df["JobRole"] = df["JobRole"].str.strip().str.title()

# Standardize Employment Status
df["EmploymentStatus"] = (
    df["EmploymentStatus"].str.strip().str.title()
)

print("\nStandardized Text Values:")

print("\nDepartments:")
print(df["Department"].unique())

print("\nGender:")
print(df["Gender"].unique())

print("\nEmployment Status:")
print(df["EmploymentStatus"].unique())


# STEP 6: CORRECT DATA TYPES

# Convert numerical columns into integers
df["Age"] = df["Age"].astype(int)

df["MonthlySalary"] = df["MonthlySalary"].astype(int)

df["PerformanceRating"] = (
    df["PerformanceRating"].astype(int)
)

df["ExperienceYears"] = (
    df["ExperienceYears"].astype(int)
)

# Ensure joining date is datetime
df["JoiningDate"] = pd.to_datetime(
    df["JoiningDate"],
    errors="coerce"
)

# Display updated data types
print("\nCorrected Data Types:")
print(df.dtypes)

# Display cleaned records
print("\nUpdated Dataset:")
print(df.head())

# Check missing values
print("Missing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Check duplicate Employee IDs
print("\nDuplicate Employee IDs:")
print(df["EmployeeID"].duplicated().sum())

# Validate numerical columns

print("\nAge Validation:")
print(df["Age"].between(18, 65).all())

print("\nSalary Validation:")
print(df["MonthlySalary"].gt(0).all())

print("\nPerformance Rating Validation:")
print(df["PerformanceRating"].between(1, 5).all())

print("\nExperience Validation:")
print(df["ExperienceYears"].between(0, 45).all())

# Correct department abbreviations

df["Department"] = df["Department"].replace({
    "It": "IT",
    "Hr": "HR"
})

# Display unique values

print("\nDepartments:")
print(df["Department"].unique())

print("\nGender:")
print(df["Gender"].unique())

print("\nEmployment Status:")
print(df["EmploymentStatus"].unique())

# Display data types

print("\nData Types:")
print(df.dtypes)

# Check dataset dimensions

print("\nFinal Dataset Shape:")
print(df.shape)


# STEP 7: FINAL DATA QUALITY REPORT

print("\n========== DATA QUALITY REPORT ==========")

print("Total Employee Records:", len(df))

print("Total Columns:", len(df.columns))

print("Duplicate Rows:", df.duplicated().sum())

print("Duplicate Employee IDs:",
      df["EmployeeID"].duplicated().sum())

print("Total Missing Values:",
      df.isnull().sum().sum())

print("\nNumerical Validation:")

print("Age Valid:",
      df["Age"].between(18, 65).all())

print("Salary Valid:",
      df["MonthlySalary"].gt(0).all())

print("Performance Rating Valid:",
      df["PerformanceRating"].between(1, 5).all())

print("Experience Valid:",
      df["ExperienceYears"].between(0, 45).all())

print("\nDepartment Distribution:")
print(df["Department"].value_counts())

print("\nEmployment Status Distribution:")
print(df["EmploymentStatus"].value_counts())

print("\nStatistical Summary:")
print(df.describe())

print("\n========== VALIDATION COMPLETED ==========")

# STEP 8: EXPORT CLEANED DATASET

df.to_csv(
    "cleaned_hr_employee_dataset.csv",
    index=False
)

print("\nCleaned dataset exported successfully!")