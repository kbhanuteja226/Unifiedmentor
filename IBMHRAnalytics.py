# IBM HR Analytics – Employee Attrition & Performance 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# 1. Load Dataset
df = pd.read_csv("/content/WA_Fn-UseC_-HR-Employee-Attrition (1).csv")
pd.set_option("display.max_columns", None)

# 2. Check Shape, Duplicates, Missing, and Data Types
print(" Shape:", df.shape)
print(" Duplicated rows:", df.duplicated().sum())
print(" Missing values:\n", df.isnull().sum())
print(" Data Types:\n", df.dtypes)

# 3. Attrition Rate
attrition = df["Attrition"].value_counts(normalize=True)
plt.figure(figsize=(8, 6))
sns.barplot(x=attrition.index, y=attrition.values)
for i, v in enumerate(attrition.values):
    plt.text(i, v + 0.01, f"{v:.2%}", ha="center")
plt.title("Distribution of Attrition Rate")
plt.xlabel("Attrition")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()

print(f"📉 Attrition Rate: {attrition['Yes']:.2%}")

# 4. Average Tenure
avg_tenure = df["YearsAtCompany"].mean()
print(f"📅 Average years of employee to leave the company is {avg_tenure:.2f} years")

# 5. Demographics Distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
sns.histplot(df["Age"], kde=True, ax=axes[0])
axes[0].set_title("Distribution Employee by Age")
axes[0].set_xlabel("Age")
axes[0].set_ylabel("Count")

sns.countplot(data=df, x="Gender", ax=axes[1])
axes[1].set_title("Distribution Employee by Gender")

sns.countplot(data=df, x="Department", ax=axes[2])
axes[2].set_title("Distribution Employee by Department")
axes[2].tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.show()

# 6. Attrition by Age and Gender
df_attrition = df[df["Attrition"] == "Yes"]

# KDE plot - Age
plt.figure(figsize=(8, 5))
sns.kdeplot(data=df_attrition, x="Age", fill=True)
plt.title("Attrition by Age")
plt.xlabel("Age")
plt.ylabel("Density")
plt.tight_layout()
plt.show()

# Barplot - Gender
def calculate_attrition_rate(df, column):
    attrition_counts = df.groupby([column, 'Attrition']).size().unstack(fill_value=0)
    attrition_rate = attrition_counts['Yes'] / attrition_counts.sum(axis=1) * 100
    attrition_rate_df = attrition_rate.reset_index()
    attrition_rate_df.columns = [column, 'AttritionRate']
    return attrition_rate_df

gender_attr = calculate_attrition_rate(df, "Gender")
plt.figure(figsize=(6, 5))
sns.barplot(data=gender_attr, x="Gender", y="AttritionRate")
for i, v in enumerate(gender_attr["AttritionRate"]):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center")
plt.title("Attrition Rate by Gender")
plt.ylabel("Attrition Rate (%)")
plt.tight_layout()
plt.show()
