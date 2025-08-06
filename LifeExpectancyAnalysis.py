# ================================================
# Life Expectancy Analysis
# ================================================

# 1. Import Required Libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# 2. Load the Dataset
df = pd.read_csv('/content/Life Expectancy Data.csv')
df.columns = df.columns.str.strip() 

# 3. Initial Inspection
print("First 5 rows:\n", df.head())
print("\nInfo:\n")
df.info()
print("\nDescription:\n", df.describe())

# 4. Data Cleaning

df = df.fillna(df.mean(numeric_only=True))

df = df.drop_duplicates()

# 5. Basic EDA

plt.figure(figsize=(10, 6))
sns.histplot(df['Life expectancy'], bins=30, kde=True)
plt.title('Distribution of Life Expectancy')
plt.xlabel('Life Expectancy')
plt.ylabel('Frequency')
plt.show()

# Correlation Matrix
plt.figure(figsize=(12, 8))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Scatter Plot: Life Expectancy vs GDP
plt.figure(figsize=(10, 6))
sns.scatterplot(x='GDP', y='Life expectancy', data=df)
plt.title('Life Expectancy vs GDP')
plt.xlabel('GDP')
plt.ylabel('Life Expectancy')
plt.show()

# 6. Statistical Analysis

gdp_corr, _ = stats.pearsonr(df['GDP'], df['Life expectancy'])
print(f"Correlation between GDP and Life Expectancy: {gdp_corr:.2f}")

# Hypothesis Testing: High vs Low Income Countries

if 'Income classification according to World Bank' in df.columns:
    df['Income classification according to World Bank'] = df['Income classification according to World Bank'].str.strip()
    high_income = df[df['Income classification according to World Bank'] == 'High']['Life expectancy']
    low_income = df[df['Income classification according to World Bank'] == 'Low']['Life expectancy']

    t_stat, p_value = stats.ttest_ind(high_income, low_income)

    print(f"T-test result: t-statistic = {t_stat:.2f}, p-value = {p_value:.4f}")
    if p_value < 0.05:
        print("✅ Statistically significant difference in life expectancy between high and low income countries.")
    else:
        print("❌ No statistically significant difference in life expectancy.")
else:
    print("⚠️ 'Income classification according to World Bank' column not found in dataset.")

# 7. Regression Analysis using statsmodels

features = ['GDP', 'Total expenditure', 'Schooling', 'Adult Mortality']
X = df[features]
y = df['Life expectancy']

# Add constant term to predictor
X = sm.add_constant(X)

# Fit linear regression model
model = sm.OLS(y, X).fit()

# Print summary of regression model
print(model.summary())

# Regression Line: Life Expectancy vs GDP
plt.figure(figsize=(10, 6))
sns.regplot(x='GDP', y='Life expectancy', data=df, scatter_kws={'alpha':0.5})
plt.title('Regression Line: Life Expectancy vs GDP')
plt.xlabel('GDP')
plt.ylabel('Life Expectancy')
plt.show()
