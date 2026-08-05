"""
SCT_DS_2 - Task 02: Data Cleaning & Exploratory Data Analysis (EDA)
Perform data cleaning and EDA on the Titanic dataset. Explore
relationships between variables and identify patterns/trends.

Dataset: Titanic passenger dataset (via seaborn)
Author: Riri
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ===========================================================
# 1. LOAD DATA
# ===========================================================
df = pd.read_csv("titanic.csv")
print("Original shape:", df.shape)
print("\nMissing values before cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# ===========================================================
# 2. DATA CLEANING
# ===========================================================
df_clean = df.copy()

# 2a. Age: 177 missing -> impute with median AGE PER (pclass, sex) group,
#     since age correlates strongly with class and gender in this dataset
df_clean["age"] = df_clean.groupby(["pclass", "sex"])["age"] \
                           .transform(lambda x: x.fillna(x.median()))

# 2b. Embarked / embark_town: only 2 missing -> fill with mode (most frequent port)
df_clean["embarked"] = df_clean["embarked"].fillna(df_clean["embarked"].mode()[0])
df_clean["embark_town"] = df_clean["embark_town"].fillna(df_clean["embark_town"].mode()[0])

# 2c. Deck: 688/891 missing (77%) -> too sparse to impute meaningfully, drop column
df_clean = df_clean.drop(columns=["deck"])

# 2d. Drop redundant/duplicate-info columns for a tidier analysis dataset
#     ('alive' duplicates 'survived', 'class' duplicates 'pclass')
df_clean = df_clean.drop(columns=["alive"])

print("\nMissing values after cleaning:")
print(df_clean.isnull().sum().sum(), "total missing values remaining")
print("Cleaned shape:", df_clean.shape)

df_clean.to_csv("titanic_cleaned.csv", index=False)

# ===========================================================
# 3. EXPLORATORY DATA ANALYSIS
# ===========================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# --- 3a. Survival rate overall ---
survival_counts = df_clean["survived"].map({0: "Did not survive", 1: "Survived"}).value_counts()
axes[0, 0].pie(survival_counts, labels=survival_counts.index, autopct="%1.1f%%",
               colors=["#C44E52", "#55A868"], startangle=90)
axes[0, 0].set_title("Overall Survival Rate", fontweight="bold")

# --- 3b. Survival rate by passenger class ---
class_survival = df_clean.groupby("pclass")["survived"].mean() * 100
sns.barplot(x=class_survival.index, y=class_survival.values,
            hue=class_survival.index, palette="Blues_d", legend=False, ax=axes[0, 1])
axes[0, 1].set_title("Survival Rate by Passenger Class", fontweight="bold")
axes[0, 1].set_xlabel("Passenger Class")
axes[0, 1].set_ylabel("Survival Rate (%)")
for i, v in enumerate(class_survival.values):
    axes[0, 1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")

# --- 3c. Survival rate by gender ---
gender_survival = df_clean.groupby("sex")["survived"].mean() * 100
sns.barplot(x=gender_survival.index, y=gender_survival.values,
            hue=gender_survival.index, palette=["#DD8452", "#4C72B0"],
            legend=False, ax=axes[0, 2])
axes[0, 2].set_title("Survival Rate by Gender", fontweight="bold")
axes[0, 2].set_ylabel("Survival Rate (%)")
for i, v in enumerate(gender_survival.values):
    axes[0, 2].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")

# --- 3d. Age distribution: survived vs not ---
sns.kdeplot(data=df_clean, x="age", hue="survived", fill=True,
            palette={0: "#C44E52", 1: "#55A868"}, common_norm=False, ax=axes[1, 0])
axes[1, 0].set_title("Age Distribution: Survived vs Not", fontweight="bold")
axes[1, 0].legend(labels=["Survived", "Did not survive"])

# --- 3e. Fare vs Class (boxplot) ---
sns.boxplot(data=df_clean, x="pclass", y="fare",
            hue="pclass", palette="Greens_d", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Fare Distribution by Class", fontweight="bold")
axes[1, 1].set_xlabel("Passenger Class")
axes[1, 1].set_ylabel("Fare")

# --- 3f. Correlation heatmap of numeric variables ---
numeric_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare"]
corr = df_clean[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=axes[1, 2])
axes[1, 2].set_title("Correlation Heatmap", fontweight="bold")

plt.suptitle("Task 02: Titanic Dataset - Exploratory Data Analysis",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("titanic_eda.png", dpi=200, bbox_inches="tight")
print("\nSaved chart -> titanic_eda.png")

# ===========================================================
# 4. KEY INSIGHTS SUMMARY
# ===========================================================
print("\n--- Key Insights ---")
print(f"Overall survival rate: {df_clean['survived'].mean()*100:.1f}%")
for cls in sorted(df_clean['pclass'].unique()):
    rate = df_clean[df_clean['pclass'] == cls]['survived'].mean() * 100
    print(f"  Class {cls} survival rate: {rate:.1f}%")
for sex in df_clean['sex'].unique():
    rate = df_clean[df_clean['sex'] == sex]['survived'].mean() * 100
    print(f"  {sex.capitalize()} survival rate: {rate:.1f}%")
print(f"Correlation (fare, survived): {corr.loc['fare','survived']:.2f}")
print(f"Correlation (pclass, survived): {corr.loc['pclass','survived']:.2f}")
