# SCT_DS_2 — Data Cleaning & Exploratory Data Analysis (EDA)

**Track:** Data Science (SkillCraft Technology Internship)
**Task:** Perform data cleaning and EDA on a dataset of your choice (Titanic dataset).
Explore relationships between variables and identify patterns and trends.

## Dataset
Titanic passenger dataset (891 records, 15 columns), loaded via `seaborn.load_dataset("titanic")`.

## Data Cleaning Steps
| Issue | Column | Missing | Action Taken & Reasoning |
|---|---|---|---|
| Missing values | `age` | 177 (19.9%) | Imputed with **median age grouped by (pclass, sex)** rather than a single global median — age differs meaningfully by class and gender in this dataset, so group-wise imputation preserves that structure |
| Missing values | `embarked`, `embark_town` | 2 each | Filled with **mode** (most frequent port) since only 2 records affected |
| Missing values | `deck` | 688 (77%) | **Dropped column** — too sparse to impute reliably or draw conclusions from |
| Redundant column | `alive` | — | Dropped — duplicates information already in `survived` |

Result: **0 missing values**, cleaned dataset saved as `titanic_cleaned.csv` (891 rows × 13 columns).

## Exploratory Analysis
Six-panel visualization (`titanic_eda.png`) covering:
1. Overall survival rate (pie chart)
2. Survival rate by passenger class (bar chart)
3. Survival rate by gender (bar chart)
4. Age distribution split by survival outcome (KDE plot)
5. Fare distribution by class (box plot)
6. Correlation heatmap of numeric variables

## Key Findings
- **Overall survival rate: 38.4%**
- Strong class effect: 1st class **63.0%** survived vs 2nd class **47.3%** vs 3rd class **24.2%**
- Strong gender effect: **74.2%** of women survived vs only **18.9%** of men — the largest single predictor of survival ("women and children first")
- `pclass` correlates negatively with survival (**-0.34**) — lower class number (better class) → higher survival
- `fare` correlates positively with survival (**0.26**) — likely proxying for class/cabin location
- 1st class fares show much higher spread and outliers than 2nd/3rd class, consistent with luxury cabin pricing
- `sibsp` and `parch` (family size indicators) show weak individual correlation with survival, but moderate correlation with each other (0.41), suggesting families tended to travel together

## Files
| File | Description |
|---|---|
| `task02_eda.py` | Python script: cleaning, EDA, visualization, insights |
| `titanic.csv` | Raw dataset |
| `titanic_cleaned.csv` | Cleaned dataset (0 missing values) |
| `titanic_eda.png` | 6-panel EDA visualization |

## How to Run
```bash
pip install pandas seaborn matplotlib
python task02_eda.py
```

## Tools Used
Python, Pandas, Matplotlib, Seaborn
