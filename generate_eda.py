import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nbformat as nbf
import os
import json

def create_eda_notebook():
    nb = nbf.v4.new_notebook()

    cells = []

    # Intro
    cells.append(nbf.v4.new_markdown_cell("# Exploratory Data Analysis: Perovskite Stability\n\nThis notebook is auto-generated to explore the processed dataset."))

    # Imports
    cells.append(nbf.v4.new_code_cell("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
%matplotlib inline
"""))

    # Load Data
    cells.append(nbf.v4.new_code_cell("""\
# Load Processed Data
df = pd.read_csv('../data/processed/perovskite_clean.csv')
print(f"Dataset Shape: {df.shape}")
display(df.head())
"""))

    # Dataset summary table
    cells.append(nbf.v4.new_markdown_cell("## Dataset Summary"))
    cells.append(nbf.v4.new_code_cell("""\
summary = pd.DataFrame({
    'Dtypes': df.dtypes,
    'Missing': df.isnull().sum(),
    'Unique': df.nunique()
})
display(summary)
display(df.describe())
"""))

    # Stability class distribution
    cells.append(nbf.v4.new_markdown_cell("## Target Distribution (Stability)"))
    cells.append(nbf.v4.new_code_cell("""\
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(data=df, x='Stability', ax=ax[0], palette='viridis')
ax[0].set_title('Stability Class Counts')

df['Stability'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax[1], colors=sns.color_palette('viridis', 2))
ax[1].set_title('Stability Class Proportion')
ax[1].set_ylabel('')

plt.tight_layout()
plt.show()
"""))

    # Feature distributions
    cells.append(nbf.v4.new_markdown_cell("## Feature Distributions by Stability"))
    cells.append(nbf.v4.new_code_cell("""\
# Select some continuous numerical features
num_cols = ['Formation_Energy', 'Band_Gap', 'Density', 'Tolerance_Factor', 'Octahedral_Factor']
for col in num_cols:
    if col in df.columns:
        plt.figure(figsize=(8, 4))
        sns.histplot(data=df, x=col, hue='Stability', kde=True, palette='viridis', bins=30)
        plt.title(f'Distribution of {col}')
        plt.show()
"""))

    # Box plots
    cells.append(nbf.v4.new_markdown_cell("## Box Plots"))
    cells.append(nbf.v4.new_code_cell("""\
for col in num_cols:
    if col in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(data=df, x='Stability', y=col, palette='viridis')
        plt.title(f'{col} by Stability')
        plt.show()
"""))

    # Correlation heatmap
    cells.append(nbf.v4.new_markdown_cell("## Correlation Heatmap"))
    cells.append(nbf.v4.new_code_cell("""\
plt.figure(figsize=(14, 10))
corr = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.show()
"""))

    # Scatter plots
    cells.append(nbf.v4.new_markdown_cell("## Key Scatter Plots"))
    cells.append(nbf.v4.new_code_cell("""\
if 'Formation_Energy' in df.columns and 'Band_Gap' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x='Formation_Energy', y='Band_Gap', hue='Stability', palette='viridis', alpha=0.7)
    plt.title('Formation Energy vs Band Gap')
    plt.show()

if 'Tolerance_Factor' in df.columns and 'Density' in df.columns:
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x='Tolerance_Factor', y='Density', hue='Stability', palette='viridis', alpha=0.7)
    plt.title('Tolerance Factor vs Density')
    plt.show()
"""))

    # Pair plot (Top 5 features)
    cells.append(nbf.v4.new_markdown_cell("## Pair Plot of Top 5 Correlated Features"))
    cells.append(nbf.v4.new_code_cell("""\
# Get top 5 absolute correlations with target
top_corr = corr['Stability'].abs().sort_values(ascending=False).index[1:6]
if len(top_corr) == 5:
    sns.pairplot(df[list(top_corr) + ['Stability']], hue='Stability', palette='viridis', corner=True)
    plt.suptitle('Pair Plot of Top 5 Features', y=1.02)
    plt.show()
"""))

    # Violin plots
    cells.append(nbf.v4.new_markdown_cell("## Feature vs Stability Violin Plots"))
    cells.append(nbf.v4.new_code_cell("""\
for col in list(top_corr)[:3]:
    plt.figure(figsize=(6, 4))
    sns.violinplot(data=df, x='Stability', y=col, palette='viridis', inner="quartile")
    plt.title(f'Violin Plot: {col}')
    plt.show()
"""))

    # Insights
    cells.append(nbf.v4.new_markdown_cell("## Key Materials Science Insights"))
    cells.append(nbf.v4.new_code_cell("""\
print("Key Insights:")
if 'Tolerance_Factor' in df.columns:
    stable_tf_mean = df[df['Stability']==1]['Tolerance_Factor'].mean()
    print(f"- Tolerance factor mean for stable samples: {stable_tf_mean:.3f} (Ideal: 0.8-1.05)")
if 'Formation_Energy' in df.columns:
    stable_fe_mean = df[df['Stability']==1]['Formation_Energy'].mean()
    unstable_fe_mean = df[df['Stability']==0]['Formation_Energy'].mean()
    print(f"- Mean formation energy (Stable): {stable_fe_mean:.3f} eV/atom")
    print(f"- Mean formation energy (Unstable): {unstable_fe_mean:.3f} eV/atom")
if 'Band_Gap' in df.columns:
    stable_bg_mean = df[df['Stability']==1]['Band_Gap'].mean()
    print(f"- Mean band gap (Stable): {stable_bg_mean:.3f} eV")
"""))

    nb.cells = cells

    with open('notebooks/eda_report.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print("Notebook 'eda_report.ipynb' generated successfully.")

if __name__ == "__main__":
    create_eda_notebook()
