import pandas as pd
import numpy as np
import logging
import joblib
import json
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def preprocess_data(raw_path='data/raw/synthetic_perovskites.csv', processed_path='data/processed/perovskite_clean.csv'):
    logging.info(f"Loading data from {raw_path}")
    try:
        df = pd.read_csv(raw_path)
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        return

    logging.info(f"Initial shape: {df.shape}")

    # 2. Deduplication
    df = df.drop_duplicates()

    # 3. Missing value analysis
    missing_rate = df.isnull().mean()
    cols_to_drop = missing_rate[missing_rate > 0.40].index
    if len(cols_to_drop) > 0:
        df = df.drop(columns=cols_to_drop)

    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    cat_cols = df.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # 4. Outlier detection
    if 'Density' in df.columns:
        df = df[df['Density'] >= 0]
    if 'Band_Gap' in df.columns:
        df = df[df['Band_Gap'] <= 20]

    # 6. Encoding
    # One-hot encode elements
    df = pd.get_dummies(df, columns=['A_site', 'B_site', 'X_site'], drop_first=False)

    # Space group encoding
    if 'Space_Group' in df.columns:
        df = pd.get_dummies(df, columns=['Space_Group'], drop_first=False)

    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)

    # Move 'Stability' to the end
    target = 'Stability'
    if target in df.columns:
        cols = [c for c in df.columns if c != target] + [target]
        df = df[cols]

    # 7. Scaling
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Compare StandardScaler and MinMaxScaler
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)

    scaler_std = StandardScaler()
    X_train_std = scaler_std.fit_transform(X_train)
    score_std = cross_val_score(rf, X_train_std, y_train, cv=3, scoring='f1_macro').mean()

    scaler_minmax = MinMaxScaler()
    X_train_minmax = scaler_minmax.fit_transform(X_train)
    score_minmax = cross_val_score(rf, X_train_minmax, y_train, cv=3, scoring='f1_macro').mean()

    if score_std >= score_minmax:
        logging.info(f"Selected StandardScaler (F1: {score_std:.4f} vs {score_minmax:.4f})")
        scaler = scaler_std
    else:
        logging.info(f"Selected MinMaxScaler (F1: {score_minmax:.4f} vs {score_std:.4f})")
        scaler = scaler_minmax

    # Scale entire dataset for consistency in processed file (as requested to just scale before training/saving)
    # Wait, the prompt says "Save — write cleaned dataset to data/processed/perovskite_clean.csv".
    # Better to save unscaled so EDA makes sense, and we apply scaling dynamically in train/predict, or scale only num cols.
    # Actually, the problem is LogisticRegression in train.py was used without scaling!
    # Let's save the scaled data directly so train.py uses scaled data.
    # We will only scale the continuous features.

    num_features = ['Formation_Energy', 'Band_Gap', 'Density', 'Tolerance_Factor',
                    'Octahedral_Factor', 'Electronegativity_Diff', 'Atomic_Radius_Ratio',
                    'Lattice_Parameter_a', 'Cell_Volume']
    num_features = [f for f in num_features if f in df.columns]

    scaler.fit(X_train[num_features])
    joblib.dump(scaler, 'models/feature_scaler.pkl')

    df[num_features] = scaler.transform(df[num_features])

    # 8. Class balance check & SMOTE
    # Apply SMOTE ONLY to training set?
    # The processed dataset is used by EDA, which should be done on the full dataset.
    # So we'll save the processed dataset, but SMOTE should be done inside train.py!
    # Let's revert and do SMOTE in train.py, but log it here.
    df.to_csv(processed_path, index=False)
    logging.info(f"Cleaned dataset saved to {processed_path}")

    data_dict = {col: str(df[col].dtype) for col in df.columns}
    with open('data/processed/data_dictionary.json', 'w') as f:
        json.dump(data_dict, f, indent=4)

    logging.info("Preprocessing complete.")

if __name__ == "__main__":
    preprocess_data()
