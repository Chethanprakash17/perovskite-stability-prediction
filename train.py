import pandas as pd
import numpy as np
import logging
import joblib
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.metrics import make_scorer, f1_score
from imblearn.over_sampling import SMOTE
import shap

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def train_and_select_model(data_path='data/processed/perovskite_clean.csv'):
    logging.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)

    target = 'Stability'
    X = df.drop(columns=[target])
    y = df[target]

    # Check for imbalance and apply SMOTE
    stability_ratio = y.value_counts()
    imbalance_ratio = max(stability_ratio[1]/stability_ratio[0], stability_ratio[0]/stability_ratio[1])
    if imbalance_ratio > 3:
        logging.info(f"Class imbalance detected (ratio: {imbalance_ratio:.2f}). Applying SMOTE.")
        smote = SMOTE(random_state=42)
        X, y = smote.fit_resample(X, y)

    # Stratified split 80/20
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Feature Selection: RFECV using Random Forest
    logging.info("Running RFECV for feature selection...")
    rf_selector = RandomForestClassifier(random_state=42, n_estimators=50, n_jobs=-1)
    rfecv = RFECV(estimator=rf_selector, step=1, cv=StratifiedKFold(5), scoring='f1_macro', n_jobs=-1)
    rfecv.fit(X_train, y_train)

    selected_features = X_train.columns[rfecv.support_].tolist()
    logging.info(f"Selected {len(selected_features)} features: {selected_features}")

    # Save feature config
    with open('models/feature_config.json', 'w') as f:
        json.dump({"selected_features": selected_features}, f, indent=4)

    X_train_sel = X_train[selected_features]
    X_test_sel = X_test[selected_features]

    # Define models
    models = {
        'Random Forest': (RandomForestClassifier(random_state=42, n_jobs=-1), {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        }),
        'XGBoost': (XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=-1), {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7]
        })
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_macro_scorer = make_scorer(f1_score, average='macro')

    best_model_name = None
    best_model = None
    best_score = 0
    best_params = None

    # Initial Coarse Search
    for name, (model, params) in models.items():
        logging.info(f"RandomizedSearchCV for {name}...")
        search = RandomizedSearchCV(model, param_distributions=params, n_iter=10,
                                    scoring=f1_macro_scorer, cv=cv, random_state=42, n_jobs=-1)
        search.fit(X_train_sel, y_train)

        logging.info(f"Best CV F1-macro for {name}: {search.best_score_:.4f}")

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model_name = name
            best_params = search.best_params_

    # Narrow down with GridSearchCV for the top model
    logging.info(f"GridSearchCV for top model: {best_model_name} with params: {best_params}")
    top_model_base = models[best_model_name][0]

    # Create narrow grid around best params
    grid_params = {}
    for k, v in best_params.items():
        if isinstance(v, int):
            grid_params[k] = [max(1, int(v*0.8)), v, int(v*1.2)]
        elif isinstance(v, float):
            grid_params[k] = [v*0.8, v, v*1.2]
        else:
            grid_params[k] = [v]

    grid_search = GridSearchCV(top_model_base, param_grid=grid_params, scoring=f1_macro_scorer, cv=cv, n_jobs=-1)
    grid_search.fit(X_train_sel, y_train)

    best_model = grid_search.best_estimator_
    logging.info(f"Final selected best model: {best_model_name} with score {grid_search.best_score_:.4f}")

    # Retrain best model on full train set
    best_model.fit(X_train_sel, y_train)

    # Save model
    joblib.dump(best_model, 'models/perovskite_model.pkl')

    # Save test set for evaluation later
    test_data = X_test_sel.copy()
    test_data['Stability'] = y_test
    test_data.to_csv('data/processed/test_set.csv', index=False)

    # Save training set for SHAP reference and nearest neighbors
    train_data = X_train_sel.copy()
    train_data['Stability'] = y_train
    train_data.to_csv('data/processed/train_set.csv', index=False)

    logging.info("Saved model and datasets.")

if __name__ == "__main__":
    train_and_select_model()
