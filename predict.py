import joblib
import json
import pandas as pd
import numpy as np

MODEL_PATH = 'models/perovskite_model.pkl'
CONFIG_PATH = 'models/feature_config.json'
SCALER_PATH = 'models/feature_scaler.pkl'
TRAIN_DATA_PATH = 'data/processed/train_set.csv'

try:
    model = joblib.load(MODEL_PATH)
    with open(CONFIG_PATH, 'r') as f:
        selected_features = json.load(f)['selected_features']
    scaler = joblib.load(SCALER_PATH)
    train_df = pd.read_csv(TRAIN_DATA_PATH)
except Exception as e:
    model = None
    selected_features = []
    scaler = None
    train_df = None
    print(f"Warning: Could not load assets: {e}")

def determine_confidence(prob):
    if prob >= 0.90 or prob <= 0.10:
        return "Very High"
    elif 0.75 <= prob < 0.90 or 0.10 < prob <= 0.25:
        return "High"
    elif 0.60 <= prob < 0.75 or 0.25 < prob <= 0.40:
        return "Medium"
    else:
        return "Low"

def predict_stability(formation_energy, band_gap, density, tolerance_factor, electronegativity_diff,
                      atomic_radius_ratio=1.0, lattice_parameter=6.0, cell_volume=216.0,
                      a_site='Cs', b_site='Pb', x_site='I', space_group=221.0) -> dict:

    if model is None or scaler is None:
        raise ValueError("Model or scaler not loaded.")

    # Construct base dictionary matching raw numeric names before scaling
    input_data = {
        'Formation_Energy': formation_energy,
        'Band_Gap': band_gap,
        'Density': density,
        'Tolerance_Factor': tolerance_factor,
        'Octahedral_Factor': tolerance_factor * 0.9, # approximate for UI simplicity if not asked
        'Electronegativity_Diff': electronegativity_diff,
        'Atomic_Radius_Ratio': atomic_radius_ratio,
        'Lattice_Parameter_a': lattice_parameter,
        'Cell_Volume': cell_volume
    }

    # Scale numeric features
    num_features = ['Formation_Energy', 'Band_Gap', 'Density', 'Tolerance_Factor',
                    'Octahedral_Factor', 'Electronegativity_Diff', 'Atomic_Radius_Ratio',
                    'Lattice_Parameter_a', 'Cell_Volume']

    # Get scaler feature names to ensure order
    scaler_feature_names = getattr(scaler, 'feature_names_in_', num_features)
    df_to_scale = pd.DataFrame([input_data], columns=scaler_feature_names)
    scaled_nums = scaler.transform(df_to_scale)[0]

    for i, col in enumerate(scaler_feature_names):
        input_data[col] = scaled_nums[i]

    # Map categorical
    for feat in selected_features:
        if feat.startswith('A_site_'):
            input_data[feat] = 1.0 if feat == f'A_site_{a_site}' else 0.0
        elif feat.startswith('B_site_'):
            input_data[feat] = 1.0 if feat == f'B_site_{b_site}' else 0.0
        elif feat.startswith('X_site_'):
            input_data[feat] = 1.0 if feat == f'X_site_{x_site}' else 0.0
        elif feat.startswith('Space_Group_'):
            input_data[feat] = 1.0 if feat == f'Space_Group_{space_group}' else 0.0
        elif feat not in input_data:
            input_data[feat] = 0.0

    df = pd.DataFrame([input_data])[selected_features]

    # Predict
    prob = model.predict_proba(df)[0][1]
    pred_class = int(prob >= 0.5)
    prediction_label = "Stable" if pred_class == 1 else "Unstable"
    confidence = determine_confidence(prob)

    # Nearest Neighbors (Euclidean distance on selected scaled features)
    nearest_materials = []
    if train_df is not None:
        X_train = train_df[selected_features].values
        distances = np.linalg.norm(X_train - df.values[0], axis=1)
        nearest_idx = np.argsort(distances)[:3]
        for idx in nearest_idx:
            nearest_materials.append({
                "index": int(idx),
                "distance": float(distances[idx]),
                "label": "Stable" if train_df.iloc[idx]['Stability'] == 1 else "Unstable"
            })

    # Quick Mock of SHAP values for the top few features (real SHAP will be done in evaluate, this is for UI speed)
    # Using TreeExplainer is fast for Random Forest
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(df)
        if isinstance(shap_values, list): # For classification might return list
            shap_vals = shap_values[1][0]
        else:
            shap_vals = shap_values[0]

        feature_contributions = dict(zip(selected_features, shap_vals))
    except Exception as e:
        feature_contributions = {}

    return {
        "prediction": prediction_label,
        "stability_probability": float(prob),
        "confidence": confidence,
        "feature_contributions": feature_contributions,
        "similar_known_materials": nearest_materials
    }
