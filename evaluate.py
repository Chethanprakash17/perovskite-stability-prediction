import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import shap
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix, classification_report
from sklearn.model_selection import learning_curve
import os

def evaluate_model():
    if not os.path.exists('models/perovskite_model.pkl'):
        print("Model not found. Run train.py first.")
        return

    model = joblib.load('models/perovskite_model.pkl')
    test_df = pd.read_csv('data/processed/test_set.csv')
    train_df = pd.read_csv('data/processed/train_set.csv')

    with open('models/feature_config.json', 'r') as f:
        selected_features = json.load(f)['selected_features']

    X_test = test_df[selected_features]
    y_test = test_df['Stability']

    X_train = train_df[selected_features]
    y_train = train_df['Stability']

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro')
    rec_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan

    print("--- Model Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (Macro): {prec_macro:.4f}")
    print(f"Recall (Macro): {rec_macro:.4f}")
    print(f"F1 Score (Macro): {f1_macro:.4f}")
    if not np.isnan(auc):
        print(f"ROC AUC: {auc:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    metrics = {
        'accuracy': acc,
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'roc_auc': auc
    }
    with open('models/evaluation_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

    os.makedirs('assets', exist_ok=True)

    # 1. Confusion Matrix
    plt.figure(figsize=(6,5))
    cm = confusion_matrix(y_test, y_pred, normalize='true')
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='.2f', xticklabels=['Unstable', 'Stable'], yticklabels=['Unstable', 'Stable'])
    plt.title('Normalized Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('assets/confusion_matrix.png')
    plt.close()

    if y_prob is not None:
        # 2. ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, label=f'Model (AUC = {auc:.3f})', color='#6C63FF')
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
        plt.title('ROC Curve')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.legend()
        plt.savefig('assets/roc_curve.png')
        plt.close()

        # 3. Precision-Recall Curve
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        plt.figure(figsize=(6,5))
        plt.plot(rec, prec, label='Model', color='#6C63FF')
        plt.title('Precision-Recall Curve')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.legend()
        plt.savefig('assets/pr_curve.png')
        plt.close()

    # 4. Calibration Curve (Optional/Alternative: learning curve was requested and is already here)
    from sklearn.calibration import calibration_curve
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    plt.figure(figsize=(6,5))
    plt.plot(prob_pred, prob_true, marker='o', label='Model', color='#6C63FF')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.title('Calibration Curve')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.legend()
    plt.savefig('assets/calibration_curve.png')
    plt.close()

    # 5. Learning Curve
    train_sizes, train_scores, test_scores = learning_curve(model, X_train, y_train, cv=3, scoring='f1_macro', train_sizes=np.linspace(0.1, 1.0, 5))
    train_scores_mean = np.mean(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(6,5))
    plt.plot(train_sizes, train_scores_mean, label='Training score', marker='o')
    plt.plot(train_sizes, test_scores_mean, label='Cross-validation score', marker='s')
    plt.title('Learning Curve')
    plt.xlabel('Training Size')
    plt.ylabel('F1 Macro Score')
    plt.legend(loc="best")
    plt.savefig('assets/learning_curve.png')
    plt.close()

    # 6. Feature Importance
    plt.figure(figsize=(8,6))
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1][:15] # Top 15
        sns.barplot(x=importances[idx], y=np.array(selected_features)[idx], palette='viridis')
        plt.title('Top 15 Feature Importances')
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
        idx = np.argsort(importances)[::-1][:15]
        sns.barplot(x=importances[idx], y=np.array(selected_features)[idx], palette='viridis')
        plt.title('Top 15 Feature Coefficients')
    plt.tight_layout()
    plt.savefig('assets/feature_importance.png')
    plt.close()

    # 7. SHAP Interpretability
    print("Generating SHAP analysis...")
    try:
        if type(model).__name__ in ['RandomForestClassifier', 'XGBClassifier', 'GradientBoostingClassifier']:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model, X_train)

        X_sample = X_test.sample(min(200, len(X_test)), random_state=42)
        shap_values = explainer(X_sample)

        if isinstance(shap_values.values, list):
            sv = shap_values.values[1] # For class 1
            base = shap_values.base_values[1]
        elif len(shap_values.shape) == 3:
            sv = shap_values.values[:, :, 1]
            base = shap_values.base_values[:, 1]
        else:
            sv = shap_values.values
            base = shap_values.base_values

        plt.figure(figsize=(8,6))
        shap.summary_plot(sv, X_sample, show=False)
        plt.tight_layout()
        plt.savefig('assets/shap_summary.png')
        plt.close()

        top_feature = selected_features[np.argsort(np.mean(np.abs(sv), axis=0))[-1]]
        plt.figure(figsize=(8,6))
        shap.dependence_plot(top_feature, sv, X_sample, show=False)
        plt.tight_layout()
        plt.savefig('assets/shap_dependence.png')
        plt.close()

        print("SHAP plots saved successfully.")
    except Exception as e:
        print(f"Warning: Failed to generate SHAP plots: {e}")

    print("Evaluation completed. Plots saved to assets/")

if __name__ == "__main__":
    evaluate_model()
