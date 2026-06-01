import streamlit as st
import pandas as pd
import joblib
import json
import plotly.express as px
import plotly.graph_objects as GO
from predict import predict_stability
from dashboard.components import inject_custom_css, render_metric_card
import os
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Perovskite Stability Prediction Platform",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded"
)

inject_custom_css()

@st.cache_data
def load_data():
    if os.path.exists('data/processed/perovskite_clean.csv'):
        return pd.read_csv('data/processed/perovskite_clean.csv')
    return pd.DataFrame()

@st.cache_data
def load_metrics():
    if os.path.exists('models/evaluation_metrics.json'):
        with open('models/evaluation_metrics.json', 'r') as f:
            return json.load(f)
    return {}

df = load_data()
metrics = load_metrics()

st.sidebar.title("⬡ Navigation")
page = st.sidebar.radio("", ["Home", "Predict", "Analytics", "Model Report", "Compare Materials", "About"])

st.sidebar.markdown("---")
st.sidebar.subheader("Dataset Summary")
if not df.empty:
    st.sidebar.text(f"Samples: {len(df)}")
    st.sidebar.text(f"Features: {len(df.columns) - 1}")
    st.sidebar.text(f"Stable Ratio: {df['Stability'].mean():.1%}")

if page == "Home":
    st.markdown("""
    <div class="hero-banner">
        <h1>Perovskite Stability Prediction Platform</h1>
        <p>Accelerating materials discovery through AI</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Total Samples", len(df) if not df.empty else 0)
    with col2:
        render_metric_card("Model Accuracy", f"{metrics.get('accuracy', 0):.1%}")
    with col3:
        render_metric_card("Model ROC AUC", f"{metrics.get('roc_auc', 0):.2f}")
    with col4:
        render_metric_card("Dataset Status", "Clean & Processed")

    st.markdown("### Welcome")
    st.write("This platform uses machine learning to predict the thermodynamic stability of perovskite materials, bypassing expensive DFT simulations.")

elif page == "Predict":
    st.markdown("## Material Descriptor Input")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Physical Properties")
        form_eng = st.slider("Formation Energy (eV/atom)", -3.0, 1.0, -1.0, help="Negative = thermodynamically stable")
        band_gap = st.slider("Band Gap (eV)", 0.0, 6.0, 1.5, help="0 = metallic, >3 = insulator")
        density = st.slider("Density (g/cm³)", 3.0, 10.0, 5.0, help="Typical ABX₃: 4–7 g/cm³")
        tol_factor = st.slider("Tolerance Factor", 0.7, 1.1, 0.9, help="Goldschmidt: 0.8–1.05 = stable")
        elec_diff = st.slider("Electronegativity Diff", 0.0, 2.5, 1.0, help="A-B site electronegativity delta")

        st.subheader("Composition")
        c_a, c_b, c_x = st.columns(3)
        a_site = c_a.selectbox("A-site", ['Cs', 'Rb', 'K', 'Na', 'Li', 'MA', 'FA'])
        b_site = c_b.selectbox("B-site", ['Pb', 'Sn', 'Ge', 'Bi', 'Sb'])
        x_site = c_x.selectbox("X-site", ['I', 'Br', 'Cl'])

        predict_btn = st.button("Predict Stability", use_container_width=True)

    with col2:
        st.subheader("Prediction Results")
        if predict_btn:
            with st.spinner("Analyzing material..."):
                result = predict_stability(
                    formation_energy=form_eng,
                    band_gap=band_gap,
                    density=density,
                    tolerance_factor=tol_factor,
                    electronegativity_diff=elec_diff,
                    a_site=a_site, b_site=b_site, x_site=x_site
                )

                if result['prediction'] == "Stable":
                    st.markdown(f'<div style="text-align: center;"><span class="badge-stable">✓ STABLE</span></div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div style="text-align: center;"><span class="badge-unstable">✗ UNSTABLE</span></div>', unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                fig = GO.Figure(GO.Indicator(
                    mode="gauge+number",
                    value=result['stability_probability'] * 100,
                    title={'text': "Stability Probability"},
                    gauge={'axis': {'range': [0, 100]},
                           'bar': {'color': "#6C63FF"},
                           'steps': [
                               {'range': [0, 50], 'color': "#FED7D7"},
                               {'range': [50, 100], 'color': "#C6F6D5"}]}
                ))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)

                st.markdown(f"**Confidence:** {result['confidence']}")

                st.markdown("### AI Insights")
                if tol_factor >= 0.8 and tol_factor <= 1.05:
                    st.write("✓ Tolerance factor satisfies Goldschmidt criterion.")
                else:
                    st.write("⚠ Tolerance factor is outside the ideal range (0.8 - 1.05).")

                if form_eng < 0:
                    st.write("✓ Formation energy is negative, favoring thermodynamic stability.")
                else:
                    st.write("⚠ Positive formation energy indicates potential instability.")

                # Nearest Neighbors
                st.markdown("### Nearest Known Materials")
                for nn in result['similar_known_materials']:
                    st.write(f"- Material #{nn['index']} (Distance: {nn['distance']:.2f}) -> **{nn['label']}**")

elif page == "Analytics":
    st.header("Dataset Analytics")
    if not df.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Stability Distribution")
            fig_pie = px.pie(df, names='Stability', title="Class Balance", color_discrete_sequence=['#6C63FF', '#CBD5E0'])
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            st.subheader("Feature Distributions")
            num_cols = df.select_dtypes(include=np.number).columns.tolist()
            feature = st.selectbox("Select Feature", num_cols)
            if feature in df.columns:
                fig_hist = px.histogram(df, x=feature, color='Stability', marginal="box", color_discrete_sequence=['#6C63FF', '#E2E8F0'])
                st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Formation Energy vs Band Gap")
        if 'Formation_Energy' in df.columns and 'Band_Gap' in df.columns:
            fig_scatter = px.scatter(df, x='Formation_Energy', y='Band_Gap', color='Stability', color_discrete_sequence=['#6C63FF', '#CBD5E0'], opacity=0.7)
            st.plotly_chart(fig_scatter, use_container_width=True)

elif page == "Model Report":
    st.header("Model Evaluation Report")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
    col2.metric("F1 Score (Macro)", f"{metrics.get('f1_macro', 0):.2%}")
    col3.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.2f}")

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Performance Plots", "Feature Importance", "SHAP Explainability"])

    with tab1:
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.subheader("Confusion Matrix")
            if os.path.exists('assets/confusion_matrix.png'):
                st.image('assets/confusion_matrix.png', use_container_width=True)
        with img_col2:
            st.subheader("ROC Curve")
            if os.path.exists('assets/roc_curve.png'):
                st.image('assets/roc_curve.png', use_container_width=True)

        img_col3, img_col4 = st.columns(2)
        with img_col3:
            st.subheader("Precision-Recall Curve")
            if os.path.exists('assets/pr_curve.png'):
                st.image('assets/pr_curve.png', use_container_width=True)
        with img_col4:
            st.subheader("Learning Curve")
            if os.path.exists('assets/learning_curve.png'):
                st.image('assets/learning_curve.png', use_container_width=True)

    with tab2:
        st.subheader("Global Feature Importance")
        if os.path.exists('assets/feature_importance.png'):
            st.image('assets/feature_importance.png', use_container_width=True)

    with tab3:
        st.subheader("SHAP Global Summary")
        if os.path.exists('assets/shap_summary.png'):
            st.image('assets/shap_summary.png', use_container_width=True)
        st.subheader("SHAP Dependence (Top Feature)")
        if os.path.exists('assets/shap_dependence.png'):
            st.image('assets/shap_dependence.png', use_container_width=True)

elif page == "Compare Materials":
    st.header("Compare Materials")

    colA, colB = st.columns(2)

    with colA:
        st.subheader("Material A")
        form_eng_a = st.number_input("Formation Energy A", value=-1.5)
        tol_factor_a = st.number_input("Tolerance Factor A", value=0.95)
        band_gap_a = st.number_input("Band Gap A", value=1.5)

    with colB:
        st.subheader("Material B")
        form_eng_b = st.number_input("Formation Energy B", value=0.5)
        tol_factor_b = st.number_input("Tolerance Factor B", value=0.75)
        band_gap_b = st.number_input("Band Gap B", value=3.0)

    if st.button("Compare", use_container_width=True):
        resA = predict_stability(form_eng_a, band_gap_a, 5.0, tol_factor_a, 1.0)
        resB = predict_stability(form_eng_b, band_gap_b, 5.0, tol_factor_b, 1.0)

        c1, c2 = st.columns(2)
        c1.metric("Material A Probability", f"{resA['stability_probability']:.1%}")
        c2.metric("Material B Probability", f"{resB['stability_probability']:.1%}")

        diff = resA['stability_probability'] - resB['stability_probability']
        if diff > 0:
            st.success(f"Material A is {diff:.1%} more likely to be stable than Material B.")
        else:
            st.success(f"Material B is {-diff:.1%} more likely to be stable than Material A.")

elif page == "About":
    st.header("About the Project")
    st.markdown("""
    **Perovskite Stability Prediction Platform**

    *Abstract:*
    Perovskite materials are critical for next-generation solar cells and solid-state devices. Traditional stability characterization requires expensive DFT simulations and lab synthesis. This platform replaces that bottleneck with an AI-powered pipeline to predict thermodynamic stability directly from material descriptors.

    **Methodology:**
    1. **Data:** Synthetic/Aggregated datasets capturing key descriptors (Goldschmidt tolerance factor, Formation Energy, Band Gap, etc.).
    2. **Model:** Tuned Machine Learning Models (Logistic Regression / Random Forest) prioritizing F1-macro to handle class imbalances.
    3. **Deployment:** Streamlit-based interactive dashboard for real-time virtual screening.

    **Author:** Jules (AI Assistant)
    """)
