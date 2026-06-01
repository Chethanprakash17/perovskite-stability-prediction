import streamlit as st

def inject_custom_css():
    st.markdown("""
    <style>
    /* Global Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Colors and Accents */
    :root {
        --primary: #6C63FF;
        --bg-color: #F8F9FA;
        --text-color: #2D3748;
    }

    .stButton>button {
        background-color: var(--primary) !important;
        color: white !important;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        opacity: 0.9;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(108, 99, 255, 0.3);
    }

    /* Card Styling */
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        border: 1px solid #E2E8F0;
        text-align: center;
    }

    .metric-title {
        font-size: 0.9rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #2D3748;
    }

    /* Banners */
    .hero-banner {
        background: linear-gradient(135deg, #2b2b2b 0%, #1a1a1a 100%);
        color: white;
        padding: 40px 20px;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 30px;
    }

    .hero-banner h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 0%, #A0AEC0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-banner p {
        font-size: 1.2rem;
        color: #E2E8F0;
        margin-top: 10px;
        font-weight: 300;
    }

    /* Status Badges */
    .badge-stable {
        background-color: #C6F6D5;
        color: #22543D;
        padding: 8px 16px;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
        font-size: 1.2rem;
    }

    .badge-unstable {
        background-color: #FED7D7;
        color: #742A2A;
        padding: 8px 16px;
        border-radius: 999px;
        font-weight: 700;
        display: inline-block;
        font-size: 1.2rem;
    }
    </style>
    """, unsafe_allow_html=True)

def render_metric_card(title, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">{title}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)
