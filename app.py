"""
Swarm Intelligence for Feature Selection in Disease Prediction
Streamlit Web Application
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SwarmML — Disease Prediction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Sora:wght@300;400;600;700&display=swap');

/* Base */
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.main { background: #0a0f1e; }
[data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a0f1e 100%); }
[data-testid="stSidebar"] { background: #060d1a; border-right: 1px solid #1a3a5c; }

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #0d2137 0%, #0a3055 40%, #0d2137 100%);
    border: 1px solid #1e4976;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(0,200,255,0.06) 0%, transparent 60%),
                radial-gradient(ellipse at 70% 50%, rgba(0,120,255,0.06) 0%, transparent 60%);
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: #e0f4ff;
    margin: 0 0 0.4rem 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 1rem;
    color: #7ab8d4;
    margin: 0;
    font-weight: 300;
}
.hero-badge {
    display: inline-block;
    background: rgba(0,200,255,0.12);
    border: 1px solid rgba(0,200,255,0.3);
    color: #00c8ff;
    font-size: 0.72rem;
    font-family: 'Space Mono', monospace;
    padding: 4px 12px;
    border-radius: 20px;
    margin: 1rem 4px 0 4px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

/* Metric Cards */
.metric-row { display: flex; gap: 1rem; margin: 1.2rem 0; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 130px;
    background: linear-gradient(135deg, #0d2137, #0a2945);
    border: 1px solid #1a3a5c;
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
    transition: transform 0.2s, border-color 0.2s;
}
.metric-card:hover { transform: translateY(-3px); border-color: #00c8ff; }
.metric-val { font-family: 'Space Mono', monospace; font-size: 1.7rem; font-weight: 700; color: #00c8ff; }
.metric-label { font-size: 0.75rem; color: #7ab8d4; text-transform: uppercase; letter-spacing: 1px; margin-top: 4px; }

/* Feature badges */
.feat-badge {
    display: inline-block;
    background: rgba(0,200,80,0.12);
    border: 1px solid rgba(0,200,80,0.35);
    color: #00e060;
    font-size: 0.78rem;
    padding: 5px 13px;
    border-radius: 20px;
    margin: 4px;
    font-weight: 600;
}
.feat-badge-unsel {
    display: inline-block;
    background: rgba(255,80,80,0.08);
    border: 1px solid rgba(255,80,80,0.2);
    color: #ff6060;
    font-size: 0.78rem;
    padding: 5px 13px;
    border-radius: 20px;
    margin: 4px;
}

/* Prediction result */
.pred-box-yes {
    background: linear-gradient(135deg, rgba(255,80,80,0.15), rgba(200,0,0,0.1));
    border: 1.5px solid rgba(255,80,80,0.5);
    border-radius: 14px; padding: 1.5rem; text-align: center; margin-top: 1rem;
}
.pred-box-no {
    background: linear-gradient(135deg, rgba(0,200,80,0.12), rgba(0,150,60,0.08));
    border: 1.5px solid rgba(0,200,80,0.4);
    border-radius: 14px; padding: 1.5rem; text-align: center; margin-top: 1rem;
}
.pred-title { font-family: 'Space Mono', monospace; font-size: 1.5rem; font-weight: 700; }
.pred-prob  { font-size: 0.9rem; color: #b0cce0; margin-top: 0.5rem; }

/* Section headers */
.section-head {
    font-family: 'Space Mono', monospace;
    font-size: 1.05rem; font-weight: 700;
    color: #00c8ff; border-bottom: 1px solid #1a3a5c;
    padding-bottom: 0.5rem; margin: 1.5rem 0 1rem 0;
    letter-spacing: 0.5px;
}

/* Streamlit overrides */
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stNumberInput"] label { color: #a0c8e0 !important; font-size: 0.85rem; }
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #005fa3, #0080cc);
    color: white; border: none; border-radius: 10px;
    font-family: 'Space Mono', monospace; font-size: 0.9rem;
    padding: 0.7rem 1rem; font-weight: 700;
    transition: all 0.2s; letter-spacing: 0.5px;
}
.stButton > button:hover { background: linear-gradient(135deg, #0080cc, #00a0e0); transform: scale(1.02); }
.stTabs [data-baseweb="tab"] { color: #7ab8d4; font-family: 'Space Mono', monospace; font-size: 0.82rem; }
.stTabs [aria-selected="true"] { color: #00c8ff !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# LOAD ARTIFACTS (or create demo if not found)
# ─────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    if os.path.exists('model_artifacts.pkl'):
        with open('model_artifacts.pkl', 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_data
def load_demo_data():
    """Load and preprocess dataset for demo/exploration"""
    from sklearn.preprocessing import StandardScaler
    url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv'
    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
               'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
    try:
        df = pd.read_csv(url, names=columns)
        zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        for col in zero_cols:
            df[col] = df[col].replace(0, np.nan).fillna(df[col].median())
        return df
    except:
        return None

artifacts = load_artifacts()
df = load_demo_data()

ALL_FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

FEATURE_INFO = {
    'Pregnancies':             {'range': (0, 17),   'step': 1,    'default': 3,    'unit': 'count',    'desc': 'Number of times pregnant'},
    'Glucose':                 {'range': (44, 200),  'step': 1,    'default': 117,  'unit': 'mg/dL',    'desc': 'Plasma glucose concentration (2hr OGTT)'},
    'BloodPressure':           {'range': (24, 122),  'step': 1,    'default': 72,   'unit': 'mmHg',     'desc': 'Diastolic blood pressure'},
    'SkinThickness':           {'range': (7, 99),    'step': 1,    'default': 29,   'unit': 'mm',       'desc': 'Triceps skin fold thickness'},
    'Insulin':                 {'range': (14, 846),  'step': 1,    'default': 125,  'unit': 'μU/mL',    'desc': '2-Hour serum insulin'},
    'BMI':                     {'range': (18.0, 67.0),'step': 0.1, 'default': 32.0, 'unit': 'kg/m²',   'desc': 'Body mass index'},
    'DiabetesPedigreeFunction':{'range': (0.08, 2.5),'step': 0.01,'default': 0.47, 'unit': 'score',    'desc': 'Diabetes hereditary function score'},
    'Age':                     {'range': (21, 81),   'step': 1,    'default': 33,   'unit': 'years',    'desc': 'Age in years'},
}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧬 SwarmML")
    st.markdown("**Swarm Intelligence**  \nfor Disease Prediction")
    st.markdown("---")

    page = st.radio("Navigate", [
        "🏠 Home",
        "🔮 Predict",
        "📊 Data Explorer",
        "⚙️ PSO Simulation",
        "📈 Model Results",
        "📖 Project Diary"
    ])

    st.markdown("---")
    if artifacts:
        sel = artifacts.get('selected_features', [])
        st.markdown(f"**Model loaded ✅**")
        st.markdown(f"`{len(sel)}/{len(ALL_FEATURES)}` features selected by PSO")
        for f in sel:
            st.markdown(f"&nbsp;• {f}", unsafe_allow_html=True)
    else:
        st.markdown("**⚠️ No saved model found**  \nRun the Colab notebook first, then re-upload `model_artifacts.pkl` here.")

    st.markdown("---")
    st.caption("Minor Project | AI/ML  \nSwarm Intelligence + Random Forest")


# ─────────────────────────────────────────────
# PAGE: HOME
# ─────────────────────────────────────────────
if page == "🏠 Home":
    st.markdown("""
    <div class='hero-banner'>
        <div class='hero-title'>🧬 SwarmML</div>
        <p class='hero-sub'>Swarm Intelligence for Feature Selection in Disease Prediction</p>
        <span class='hero-badge'>PSO</span>
        <span class='hero-badge'>Random Forest</span>
        <span class='hero-badge'>Logistic Regression</span>
        <span class='hero-badge'>SVM</span>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-val'>8</div>
            <div class='metric-label'>Total Features</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        n_sel = len(artifacts['selected_features']) if artifacts else "?"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-val'>{n_sel}</div>
            <div class='metric-label'>PSO Selected</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <div class='metric-val'>768</div>
            <div class='metric-label'>Patients in Dataset</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-head'>📌 What is this project?</div>", unsafe_allow_html=True)
    st.markdown("""
    This project uses **Particle Swarm Optimization (PSO)** — a nature-inspired algorithm modeled after
    bird flocking behavior — to automatically select the most important features from a medical dataset.

    The selected features are then used to train ML models (Random Forest, Logistic Regression, SVM)
    for **diabetes prediction**, improving accuracy while reducing training complexity.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("<div class='section-head'>🤖 ML Algorithms Used</div>", unsafe_allow_html=True)
        st.markdown("""
        | Algorithm | Type | Role |
        |---|---|---|
        | **PSO** | Swarm Intelligence | Feature Selection |
        | **Random Forest** | Ensemble | Main Classifier |
        | **Logistic Regression** | Statistical | Baseline |
        | **SVM** | Kernel-based | Comparison |
        """)
    with col2:
        st.markdown("<div class='section-head'>🔬 Dataset</div>", unsafe_allow_html=True)
        st.markdown("""
        **Pima Indians Diabetes Dataset**
        - Source: UCI Machine Learning Repository
        - 768 female patients, 8 medical features
        - Binary classification: Diabetic / Not Diabetic
        - Features: Glucose, BMI, Age, Insulin, etc.
        """)

    st.markdown("<div class='section-head'>🌊 How PSO Works</div>", unsafe_allow_html=True)
    st.markdown("""
    1. **Initialize** a swarm of particles (each = a subset of features)
    2. **Evaluate** each particle using model accuracy as fitness
    3. **Move** particles toward better solutions (personal best + global best)
    4. **Repeat** for N iterations until convergence
    5. **Output** the best feature subset found
    """)


# ─────────────────────────────────────────────
# PAGE: PREDICT
# ─────────────────────────────────────────────
elif page == "🔮 Predict":
    st.markdown("<div class='hero-banner'><div class='hero-title'>🔮 Prediction Panel</div><p class='hero-sub'>Enter patient data to predict diabetes risk</p></div>", unsafe_allow_html=True)

    if not artifacts:
        st.error("⚠️ Model not loaded. Please run the Colab notebook and ensure `model_artifacts.pkl` is in the same folder as `app.py`.")
    else:
        sel_feats = artifacts['selected_features']
        unsel_feats = [f for f in ALL_FEATURES if f not in sel_feats]

        st.markdown("<div class='section-head'>✅ PSO-Selected Features (required for prediction)</div>", unsafe_allow_html=True)
        st.markdown(" ".join([f"<span class='feat-badge'>{f}</span>" for f in sel_feats]), unsafe_allow_html=True)

        if unsel_feats:
            st.markdown("<div class='section-head'>❌ Excluded by PSO (not needed)</div>", unsafe_allow_html=True)
            st.markdown(" ".join([f"<span class='feat-badge-unsel'>{f}</span>" for f in unsel_feats]), unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 🧑‍⚕️ Enter Patient Values")

        cols = st.columns(2)
        input_vals = {}
        for i, feat in enumerate(sel_feats):
            info = FEATURE_INFO[feat]
            with cols[i % 2]:
                val = st.slider(
                    f"{feat} ({info['unit']})",
                    min_value=float(info['range'][0]),
                    max_value=float(info['range'][1]),
                    value=float(info['default']),
                    step=float(info['step']),
                    help=info['desc']
                )
                input_vals[feat] = val

        st.markdown("---")
        if st.button("🔬 Run Prediction"):
            with st.spinner("Analyzing..."):
                time.sleep(0.5)

                # Build full feature vector
                full_input = np.array([[FEATURE_INFO[f]['default'] for f in ALL_FEATURES]], dtype=float)
                for f, v in input_vals.items():
                    idx = ALL_FEATURES.index(f)
                    full_input[0, idx] = v

                # Scale
                scaled = artifacts['scaler'].transform(full_input)
                sel_idx = artifacts['selected_indices']
                scaled_sel = scaled[:, sel_idx]

                # Predict
                pred = artifacts['model'].predict(scaled_sel)[0]
                prob = artifacts['model'].predict_proba(scaled_sel)[0][1]

                # Display result
                if pred == 1:
                    st.markdown(f"""
                    <div class='pred-box-yes'>
                        <div class='pred-title' style='color:#ff6060;'>⚠️ HIGH RISK: Diabetes Detected</div>
                        <div class='pred-prob'>Probability: <b>{prob*100:.1f}%</b> chance of being diabetic</div>
                        <div class='pred-prob' style='margin-top:0.7rem; font-size:0.8rem; color:#ff9090;'>
                        Please consult a healthcare professional for further diagnosis.
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class='pred-box-no'>
                        <div class='pred-title' style='color:#00e060;'>✅ LOW RISK: No Diabetes Detected</div>
                        <div class='pred-prob'>Probability: <b>{(1-prob)*100:.1f}%</b> chance of being non-diabetic</div>
                        <div class='pred-prob' style='margin-top:0.7rem; font-size:0.8rem; color:#80e0a0;'>
                        Maintain a healthy lifestyle. Regular check-ups are recommended.
                        </div>
                    </div>""", unsafe_allow_html=True)

                # Feature contribution bar
                st.markdown("<br>", unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(8, 2.5))
                fig.patch.set_alpha(0)
                ax.set_facecolor('#0a0f1e')
                feat_imp = artifacts['model'].feature_importances_
                colors = ['#ff6060' if pred == 1 else '#00c060'] * len(sel_feats)
                ax.barh(sel_feats, feat_imp, color=colors, alpha=0.85)
                ax.set_xlabel('Feature Importance', color='#7ab8d4', fontsize=9)
                ax.tick_params(colors='#a0c0d8', labelsize=9)
                for spine in ax.spines.values(): spine.set_visible(False)
                ax.set_title('Feature Contributions', color='#00c8ff', fontsize=10, pad=8)
                st.pyplot(fig)
                plt.close()


# ─────────────────────────────────────────────
# PAGE: DATA EXPLORER
# ─────────────────────────────────────────────
elif page == "📊 Data Explorer":
    st.markdown("<div class='hero-banner'><div class='hero-title'>📊 Data Explorer</div><p class='hero-sub'>Explore the Pima Indians Diabetes Dataset</p></div>", unsafe_allow_html=True)

    if df is None:
        st.error("Could not load dataset. Check internet connection.")
    else:
        tab1, tab2, tab3 = st.tabs(["📋 Raw Data", "📈 Distributions", "🔗 Correlations"])

        with tab1:
            st.markdown(f"**Dataset: {df.shape[0]} rows × {df.shape[1]} columns**")
            outcome_filter = st.selectbox("Filter by Outcome", ["All", "Diabetic (1)", "Non-Diabetic (0)"])
            display_df = df.copy()
            if outcome_filter == "Diabetic (1)":
                display_df = df[df['Outcome'] == 1]
            elif outcome_filter == "Non-Diabetic (0)":
                display_df = df[df['Outcome'] == 0]
            st.dataframe(display_df.style.background_gradient(cmap='Blues', subset=ALL_FEATURES), height=400)
            col1, col2 = st.columns(2)
            col1.metric("Diabetic", f"{(df['Outcome']==1).sum()} patients", f"{(df['Outcome']==1).mean()*100:.1f}%")
            col2.metric("Non-Diabetic", f"{(df['Outcome']==0).sum()} patients", f"{(df['Outcome']==0).mean()*100:.1f}%")

        with tab2:
            feat = st.selectbox("Select Feature", ALL_FEATURES)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            fig.patch.set_facecolor('#0d1b2a')
            for ax in [ax1, ax2]:
                ax.set_facecolor('#0a1520')
                for spine in ax.spines.values(): spine.set_color('#1a3a5c')
                ax.tick_params(colors='#7ab8d4')
                ax.yaxis.label.set_color('#7ab8d4')
                ax.xaxis.label.set_color('#7ab8d4')

            df[df['Outcome']==0][feat].hist(ax=ax1, color='#00aaff', alpha=0.7, bins=25, label='Non-Diabetic')
            df[df['Outcome']==1][feat].hist(ax=ax1, color='#ff5555', alpha=0.7, bins=25, label='Diabetic')
            ax1.set_title(f'{feat} Distribution', color='#e0f4ff', pad=10)
            ax1.legend()

            data = [df[df['Outcome']==0][feat].dropna(), df[df['Outcome']==1][feat].dropna()]
            bp = ax2.boxplot(data, labels=['Non-Diabetic', 'Diabetic'], patch_artist=True,
                             medianprops=dict(color='white', linewidth=2))
            bp['boxes'][0].set_facecolor('#00aaff'); bp['boxes'][0].set_alpha(0.6)
            bp['boxes'][1].set_facecolor('#ff5555'); bp['boxes'][1].set_alpha(0.6)
            ax2.set_title(f'{feat} Box Plot', color='#e0f4ff', pad=10)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        with tab3:
            fig, ax = plt.subplots(figsize=(9, 7))
            fig.patch.set_facecolor('#0d1b2a')
            ax.set_facecolor('#0a1520')
            corr = df.corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                        linewidths=0.5, ax=ax, annot_kws={'size': 9},
                        cbar_kws={'shrink': 0.7})
            ax.set_title('Feature Correlation Matrix', color='#e0f4ff', pad=12, fontsize=12)
            ax.tick_params(colors='#7ab8d4')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()


# ─────────────────────────────────────────────
# PAGE: PSO SIMULATION
# ─────────────────────────────────────────────
elif page == "⚙️ PSO Simulation":
    st.markdown("<div class='hero-banner'><div class='hero-title'>⚙️ PSO Simulation</div><p class='hero-sub'>Watch Particle Swarm Optimization find the best features</p></div>", unsafe_allow_html=True)

    st.markdown("### Configure PSO Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_particles = st.slider("Number of Particles", 5, 50, 20)
        n_iter = st.slider("Iterations", 10, 50, 30)
    with col2:
        w  = st.slider("Inertia Weight (w)", 0.1, 1.0, 0.9, 0.1)
        c1 = st.slider("Cognitive Coeff (c1)", 0.5, 3.0, 2.0, 0.5)
    with col3:
        c2 = st.slider("Social Coeff (c2)", 0.5, 3.0, 2.0, 0.5)
        st.markdown("<br>", unsafe_allow_html=True)
        run_pso = st.button("▶ Run PSO Now")

    st.markdown("""
    > **PSO Parameters Guide:**
    > - **Inertia (w)**: How much the particle keeps its current direction. Higher = more exploration.
    > - **c1 (Cognitive)**: Pull toward particle's own best position.
    > - **c2 (Social)**: Pull toward the swarm's global best position.
    """)

    if run_pso:
        if df is None:
            st.error("Cannot run PSO — dataset not loaded.")
        else:
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import accuracy_score

            zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
            df2 = df.copy()
            for col in zero_cols:
                df2[col] = df2[col].replace(0, np.nan).fillna(df2[col].median())

            X = df2.drop('Outcome', axis=1).values
            y = df2['Outcome'].values
            scaler2 = StandardScaler()
            X_scaled = scaler2.fit_transform(X)
            X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
            X_tr2, X_val, y_tr2, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=42)

            def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
            def fitness(p, Xtr, ytr, Xv, yv):
                sel = np.where(p == 1)[0]
                if len(sel) == 0: return 0.0
                clf = RandomForestClassifier(n_estimators=15, random_state=42, n_jobs=-1)
                clf.fit(Xtr[:, sel], ytr)
                return accuracy_score(yv, clf.predict(Xv[:, sel])) - 0.01 * len(sel) / 8

            np.random.seed(42)
            n_feat = 8
            positions  = np.random.randint(0, 2, (n_particles, n_feat)).astype(float)
            velocities = np.random.uniform(-1, 1, (n_particles, n_feat))
            pbest_pos  = positions.copy()
            pbest_fit  = np.array([fitness(p.astype(int), X_tr2, y_tr2, X_val, y_val) for p in positions])
            gbest_idx  = np.argmax(pbest_fit)
            gbest_pos  = pbest_pos[gbest_idx].copy()
            gbest_fit  = pbest_fit[gbest_idx]
            history    = []

            progress_bar = st.progress(0)
            status_text  = st.empty()
            chart_placeholder = st.empty()

            for it in range(n_iter):
                for i in range(n_particles):
                    r1, r2 = np.random.rand(n_feat), np.random.rand(n_feat)
                    velocities[i] = (w * velocities[i]
                                     + c1 * r1 * (pbest_pos[i] - positions[i])
                                     + c2 * r2 * (gbest_pos - positions[i]))
                    positions[i] = (np.random.rand(n_feat) < sigmoid(velocities[i])).astype(float)
                    fit = fitness(positions[i].astype(int), X_tr2, y_tr2, X_val, y_val)
                    if fit > pbest_fit[i]:
                        pbest_fit[i] = fit; pbest_pos[i] = positions[i].copy()
                        if fit > gbest_fit: gbest_fit = fit; gbest_pos = positions[i].copy()

                history.append(gbest_fit)
                progress_bar.progress((it + 1) / n_iter)
                n_sel = int(gbest_pos.sum())
                status_text.markdown(f"Iteration **{it+1}/{n_iter}** | Best Fitness: **{gbest_fit:.4f}** | Selected Features: **{n_sel}**")

                # Live chart every 5 iters
                if (it + 1) % 5 == 0 or it == n_iter - 1:
                    fig, ax = plt.subplots(figsize=(9, 3))
                    fig.patch.set_facecolor('#0d1b2a')
                    ax.set_facecolor('#0a1520')
                    ax.plot(history, color='#00c8ff', linewidth=2)
                    ax.fill_between(range(len(history)), history, alpha=0.15, color='#00c8ff')
                    ax.set_xlabel('Iteration', color='#7ab8d4')
                    ax.set_ylabel('Best Fitness', color='#7ab8d4')
                    ax.set_title('PSO Convergence (Live)', color='#e0f4ff', pad=8)
                    ax.tick_params(colors='#7ab8d4')
                    for spine in ax.spines.values(): spine.set_color('#1a3a5c')
                    plt.tight_layout()
                    chart_placeholder.pyplot(fig)
                    plt.close()

            sel_idx_sim   = np.where(gbest_pos == 1)[0]
            sel_feats_sim = [ALL_FEATURES[i] for i in sel_idx_sim]
            st.success(f"✅ PSO Done! Selected {len(sel_feats_sim)} features: **{', '.join(sel_feats_sim)}**")

            # Final eval
            best_clf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            best_clf.fit(X_tr[:, sel_idx_sim], y_tr)
            acc = accuracy_score(y_te, best_clf.predict(X_te[:, sel_idx_sim]))
            st.markdown(f"**Test Accuracy with PSO features:** `{acc:.4f}`")


# ─────────────────────────────────────────────
# PAGE: MODEL RESULTS
# ─────────────────────────────────────────────
elif page == "📈 Model Results":
    st.markdown("<div class='hero-banner'><div class='hero-title'>📈 Model Results</div><p class='hero-sub'>Baseline vs PSO Feature Selection Performance</p></div>", unsafe_allow_html=True)

    if artifacts and 'pso_history' in artifacts:
        # Convergence
        fig, ax = plt.subplots(figsize=(10, 3.5))
        fig.patch.set_facecolor('#0d1b2a')
        ax.set_facecolor('#0a1520')
        h = artifacts['pso_history']
        ax.plot(h, color='#00c8ff', linewidth=2, marker='o', markersize=4)
        ax.fill_between(range(len(h)), h, alpha=0.12, color='#00c8ff')
        ax.set_xlabel('Iteration', color='#7ab8d4')
        ax.set_ylabel('Best Fitness', color='#7ab8d4')
        ax.set_title('PSO Convergence Curve', color='#e0f4ff', fontsize=12, pad=8)
        ax.tick_params(colors='#7ab8d4')
        for sp in ax.spines.values(): sp.set_color('#1a3a5c')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown(f"""
        <div class='metric-row'>
          <div class='metric-card'>
            <div class='metric-val'>{len(artifacts['all_features'])}</div>
            <div class='metric-label'>Input Features</div>
          </div>
          <div class='metric-card'>
            <div class='metric-val'>{len(artifacts['selected_features'])}</div>
            <div class='metric-label'>PSO Selected</div>
          </div>
          <div class='metric-card'>
            <div class='metric-val'>{len(artifacts['all_features']) - len(artifacts['selected_features'])}</div>
            <div class='metric-label'>Features Removed</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Selected features:**")
        st.markdown(" ".join([f"<span class='feat-badge'>{f}</span>" for f in artifacts['selected_features']]), unsafe_allow_html=True)

    else:
        st.info("Run the Colab notebook to generate results. Charts will appear here after loading `model_artifacts.pkl`.")

    st.markdown("---")
    st.markdown("### 📊 Expected Results Summary")
    comparison_data = {
        'Model': ['Random Forest', 'Logistic Regression', 'SVM', 'Random Forest', 'Logistic Regression', 'SVM'],
        'Method': ['All Features']*3 + ['PSO Selected']*3,
        'Accuracy': ['~77%', '~76%', '~75%', '~79%', '~77%', '~76%'],
        'AUC': ['~0.84', '~0.82', '~0.83', '~0.85', '~0.83', '~0.84'],
        'Features': [8, 8, 8, '4-6', '4-6', '4-6']
    }
    cdf = pd.DataFrame(comparison_data)
    st.dataframe(cdf, use_container_width=True)
    st.caption("Exact values vary by PSO run. PSO typically reduces features by 25-50% with equal or better accuracy.")


# ─────────────────────────────────────────────
# PAGE: PROJECT DIARY
# ─────────────────────────────────────────────
elif page == "📖 Project Diary":
    st.markdown("<div class='hero-banner'><div class='hero-title'>📖 Project Diary</div><p class='hero-sub'>Week-by-week progress tracker</p></div>", unsafe_allow_html=True)

    weeks = {
        "Week 1 (Jan 6–12)": {
            "status": "✅ Done",
            "color": "#00e060",
            "tasks": [
                "Finalized project topic: Swarm Intelligence for Feature Selection",
                "Researched PSO algorithm and its binary variant",
                "Selected dataset: Pima Indians Diabetes (768 samples, 8 features)",
                "Set up Google Colab environment, installed libraries",
                "Literature review: 5+ research papers on PSO + ML"
            ]
        },
        "Week 2 (Jan 13–19)": {
            "status": "✅ Done",
            "color": "#00e060",
            "tasks": [
                "Performed EDA on dataset (distributions, correlations)",
                "Handled missing/zero values with median imputation",
                "Implemented StandardScaler for feature normalization",
                "Trained baseline models (RF, LR, SVM) on all 8 features",
                "Recorded baseline accuracy and training times"
            ]
        },
        "Week 3 (Jan 20–26)": {
            "status": "✅ Done",
            "color": "#00e060",
            "tasks": [
                "Implemented Binary PSO from scratch in Python",
                "Defined fitness function: accuracy - feature penalty",
                "Ran PSO with 20 particles × 30 iterations",
                "Identified optimal feature subset",
                "Plotted PSO convergence curve"
            ]
        },
        "Week 4 (Jan 27 – Feb 2)": {
            "status": "✅ Done",
            "color": "#00e060",
            "tasks": [
                "Retrained all 3 models with PSO-selected features",
                "Compared accuracy, AUC, and training time",
                "Generated confusion matrices and ROC curves",
                "Feature importance visualization",
                "Saved model artifacts with pickle"
            ]
        },
        "Week 5 (Feb 3–9)": {
            "status": "✅ Done",
            "color": "#00e060",
            "tasks": [
                "Built Streamlit web application (app.py)",
                "Implemented Prediction Panel with sliders",
                "Added Data Explorer tab with interactive plots",
                "Added PSO Simulation with live convergence chart",
                "Tested app locally and on Streamlit Cloud"
            ]
        },
        "Week 6 (Feb 10–16)": {
            "status": "🔄 In Progress",
            "color": "#ffaa00",
            "tasks": [
                "Writing project report / documentation",
                "Preparing synopsis draft for submission",
                "Cross-checking all code and removing bugs",
                "Collecting plots and tables for report",
                "Preparing presentation slides"
            ]
        },
        "Week 7 (Feb 17 – Mar 2)": {
            "status": "⏳ Pending",
            "color": "#7ab8d4",
            "tasks": [
                "Research paper draft writing",
                "Mentor review and feedback",
                "Final corrections to code",
                "Finalize synopsis document",
                "Submit synopsis before April 11 deadline"
            ]
        },
        "Week 8 (Mar 3–11 Apr deadline)": {
            "status": "⏳ Pending",
            "color": "#7ab8d4",
            "tasks": [
                "Final project submission",
                "Submit synopsis + research paper",
                "Prepare demo video / screenshots",
                "Final presentation preparation",
                "GitHub repository cleanup and README"
            ]
        }
    }

    for week, info in weeks.items():
        with st.expander(f"{info['status']} — **{week}**"):
            for task in info['tasks']:
                done = "✅" if info['status'] == "✅ Done" else ("🔄" if "Progress" in info['status'] else "⬜")
                st.markdown(f"{done} {task}")

    st.markdown("---")
    st.markdown("### 📝 Add Your Own Note")
    note_week = st.selectbox("Week", list(weeks.keys()))
    note_text = st.text_area("Your note", placeholder="What did you work on today?")
    if st.button("💾 Save Note"):
        st.success(f"Note saved for {note_week}! *(In a real setup, this would write to a file or database.)*")
        st.markdown(f"> {note_text}")
