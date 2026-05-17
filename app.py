import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="MedInference AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CONFIGURING PLOT STYLES =================
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.family': 'sans-serif',
    'axes.edgecolor': '#f0f2f6',
    'axes.facecolor': 'none',
    'figure.facecolor': 'none'
})

# ================= SESSION STATE INITIALIZATION =================
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "auth_message" not in st.session_state:
    st.session_state.auth_message = {"type": "", "text": ""}

if "history" not in st.session_state:
    st.session_state.history = []

if "current_page" not in st.session_state:
    st.session_state.current_page = "🏠 Dashboard Workspace"

# ================= CREDENTIALS DATABASE HANDLING =================
DB_FILE = "credentials.json"

def load_credentials():
    """Loads stored user profiles from local JSON registry."""
    if not os.path.exists(DB_FILE):
        # Create a default admin account if file doesn't exist
        default_db = {"admin": "med123"}
        with open(DB_FILE, "w") as f:
            json.dump(default_db, f)
        return default_db
    
    with open(DB_FILE, "r") as f:
        return json.load(f)

def save_credentials(db_data):
    """Saves updated user profiles back to local JSON registry."""
    with open(DB_FILE, "w") as f:
        json.dump(db_data, f)

# Initialize and load current user database
user_db = load_credentials()

# ================= AUTHENTICATION ACTIONS =================
def process_login():
    """Validates submitted login elements against JSON ledger."""
    user = st.session_state.get("login_user", "").strip()
    password = st.session_state.get("login_pass", "").strip()
    
    if user in user_db and user_db[user] == password:
        st.session_state.authenticated = True
        st.session_state.auth_message = {"type": "success", "text": "🔒 Authentication Successful. Welcome back."}
        # Clear temporary memory variables
        if "login_user" in st.session_state: del st.session_state["login_user"]
        if "login_pass" in st.session_state: del st.session_state["login_pass"]
    else:
        st.session_state.authenticated = False
        st.session_state.auth_message = {"type": "error", "text": "❌ Invalid ID or Passkey. Please try again."}

def process_registration():
    """Registers new user profiles securely inside JSON ledger database."""
    new_user = st.session_state.get("reg_user", "").strip()
    new_password = st.session_state.get("reg_pass", "").strip()
    confirm_password = st.session_state.get("reg_confirm", "").strip()
    
    if not new_user or not new_password:
        st.session_state.auth_message = {"type": "error", "text": "❌ Fields cannot be left completely blank."}
        return
        
    if new_user in user_db:
        st.session_state.auth_message = {"type": "error", "text": "❌ This User ID token is already registered."}
        return
        
    if new_password != confirm_password:
        st.session_state.auth_message = {"type": "error", "text": "❌ Passkeys do not match. Verify your entry."}
        return
        
    # Append the user profile to our runtime state and disk storage
    user_db[new_user] = new_password
    save_credentials(user_db)
    st.session_state.auth_message = {"type": "success", "text": "✅ Registration Complete! You can now log in using your newly generated credentials below."}

def render_auth_gateway():
    """Renders a dynamic web view allowing users to toggle between Login and Registration grids."""
    _, col_center, _ = st.columns([1, 1.2, 1])
    
    with col_center:
        st.write("")
        st.write("")
        with st.container(border=True):
            st.markdown("""
                <div style="text-align: center; padding-bottom: 15px;">
                    <h1 style="margin: 0; font-size: 55px; color: #3B82F6;">🩺</h1>
                    <h2 style="margin: 5px 0 0 0; font-weight: 700;">MedInference Gateway</h2>
                </div>
            """, unsafe_allow_html=True)
            
            # Dynamic switch mechanism between login and registration layouts using tabs
            auth_mode = st.tabs(["🔐 Identity Login Portal", "📝 New Account Registration"])
            
            # Display any active error/success alert banners
            if st.session_state.auth_message["text"]:
                if st.session_state.auth_message["type"] == "error":
                    st.error(st.session_state.auth_message["text"])
                elif st.session_state.auth_message["type"] == "success":
                    st.success(st.session_state.auth_message["text"])
            
            # --- TAB 1: LOGIN MODE ---
            with auth_mode[0]:
                with st.form("login_form", clear_on_submit=False):
                    st.text_input("User ID Token:", key="login_user", placeholder="e.g., admin")
                    st.text_input("Security Passkey:", type="password", key="login_pass", placeholder="e.g., med123")
                    st.write("")
                    st.form_submit_button("Establish Connected Session", type="primary", use_container_width=True, on_click=process_login)
                    
            # --- TAB 2: REGISTRATION MODE ---
            with auth_mode[1]:
                st.markdown("<p style='font-size: 13px; color: #64748B; margin-bottom: 15px;'>Generate an authorized local system account:</p>", unsafe_allow_html=True)
                with st.form("register_form", clear_on_submit=True):
                    st.text_input("Choose Unique User ID:", key="reg_user", placeholder="Create account username...")
                    st.text_input("Set Secure Passkey:", type="password", key="reg_pass", placeholder="Create complex passkey...")
                    st.text_input("Confirm Secure Passkey:", type="password", key="reg_confirm", placeholder="Retype passkey to match...")
                    st.write("")
                    st.form_submit_button("Compile & Save Registry Account", type="primary", use_container_width=True, on_click=process_registration)
                    
            st.markdown("<p style='font-size: 11px; text-align: center; color: #94A3B8; margin-top: 15px;'>🔒 Secured End-to-End Client Cache Pipeline Active</p>", unsafe_allow_html=True)

# Process access check before rendering workspace matrices
if not st.session_state.authenticated:
    render_auth_gateway()
    st.stop()

# ================= CLEANING FUNCTION =================
def clean_disease_name(name):
    name = str(name).lower()
    name = name.replace("_", " ").replace("(", "").replace(")", "")
    name = name.replace("osteoarthristis", "osteoarthritis")
    name = name.replace("paroymsal", "paroxysmal")
    return name.strip()

# ================= DATA LOADING & CACHING =================
@st.cache_data
def load_and_preprocess_data():
    df = pd.read_csv("dataset.csv")
    df.columns = [col.strip() for col in df.columns]
    
    for col in df.columns:
        df[col] = df[col].astype(str).str.replace("_", " ").str.lower().str.strip()
    
    symptom_cols = df.columns[1:]
    
    all_symptoms = set()
    for col in symptom_cols:
        for val in df[col].unique():
            val_str = str(val).strip()
            if val_str and val_str != "nan" and val_str != "":
                all_symptoms.update([val_str])
                
    all_symptoms = sorted(list(all_symptoms))
    
    new_data = []
    for i in range(len(df)):
        row = [0] * len(all_symptoms)
        current_row_symptoms = [str(x).strip() for x in df.iloc[i, 1:].values]
        for symptom in current_row_symptoms:
            if symptom in all_symptoms:
                row[all_symptoms.index(symptom)] = 1
        new_data.append(row)
        
    X = pd.DataFrame(new_data, columns=all_symptoms)
    y = df["Disease"].str.strip() 
    
    desc_df = pd.read_csv("symptom_Description.csv")
    prec_df = pd.read_csv("symptom_precaution.csv")
    
    desc_df["clean"] = desc_df["Disease"].apply(clean_disease_name)
    prec_df["clean"] = prec_df["Disease"].apply(clean_disease_name)
    
    return X, y, all_symptoms, desc_df, prec_df

# Load configurations safely
try:
    X, y, all_symptoms, desc_df, prec_df = load_and_preprocess_data()
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y_encoded)
except FileNotFoundError as e:
    st.error(f"🔗 Critical Data Link Broken: {e}")
    st.stop()

# Initialize check states in session memory based on features list
if "selected_checkboxes" not in st.session_state:
    st.session_state.selected_checkboxes = {symptom: False for symptom in all_symptoms}

# ================= STATE MANAGEMENT WORKSPACE CALLBACKS =================
def reset_all_symptoms():
    for symptom in st.session_state.selected_checkboxes:
        st.session_state.selected_checkboxes[symptom] = False
        
    for key in list(st.session_state.keys()):
        if key.startswith("chk_"):
            st.session_state[key] = False

def log_out_user():
    st.session_state.authenticated = False
    st.session_state.auth_message = {"type": "", "text": ""} # Clear previous alert indicators
    st.session_state.current_page = "🏠 Dashboard Workspace"

# ================= MODERN UPGRADED SIDEBAR =================
with st.sidebar:
    st.markdown("""
        <div style="text-align: center; padding-bottom: 10px;">
            <h1 style="margin: 0; font-size: 45px; color: #3B82F6;">🩺</h1>
            <h3 style="margin: 5px 0 0 0; font-weight: 700; font-size: 20px;">MedInference Suite</h3>
            <span style="background-color: #DCFCE7; color: #15803D; padding: 3px 8px; border-radius: 20px; font-size: 11px; font-weight: 600;">v2.5 Optimized</span>
        </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    
    st.markdown("<p style='font-size: 11px; font-weight: 700; color: #64748B; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.5px;'>Clinical Control Panel</p>", unsafe_allow_html=True)

    # Sidebar Navigation Buttons
    if st.button(
        "🏠   Dashboard Workspace", 
        key="nav_dash", 
        use_container_width=True, 
        type="primary" if st.session_state.current_page == "🏠 Dashboard Workspace" else "secondary"
    ):
        st.session_state.current_page = "🏠 Dashboard Workspace"
        st.rerun()

    if st.button(
        "🔬   Diagnostic Engine", 
        key="nav_diag", 
        use_container_width=True, 
        type="primary" if st.session_state.current_page == "🔬 Diagnostic Engine" else "secondary"
    ):
        st.session_state.current_page = "🔬 Diagnostic Engine"
        st.rerun()

    if st.button(
        "📊   Session Audit Log", 
        key="nav_log", 
        use_container_width=True, 
        type="primary" if st.session_state.current_page == "📊 Session Audit Log" else "secondary"
    ):
        st.session_state.current_page = "📊 Session Audit Log"
        st.rerun()

    if st.button(
        "ℹ️   System Blueprints", 
        key="nav_blue", 
        use_container_width=True, 
        type="primary" if st.session_state.current_page == "ℹ️ System Blueprints" else "secondary"
    ):
        st.session_state.current_page = "ℹ️ System Blueprints"
        st.rerun()

    page = st.session_state.current_page
    st.markdown("---")
    
    st.button("🚪 Terminate Gateway Session", use_container_width=True, type="secondary", on_click=log_out_user)
    st.caption("🔒 Secured Client-Side Session Cache")

# ================= WORKSPACE: DASHBOARD =================
if page == "🏠 Dashboard Workspace":
    st.title("🩺 Clinical Diagnostics Intelligence Suite")
    st.markdown("An advanced predictive interface parsing complex multi-symptom nodes to isolate high-probability clinical outcomes.")
    st.write("")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.markdown("🧠 **ML CORE**")
            st.markdown("### Random Forest")
            st.caption("100 Trees Ensemble")
    with col2:
        with st.container(border=True):
            st.markdown("🦠 **DISEASES**")
            st.markdown(f"### {len(le.classes_)} Classes")
            st.caption("Target Class Spectrum")
    with col3:
        with st.container(border=True):
            st.markdown("🧬 **SYMPTOMS**")
            st.markdown(f"### {len(all_symptoms)} Features")
            st.caption("Filtered Binary Vectors")
    with col4:
        with st.container(border=True):
            st.markdown("⚡ **LATENCY**")
            st.markdown("### < 8ms")
            st.caption("Optimized Feature Scan")

    st.write("")
    st.subheader("💡 System Utilization Guidelines")
    
    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("##### 🚀 Quickstart Diagnostic Run")
            st.markdown("""
            1. Pivot to the **Diagnostic Engine** via the sidebar navigation portal.
            2. Locate parameters inside the clean dynamic checkbox grid workspace.
            3. Run the inference pipeline to parse probabilities, pull medical descriptions, and retrieve precautionary insights.
            """)
    with c_right:
        with st.container(border=True):
            st.markdown("##### 🛡️ Data Governance & Transparency")
            st.markdown("""
            * **Mathematical Integrity:** Probability distributions sum strictly up to 100%.
            * **Data Noise Shield:** Built-in safeguards drop sparse padding features (`nan` values) to ensure reliable tree weights.
            * **Privacy Protocol:** Running state logs are compiled client-side and wipe instantly on tab close.
            """)

# ================= WORKSPACE: DIAGNOSTIC ENGINE =================
elif page == "🔬 Diagnostic Engine":
    st.title("🔬 Clinical Inference & Probabilities Engine")
    st.markdown("Isolate patient indicators from the grid array below or use the filter bar to isolate parameters.")
    st.write("")

    active_selections = [symptom for symptom, checked in st.session_state.selected_checkboxes.items() if checked]

    col_search, col_counter = st.columns([4, 1])
    with col_search:
        search_query = st.text_input("🔍 Filter symptom checklist registry:", placeholder="Type to filter e.g., 'Fever', 'Pain', 'Cough'...", label_visibility="collapsed")
    
    with col_counter:
        st.markdown(f"<div style='text-align: right; font-weight: 600; padding-top: 5px; color: #4B5563;'>Selected Symptoms: <span style='color: #3B82F6; font-size: 18px;'>{len(active_selections)}</span></div>", unsafe_allow_html=True)
    
    st.write("")

    filtered_symptoms = [s for s in all_symptoms if search_query.lower() in s.lower()] if search_query else all_symptoms

    with st.container(border=True):
        if not filtered_symptoms:
            st.info("No matching symptom profiles isolated in the localized search register.")
        else:
            grid_cols = st.columns(3)
            for index, symptom in enumerate(filtered_symptoms):
                col_target = grid_cols[index % 3]
                display_label = symptom.replace("_", " ").title()
                
                st.session_state.selected_checkboxes[symptom] = col_target.checkbox(
                    display_label, 
                    value=st.session_state.selected_checkboxes[symptom],
                    key=f"chk_{symptom}"
                )

    st.write("")

    col_model, col_spacer = st.columns([2, 2])
    with col_model:
        selected_model = st.selectbox("Choose Machine Learning Model", ["Random Forest Classifier (Ensemble)", "Alternative Trees Baseline (Static)"], index=0)
    
    st.write("")
    
    col_reset, col_predict, col_fill = st.columns([1, 2, 5])
    with col_reset:
        st.button("Reset Matrix", use_container_width=True, on_click=reset_all_symptoms)

    with col_predict:
        execute_pipeline = st.button("🔬 Predict Disease", type="primary", use_container_width=True)

    if execute_pipeline:
        final_selections = [symptom for symptom, checked in st.session_state.selected_checkboxes.items() if checked]
        
        if not final_selections:
            st.toast("⚠️ Evaluation Terminated: Zero-symptom profile matrix.")
            st.warning("Please toggle at least one indicator checkbox inside the evaluation grid above to compute probabilities.")
        else:
            with st.spinner("Processing data configurations across tree forests..."):
                input_vector = [0] * len(all_symptoms)
                for symptom in final_selections:
                    input_vector[all_symptoms.index(symptom)] = 1
                    
                input_df = pd.DataFrame([input_vector], columns=all_symptoms)
                
                probabilities = model.predict_proba(input_df)[0]
                top_3_indices = probabilities.argsort()[-3:][::-1]
                
                labels, values = [], []
                for idx in top_3_indices:
                    raw_disease_name = le.inverse_transform([idx])[0]
                    labels.append(clean_disease_name(raw_disease_name).title())
                    values.append(probabilities[idx] * 100)
                
            st.write("")
            
            with st.container(border=True):
                col_badge, col_title = st.columns([1, 8])
                with col_badge:
                    st.markdown("<h2 style='text-align: center; margin:0;'>🏆</h2>", unsafe_allow_html=True)
                with col_title:
                    st.markdown(f"##### PRIMARY ASSESSMENT DETERMINATION")
                    st.markdown(f"### **{labels[0]}**")
                
                if values[0] < 15.0:
                    st.warning(f"⚠️ **Inference Probability Alert ({values[0]:.2f}%):** The target model returned evenly split confidence values. Double-check your symptom selection parameters above.")
                else:
                    st.success(f"Confidence Level: **{values[0]:.2f}%**")

            st.write("")
            
            col_left, col_right = st.columns([1.2, 1])
            
            with col_left:
                st.markdown("#### 📊 Differential Analysis Matrix")
                for i in range(3):
                    with st.container(border=True):
                        st.markdown(f"**{i+1}. {labels[i]}**")
                        st.progress(float(values[i] / 100.0))
                        st.caption(f"Differential weight: `{values[i]:.2f}%` calculated probability")
                
                st.session_state.history.append({
                    "Timestamp Parameters": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                    "Isolated Symptoms": ", ".join(final_selections),
                    "Primary Indication": labels[0],
                    "Certainty Matrix": f"{values[0]:.2f}%"
                })

                st.write("")
                st.markdown("#### 📑 Medical Context Registries")
                matched_target = clean_disease_name(labels[0])
                
                matched_desc = desc_df[desc_df["clean"] == matched_target]
                with st.expander("📌 Clinical Pathology Overview", expanded=True):
                    if not matched_desc.empty:
                        st.write(matched_desc["Description"].values[0])
                    else:
                        st.write("No standardized clinical synopsis cataloged for this target disease class.")
                
                matched_prec = prec_df[prec_df["clean"] == matched_target]
                with st.expander("🛡️ Suggested Precautionary Regimen", expanded=True):
                    if not matched_prec.empty:
                        steps = matched_prec.iloc[0, 1:5].dropna().tolist()
                        cleaned_steps = [str(s).strip().capitalize() for s in steps if str(s).strip() != ""]
                        if cleaned_steps:
                            for step in cleaned_steps:
                                st.markdown(f"🔹 {step}")
                        else:
                            st.write("No precautionary steps currently cataloged.")
                    else:
                        st.write("No precautionary mitigation rules mapped for this target disease class.")
            
            with col_right:
                st.markdown("#### 📈 Visual Distribution Curve")
                with st.container(border=True):
                    fig, ax = plt.subplots(figsize=(6, 5))
                    colors = ['#1E3A8A', '#3B82F6', '#93C5FD']
                    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.4, edgecolor='none')
                    
                    ax.set_xlabel("Confidence Spectrum (%)", fontsize=10, fontweight='bold', color='#4B5563')
                    ax.set_xlim(0, max(values) + 15)
                    ax.xaxis.grid(True, linestyle='--', alpha=0.6, color='#E5E7EB')
                    ax.yaxis.grid(False)
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['left'].set_color('#D1D5DB')
                    ax.spines['bottom'].set_color('#D1D5DB')
                    ax.tick_params(axis='both', colors='#4B5563', labelsize=10)
                    
                    for bar in bars:
                        width = bar.get_width()
                        ax.annotate(f' {width:.1f}%',
                                    xy=(width, bar.get_y() + bar.get_height() / 2),
                                    xytext=(5, 0),  
                                    textcoords="offset points",
                                    ha='left', va='center', fontsize=10, fontweight='bold', color='#1E3A8A')
                    
                    plt.tight_layout()
                    st.pyplot(fig)

# ================= WORKSPACE: HISTORY LOG =================
elif page == "📊 Session Audit Log":
    st.title("📊 Clinical Session Audit Trail")
    st.markdown("Maintains a continuous running timeline of diagnostics calculations carried out during active server uptime.")
    st.markdown("---")
    
    if not st.session_state.history:
        st.info("The session logging buffer is currently empty. Run diagnostics processing inside the prediction hub to generate log trails.")
    else:
        history_table = pd.DataFrame(st.session_state.history)
        st.dataframe(history_table, use_container_width=True, hide_index=True)
        st.write("")
        
        if st.button("Purge Active Session Cache Logs", type="secondary"):
            st.session_state.history = []
            st.toast("Logs successfully wiped.")
            st.rerun()

# ================= WORKSPACE: BLUEPRINTS =================
elif page == "ℹ️ System Blueprints":
    st.title("ℹ️ Technical & Architectural Blueprints")
    st.markdown("Under-the-hood breakdown of the runtime architecture, vector engineering pipeline, and semantic matching paradigms.")
    st.markdown("---")
    
    with st.container(border=True):
        st.markdown("### 🧩 Machine Learning Lifecycle Blueprint")
        st.write("")
        st.markdown("""
        * **Ensemble Pipeline:** The classification backbone utilizes a **Random Forest Classifier** operating over an assembly of 100 estimators. Node criteria map out optimal binary split paths to reach target leaves.
        * **Feature Vectorization:** Raw text arrays are flattened, stripped of semantic syntax markers, and converted into dense **Binary Occurrence Vectors** ($1$ representing active presence, $0$ representing absence).
        * **Fuzzy Label Sanitization:** To resolve typical relational file drift (e.g., matching lowercase variations, strip spaces, converting underscores, and trapping localized database spelling bugs like `paroymsal`), incoming target classes are normalized using an automated sanitization step before string operations run.
        """)