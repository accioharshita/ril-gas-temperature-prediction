import streamlit as st
import pandas as pd
import requests
import json
import plotly.express as px
from google.oauth2 import service_account
import google.auth.transport.requests

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Gas Temp Predictor Pro",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- GCP CONFIGURATION ---
# The URL from your screenshot
GCP_ENDPOINT = "https://us-central1-aiplatform.googleapis.com/v1/projects/907846411706/locations/us-central1/endpoints/3685361215921455104:predict"

# The 16 specific features from your data
feature_names = [
    "Gas Production (SCMD)", "Annulus Pressure (barg)", "Separator Pressure (barg)", 
    "Tubing Water Rate (m3/day)", "Ambient Temperature (deg C)", "Seam III Depth (mtrs)", 
    "Annulus Water Rate (m3/day)", "C1 (mole %)", "C2 (mole %)", "N2 (mole %)", 
    "CO2 (mole %)", "Well Type", "Water Temperature at surface (deg C)", 
    "Casing Size (inch)", "Tubing Size (inch)", "Well head to gas separator pipe length (mtrs)"
]

# --- UTILITY FUNCTIONS ---

def get_access_token():
    """Generates a fresh OAuth2 token using the Service Account secrets."""
    try:
        # This looks for a [gcp_service_account] section in your Streamlit Secrets
        info = st.secrets["gcp_service_account"]
        credentials = service_account.Credentials.from_service_account_info(info)
        scoped_credentials = credentials.with_scopes(['https://www.googleapis.com/auth/cloud-platform'])
        
        auth_request = google.auth.transport.requests.Request()
        scoped_credentials.refresh(auth_request)
        return scoped_credentials.token
    except Exception as e:
        st.error(f"Authentication Error: Ensure GCP Service Account is set in Secrets. {e}")
        return None

def call_gcp_endpoint(data_rows):
    """Sends data to Vertex AI and retrieves predictions."""
    token = get_access_token()
    if not token:
        return None

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}" 
    }
    
    # Vertex AI expects: {"instances": [{"feature1": val, "feature2": val}, {...}]}
    instances = []
    for row in data_rows:
        instances.append(dict(zip(feature_names, row)))
    
    payload = {"instances": instances}
    
    try:
        response = requests.post(GCP_ENDPOINT, json=payload, headers=headers)
        response.raise_for_status()
        result = response.json()
        
        # Vertex AI typically returns a list of values
        return result.get("predictions", [])
    except requests.exceptions.RequestException as e:
        st.error(f"GCP Prediction Error: {e}")
        if response.text:
            st.code(response.text) # Show detailed error from Google
        return None

# --- SIDEBAR ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/4264/4264273.png", width=100)
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Mode", ["Single Prediction", "Bulk Prediction (CSV)"])

st.sidebar.markdown("---")
st.sidebar.info("**Model:** Gas Temperature Regressor\n\n**Infrastructure:** GCP Vertex AI")

# --- MAIN APP LAYOUT ---
st.title("🔥 Gas Temperature Prediction Engine")

if app_mode == "Single Prediction":
    st.subheader("Manual Parameter Entry")
    
    col1, col2, col3, col4 = st.columns(4)
    cols = [col1, col2, col3, col4]
    input_values = {}
    
    for i, feature in enumerate(feature_names):
        with cols[i % 4]:
            if feature == "Well Type":
                input_values[feature] = st.selectbox(feature, ["Horizontal", "Vertical", "Directional"])
            else:
                input_values[feature] = st.number_input(feature, value=0.0, format="%.2f")
            
    if st.button("Predict Temperature", type="primary", use_container_width=True):
        with st.spinner("Analyzing data..."):
            # Prepare payload: list containing one list of values
            data_row = [input_values[f] for f in feature_names]
            prediction = call_gcp_endpoint([data_row])
            
            if prediction:
                st.success("Analysis Complete")
                st.metric(label="Predicted Gas Temperature", value=f"{prediction[0]:.2f} °C")

elif app_mode == "Bulk Prediction (CSV)":
    st.subheader("Batch Data Upload")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Preview:", df.head(3))
        
        if st.button("Run Batch Prediction", type="primary"):
            # Ensure column order matches feature_names
            try:
                data_to_predict = df[feature_names].values.tolist()
                with st.spinner(f"Processing {len(df)} rows..."):
                    results = call_gcp_endpoint(data_to_predict)
                    
                    if results:
                        df['Predicted_Temp'] = results
                        st.success("Batch Processing Successful")
                        
                        # Metrics & Plot
                        m1, m2 = st.columns(2)
                        m1.metric("Average Predicted Temp", f"{df['Predicted_Temp'].mean():.2f} °C")
                        m2.metric("Max Predicted Temp", f"{df['Predicted_Temp'].max():.2f} °C")
                        
                        fig = px.histogram(df, x="Predicted_Temp", title="Distribution of Predictions")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        st.download_button("Download Results", df.to_csv(index=False), "results.csv")
            except KeyError as e:
                st.error(f"CSV is missing required column: {e}")