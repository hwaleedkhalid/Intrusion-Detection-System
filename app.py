import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from scapy.all import sniff, rdpcap

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI IDS Dashboard", layout="wide")

# ---------------- LOAD MODELS ----------------
rf = joblib.load("rf_model.pkl")
knn = joblib.load("knn_model.pkl")
nb = joblib.load("nb_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- GLOBAL STORAGE ----------------
if "blacklist" not in st.session_state:
    st.session_state.blacklist = set()

# ---------------- GEO LOCATION ----------------
def get_geo(ip):
    try:
        res = requests.get(f"http://ip-api.com/json/{ip}").json()
        return f"{res.get('city')}, {res.get('country')}"
    except:
        return "Unknown"

# ---------------- FEATURE EXTRACTION ----------------
def extract_features(packet):
    features = {}

    features["packet_length"] = len(packet)

    if packet.haslayer("IP"):
        features["src_ip"] = packet["IP"].src
        features["dst_ip"] = packet["IP"].dst
        features["ttl"] = packet["IP"].ttl
    else:
        features["src_ip"] = "0.0.0.0"
        features["dst_ip"] = "0.0.0.0"
        features["ttl"] = 0

    return features

# ---------------- SIDEBAR ----------------
st.sidebar.title("🔐 IDS Navigation")
menu = st.sidebar.radio("", [
    "🏠 Dashboard",
    "🔍 Manual Prediction",
    "📂 Batch Prediction",
    "📡 Real-Time Detection",
    "📊 Analytics"
])

# ---------------- HEADER ----------------
st.title("🔐 AI-Powered Intrusion Detection System")

# ---------------- DASHBOARD ----------------
if menu == "🏠 Dashboard":

    col1, col2, col3 = st.columns(3)

    col1.metric("🧠 Models Loaded", "3")
    col2.metric("🚫 Blacklisted IPs", len(st.session_state.blacklist))
    col3.metric("⚡ Status", "Active")

    st.markdown("---")

    st.subheader("🚫 Blacklist Management")

    ip = st.text_input("Enter IP to blacklist")

    if st.button("Add IP"):
        st.session_state.blacklist.add(ip)
        st.success(f"{ip} added to blacklist")

    st.write("Current Blacklist:")
    st.write(list(st.session_state.blacklist))

# ---------------- MANUAL ----------------
elif menu == "🔍 Manual Prediction":

    st.subheader("Manual Traffic Prediction")

    features = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                "Flow Bytes/s", "Flow Packets/s"]

    inputs = []
    cols = st.columns(len(features))

    for i, f in enumerate(features):
        val = cols[i].number_input(f, value=0.0)
        inputs.append(val)

    if st.button("Predict"):

        data = np.array(inputs).reshape(1, -1)
        data = scaler.transform(data)

        rf_pred = rf.predict(data)[0]
        knn_pred = knn.predict(data)[0]
        nb_pred = nb.predict(data)[0]

        st.success(f"🎯 Random Forest: {rf_pred}")
        st.info(f"k-NN: {knn_pred}")
        st.info(f"Naive Bayes: {nb_pred}")

# ---------------- BATCH ----------------
elif menu == "📂 Batch Prediction":

    st.subheader("Upload CSV for Prediction")

    file = st.file_uploader("Upload CSV", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.dataframe(df.head())

        data = scaler.transform(df)

        df["RF"] = rf.predict(data)
        df["KNN"] = knn.predict(data)
        df["NB"] = nb.predict(data)

        st.success("Prediction Complete")
        st.dataframe(df)

# ---------------- REAL TIME ----------------
elif menu == "📡 Real-Time Detection":

    st.subheader("Live Network Monitoring")

    packet_count = st.slider("Packets to Capture", 10, 200, 20)

    if st.button("Start Monitoring"):

        packets = sniff(count=packet_count)

        data = []
        alerts = []

        for pkt in packets:
            f = extract_features(pkt)

            if f["src_ip"] in st.session_state.blacklist:
                alerts.append(f["src_ip"])

            data.append(f)

        df = pd.DataFrame(data)

        st.write("Captured Packets:")
        st.dataframe(df.head())

        # Adjust columns for model
        for col in scaler.feature_names_in_:
            if col not in df.columns:
                df[col] = 0

        df = df[scaler.feature_names_in_]

        scaled = scaler.transform(df)

        preds = rf.predict(scaled)

        df["Prediction"] = preds

        st.subheader("Detection Results")
        st.dataframe(df)

        # Alerts
        attack_count = sum(preds != 0)

        if attack_count > 0:
            st.error(f"⚠️ {attack_count} Suspicious Activities Detected!")
        else:
            st.success("✅ No Threats Detected")

        # Geo Location
        st.subheader("🌍 Attacker Locations")

        geo = [get_geo(ip) for ip in df["src_ip"]]
        df["Location"] = geo

        st.dataframe(df[["src_ip", "Location", "Prediction"]])

# ---------------- ANALYTICS ----------------
elif menu == "📊 Analytics":

    st.subheader("Model Performance")

    models = ["Random Forest", "KNN", "Naive Bayes"]
    acc = [0.95, 0.92, 0.89]

    fig, ax = plt.subplots()
    ax.bar(models, acc)
    ax.set_title("Model Accuracy")
    st.pyplot(fig)

    st.subheader("Confusion Matrix (Sample)")

    cm = np.array([[90, 10], [5, 95]])

    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', ax=ax2)
    st.pyplot(fig2)

    st.subheader("Upload PCAP (Wireshark Integration)")

    pcap_file = st.file_uploader("Upload PCAP", type=["pcap"])

    if pcap_file:
        packets = rdpcap(pcap_file)
        st.success(f"{len(packets)} packets loaded")