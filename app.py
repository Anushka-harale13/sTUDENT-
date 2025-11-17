import streamlit as st
import pandas as pd
import numpy as np
import pickle
from datetime import datetime
from fpdf import FPDF
import matplotlib.pyplot as plt
import tempfile
import os
import base64
# import smtplib
# from email.mime.multipart import MIMEMultipart
# from email.mime.base import MIMEBase
# from email import encoders
# from email.mime.text import MIMEText

# ---------------- PAGE SETTINGS ----------------
st.set_page_config(page_title="Student Dropout Predictor — Professional",
                   layout="wide",
                   initial_sidebar_state="expanded")

# --------- CONFIG ---------- 
MODEL_PATH = "D:/StudentDropoutProject/models/student_dropout_model.pkl"
INSTITUTE_NAME = "MKSSS's Cummins College of Engineering For Women"
INSTITUTE_SUB = "Student Success & Retention Office"

# ---------------- UTILITIES ----------------
def save_plot_to_file(fig, fname):
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)

def embed_image_in_pdf(pdf: FPDF, img_path, w=180):
    pdf.image(img_path, w=w)

def make_download_link(file_path, label="Download"):
    with open(file_path, "rb") as f:
        data = f.read()
    b64 = base64.b64encode(data).decode()
    href = f'<a href="data:application/octet-stream;base64,{b64}" download="{os.path.basename(file_path)}">{label}</a>'
    return href

# ----------------# EMAIL FUNCTION COMMENTED ----------------
# def send_email_with_attachment(sender_email, sender_password, receiver_email, subject, body, attachment_path):
#     try:
#         msg = MIMEMultipart()
#         msg['From'] = sender_email
#         msg['To'] = receiver_email
#         msg['Subject'] = subject
#         msg.attach(MIMEText(body, 'plain'))
#
#         with open(attachment_path, "rb") as f:
#             part = MIMEBase('application', 'octet-stream')
#             part.set_payload(f.read())
#         encoders.encode_base64(part)
#         part.add_header('Content-Disposition', f'attachment; filename={os.path.basename(attachment_path)}')
#         msg.attach(part)
#
#         server = smtplib.SMTP('smtp.gmail.com', 587)
#         server.starttls()
#         server.login(sender_email, sender_password)
#         server.send_message(msg)
#         server.quit()
#         return True
#     except Exception as e:
#         st.error(f"Email sending failed: {e}")
#         return False

# ---------------- UI HEADER ----------------
st.markdown(f"""
    <div style="padding:10px; border-radius:6px;">
        <h1 style="display:inline">🎓 {INSTITUTE_NAME} — Student Dropout Predictor</h1>
        <span style="float:right; color:gray;">{INSTITUTE_SUB}</span>
    </div>
""", unsafe_allow_html=True)

st.write("Enter student and academic details in the left panel. The app will produce a prediction, visual summaries, and a professional PDF report ready for external review.")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        model_dict = pickle.load(f)
    return model_dict

try:
    model_dict = load_model(MODEL_PATH)
    model = model_dict["model"]
    scaler = model_dict["scaler"]
except FileNotFoundError:
    st.error(f"Model file not found at: {MODEL_PATH}. Please check MODEL_PATH.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("Student Personal Information")
name = st.sidebar.text_input("Full Name", value="")
roll_no = st.sidebar.text_input("Roll Number", value="")
class_name = st.sidebar.text_input("Class / Section", value="")
semester = st.sidebar.selectbox("Semester", list(range(1, 9)), index=0)

st.sidebar.header("Academic Details")
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 75)
cgpa = st.sidebar.slider("CGPA (0–10)", 0.0, 10.0, 7.0, step=0.01)
backlogs = st.sidebar.slider("Number of Backlogs", 0, 10, 0)
study_hours = st.sidebar.slider("Daily Study Hours", 0.0, 12.0, 2.0, step=0.5)

st.sidebar.markdown("---")
st.sidebar.markdown("**Optional:** Attach other context (notes) for the counselor")
notes = st.sidebar.text_area("Notes / Context", value="", height=80)

# ----------------# EMAIL OPTIONS ----------------
# st.sidebar.markdown("---")
# st.sidebar.header("Send Report via Email (Optional)")
# send_email = st.sidebar.checkbox("Send PDF report via email")
# if send_email:
#     recipient_email = st.sidebar.text_input("Recipient Email")
#     sender_email = st.sidebar.text_input("Sender Email (Gmail recommended)")
#     sender_password = st.sidebar.text_input("Sender Email Password / App Password", type="password")

# ---------------- FEATURE ENGINEERING ----------------
features = ["Attendance", "CGPA", "Backlogs", "Study_Hours", "Attendance_Study", "CGPA_Backlogs"]
attendance_study = attendance * study_hours
cgpa_backlogs = cgpa / (backlogs + 1)
input_df = pd.DataFrame([[attendance, cgpa, backlogs, study_hours, attendance_study, cgpa_backlogs]], columns=features)

# ---------------- PREDICTION ----------------
if st.sidebar.button("Generate Professional Report"):

    try:
        X_scaled = scaler.transform(input_df)
    except Exception as e:
        st.error("Scaler transform failed. Check that the scaler was fitted on the same features.")
        st.exception(e)
        st.stop()

    pred = model.predict(X_scaled)[0]
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X_scaled)[0][1])
    else:
        if hasattr(model, "decision_function"):
            score = model.decision_function(X_scaled)[0]
            proba = 1 / (1 + np.exp(-score))
        else:
            proba = float(pred)

    risk_label = "HIGH RISK" if pred == 1 else "LOW RISK"

    # ---------------- RISK FACTORS ----------------
    risk_factors = []
    if attendance < 75: risk_factors.append("Low attendance (< 75%)")
    if cgpa < 6.0: risk_factors.append("Low CGPA (< 6.0)")
    if backlogs > 0: risk_factors.append(f"Existing backlogs ({backlogs})")
    if study_hours < 2.0: risk_factors.append("Insufficient study hours (< 2 hrs/day)")

    # ---------------- INTERVENTION RECOMMENDATIONS ----------------
    interventions = []
    if attendance < 75: interventions.append("Counseling & Attendance Monitoring")
    if cgpa < 6.0: interventions.append("Tutoring / Mentoring Sessions")
    if backlogs > 0: interventions.append("Backlog Clearance Plan")
    if study_hours < 2.0: interventions.append("Time Management / Study Plan")

    # ---------------- DASHBOARD ----------------
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Prediction Summary")
        st.markdown(f"**Student:** {name}  \n**Roll No:** {roll_no}  \n**Class/Section:** {class_name}  \n**Semester:** {semester}")
        st.markdown(f"**Prediction:** :red[{risk_label}]" if pred == 1 else f"**Prediction:** :green[{risk_label}]")
        st.markdown(f"**Dropout Probability:** **{proba*100:.2f}%**")

        st.markdown("### Major Risk Indicators")
        if risk_factors:
            for r in risk_factors:
                st.markdown(f"- {r}")
        else:
            st.markdown("- None detected (based on simple thresholds).")

        st.markdown("### Recommended Interventions")
        if interventions:
            for i in interventions:
                st.markdown(f"- {i}")
        else:
            st.markdown("- No interventions needed at this time")

        st.markdown("### Feature Insights")
        st.markdown(f"- **Attendance × Study Hours**: `{attendance_study}` — Higher is better (shows engagement).")
        st.markdown(f"- **CGPA / (Backlogs + 1)**: `{cgpa_backlogs:.2f}` — Normalizes CGPA with number of pending subjects.")

    with right:
        st.subheader("Dropout Risk Gauge")
        fig, ax = plt.subplots(figsize=(4, 3), subplot_kw=dict(aspect="equal"))
        sizes = [proba, 1 - proba]
        colors = ["#d9534f", "#5cb85c"]
        wedges, texts = ax.pie(sizes, startangle=90, radius=1.2, colors=colors, wedgeprops=dict(width=0.4))
        ax.set(aspect="equal")
        plt.setp(texts, size=10)
        ax.text(0, 0, f"{proba*100:.1f}%", ha='center', va='center', fontsize=16, weight='bold')
        st.pyplot(fig)
        st.markdown("<div style='font-size:13px'><span style='color:#d9534f'>&#9724;</span> Dropout Risk &nbsp; &nbsp; <span style='color:#5cb85c'>&#9724;</span> Safe</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Risk Flags (binary quick-check)")
    labels = ["Attendance", "CGPA", "Backlogs", "Study Hours"]
    flags = [1 if attendance < 75 else 0, 1 if cgpa < 6.0 else 0, 1 if backlogs > 0 else 0, 1 if study_hours < 2.0 else 0]
    fig2, ax2 = plt.subplots(figsize=(8, 2.5))
    bars = ax2.bar(labels, flags, color=["#f44336" if f==1 else "#4caf50" for f in flags])
    ax2.set_ylim(0, 1.2)
    ax2.set_yticks([0,1])
    ax2.set_ylabel("Flag (1 = Issue)")
    for i, v in enumerate(flags): ax2.text(i, v+0.05, str(v), ha='center')
    st.pyplot(fig2)

    st.subheader("Feature Importance (model-based)")
    fi_displayed = False
    feature_importances = None
    try:
        if hasattr(model, "feature_importances_"): feature_importances = model.feature_importances_
        elif hasattr(model, "estimators_"):
            importances = [est.feature_importances_ for est in model.estimators_ if hasattr(est, "feature_importances_")]
            if importances: feature_importances = np.mean(importances, axis=0)
        if feature_importances is not None:
            fi_df = pd.DataFrame({"feature": features, "importance": feature_importances}).sort_values("importance", ascending=True)
            fig3, ax3 = plt.subplots(figsize=(6, 3))
            ax3.barh(fi_df["feature"], fi_df["importance"], color="#4B0082")
            ax3.set_title("Global Feature Importance")
            st.pyplot(fig3)
            fi_displayed = True
    except Exception:
        fi_displayed = False
    if not fi_displayed: st.info("Model does not expose feature importances or they are not available for this model.")

    # ---------------- PDF REPORT ----------------
    st.subheader("Generate & Download Professional PDF Report")
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 8, INSTITUTE_NAME, ln=True, align="C")
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, INSTITUTE_SUB, ln=True, align="C")
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Student Information", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Name: {name}", ln=True)
    pdf.cell(0, 6, f"Roll No: {roll_no}", ln=True)
    pdf.cell(0, 6, f"Class/Section: {class_name}", ln=True)
    pdf.cell(0, 6, f"Semester: {semester}", ln=True)
    pdf.cell(0, 6, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Academic Snapshot", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Attendance: {attendance}%", ln=True)
    pdf.cell(0, 6, f"CGPA: {cgpa}", ln=True)
    pdf.cell(0, 6, f"Backlogs: {backlogs}", ln=True)
    pdf.cell(0, 6, f"Study Hours (daily): {study_hours}", ln=True)
    pdf.cell(0, 6, f"Attendance × Study Hours: {attendance_study}", ln=True)
    pdf.cell(0, 6, f"CGPA / (Backlogs + 1): {cgpa_backlogs:.2f}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Prediction", ln=True)
    pdf.set_font("Arial", "", 11)
    pdf.cell(0, 6, f"Risk Level: {risk_label}", ln=True)
    pdf.cell(0, 6, f"Dropout Probability: {proba*100:.2f} %", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Identified Risk Indicators", ln=True)
    pdf.set_font("Arial", "", 11)
    for rf in (risk_factors if risk_factors else ["None"]): pdf.cell(0, 6, f"- {rf}", ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Recommended Interventions", ln=True)
    pdf.set_font("Arial", "", 11)
    for iv in (interventions if interventions else ["None"]): pdf.cell(0, 6, f"- {iv}", ln=True)
    pdf.ln(4)

    tmpdir = tempfile.mkdtemp()
    gauge_path = os.path.join(tmpdir, "gauge.png")
    bar_path = os.path.join(tmpdir, "flags.png")
    save_plot_to_file(fig, gauge_path)
    save_plot_to_file(fig2, bar_path)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Visual Summary", ln=True)
    embed_image_in_pdf(pdf, gauge_path, w=90)
    pdf.ln(2)
    embed_image_in_pdf(pdf, bar_path, w=180)
    pdf.ln(6)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 7, "Notes & Explanation", ln=True)
    pdf.set_font("Arial", "", 10)
    pdf.multi_cell(0, 5, "- 'Attendance × Study Hours' highlights engagement (higher -> better).\n- 'CGPA / (Backlogs+1)' normalizes academic performance versus pending subjects (higher -> better).")
    pdf.ln(4)
    pdf.cell(0, 6, "Counselor Signature: ______________________", ln=True)
    pdf.ln(4)

    safe_name = name.strip() or "student"
    pdf_file = os.path.join(tmpdir, f"{safe_name.replace(' ', '_')}_Dropout_Report.pdf")
    pdf.output(pdf_file)

    st.success("Professional report generated.")
    with open(pdf_file, "rb") as f:
        st.download_button("📥 Download Professional PDF Report", data=f, file_name=os.path.basename(pdf_file), mime="application/pdf")
    st.markdown(make_download_link(pdf_file, "Alternate download link"), unsafe_allow_html=True)

# ----------------# EMAIL SEND PART COMMENTED ----------------
# if send_email and recipient_email and sender_email and sender_password:
#     subject = f"Student Dropout Report — {name}"
#     body = f"Dear Counselor,\n\nAttached is the dropout risk report for {name} (Roll No: {roll_no}).\n\nRegards,\n{INSTITUTE_NAME}"
#     if send_email_with_attachment(sender_email, sender_password, recipient_email, subject, body, pdf_file):
#         st.success(f"📧 Report successfully sent to {recipient_email}")
#     else:
#         st.error("Failed to send the email. Check credentials and try again.")
