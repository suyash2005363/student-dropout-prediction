import streamlit as st
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import numpy as np
import pandas as pd
import joblib
import plotly.express as px

class GAT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=8):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.5)
        self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=0.5)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x

YOUR_INPUT_FEATURES = 236
HIDDEN_CHANNELS = 16
HEADS = 8

model = GAT(
    in_channels=YOUR_INPUT_FEATURES,
    hidden_channels=HIDDEN_CHANNELS,
    out_channels=3,
    heads=HEADS
)

try:
    model.load_state_dict(torch.load("gnn_model_dropout.pth", map_location=torch.device("cpu")))
    model.eval()
    scaler = joblib.load('scaler.gz')
    model_columns = joblib.load('model_columns.pkl')
except FileNotFoundError:
    st.error("Error: Model or preprocessing files not found. Please ensure 'gnn_model_dropout.pth', 'scaler.gz', and 'model_columns.pkl' are in the correct directory.")
    st.stop()

st.set_page_config(page_title="Student Dropout Predictor", layout="centered")
st.title("🎓 Intelligent Student Dropout Predictor")
st.write("Please provide the following details to predict the student's academic status.")

st.subheader("Academic Background")

stream_options = {
    "Engineering": {"total_semesters": 8, "branches": ["Computer Science", "Mechanical", "Civil", "Electronics"]},
    "Arts": {"total_semesters": 6, "branches": ["History", "Psychology", "Sociology"]},
    "Commerce": {"total_semesters": 6, "branches": ["Accounting", "Finance", "Marketing"]},
}

stream = st.selectbox("Stream of Study", list(stream_options.keys()))
branch = st.selectbox("Branch", stream_options[stream]["branches"])
total_semesters = stream_options[stream]["total_semesters"]
completed_semesters = st.number_input("Number of Semesters Completed", min_value=1, max_value=total_semesters, value=1)

cgpa_scores = []
if completed_semesters > 0:
    st.subheader("Semester-wise CGPA (out of 10)")
    cols = st.columns(min(completed_semesters, 4))
    for i in range(completed_semesters):
        with cols[i % 4]:
            cgpa = st.slider(f"Sem {i+1} CGPA", 0.0, 10.0, 7.5, key=f"cgpa_{i}")
            cgpa_scores.append(cgpa)

attendance_scores = []
if completed_semesters > 0:
    st.subheader("Semester-wise Attendance (%)")
    cols_att = st.columns(min(completed_semesters, 4))
    for i in range(completed_semesters):
        with cols_att[i % 4]:
            attendance = st.slider(f"Sem {i+1} Attendance", 0, 100, 80, key=f"att_{i}")
            attendance_scores.append(attendance)

st.subheader("Additional Information")
parental_earning = st.selectbox("Parental Earning Status", ("Both Parents Earn", "One Parent Earns", "No Parent Earns"))
fees_paid = st.selectbox("Tuition Fees Paid?", ("Yes", "No"))
unemployment_rate = st.slider("Current Unemployment Rate (%)", -20.0, 20.0, 8.0)
gdp = st.slider("GDP Growth Rate (%)", -20.0, 20.0, 5.0)

if st.button("Predict Student Outcome", type="primary"):
    labels = ["Dropout", "Enrolled", "Graduate"]

    if completed_semesters == total_semesters:
        result = "Graduate"
        probs = [0.0, 0.0, 1.0]
    else:
        avg_attendance = np.mean(attendance_scores) if attendance_scores else 0
        daytime_attendance_feature = 1 if avg_attendance >= 75 else 0

        mother_occupation, father_occupation = 5, 5
        if parental_earning == "Both Parents Earn":
            mother_occupation, father_occupation = 1, 1
        elif parental_earning == "One Parent Earns":
            mother_occupation, father_occupation = 1, 0
            
        tuition_fees_up_to_date = 1 if fees_paid == "Yes" else 0

        feature_dict = {
            'Marital status': 1, 'Application mode': 1, 'Application order': 1,
            'Course': 9,
            'Daytime/evening attendance': daytime_attendance_feature,
            'Previous qualification': 1, 'Nacionality': 1,
            "Mother's qualification": 1, "Father's qualification": 1,
            "Mother's occupation": mother_occupation,
            "Father's occupation": father_occupation,
            'Displaced': 1, 'Educational special needs': 0, 'Debtor': 0,
            'Tuition fees up to date': tuition_fees_up_to_date, 
            'Gender': 1, 'Scholarship holder': 0,
            'Age at enrollment': 21, 'International': 0,
            'Curricular units 1st sem (credited)': 0, 'Curricular units 1st sem (enrolled)': 6,
            'Curricular units 1st sem (evaluations)': 8, 'Curricular units 1st sem (approved)': 5,
            'Curricular units 1st sem (grade)': (cgpa_scores[0] * 2) if len(cgpa_scores) > 0 else 0,
            'Curricular units 1st sem (without evaluations)': 0,
            'Curricular units 2nd sem (credited)': 0, 'Curricular units 2nd sem (enrolled)': 6,
            'Curricular units 2nd sem (evaluations)': 8, 'Curricular units 2nd sem (approved)': 5,
            'Curricular units 2nd sem (grade)': (cgpa_scores[1] * 2) if len(cgpa_scores) > 1 else 0,
            'Curricular units 2nd sem (without evaluations)': 0,
            'Unemployment rate': unemployment_rate,
            'Inflation rate': 1.0, 'GDP': gdp
        }

        input_df = pd.DataFrame([feature_dict])
        input_encoded = pd.get_dummies(input_df)
        input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)

        numerical_cols = scaler.get_feature_names_out()
        input_aligned[numerical_cols] = scaler.transform(input_aligned[numerical_cols])

        x = torch.tensor(input_aligned.values, dtype=torch.float)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)

        with torch.no_grad():
            output = model(x, edge_index)
            probs = F.softmax(output, dim=1).numpy()[0]
            pred_class = np.argmax(probs)
        
        result = labels[pred_class]

    st.markdown("---")
    st.subheader(f"🎯 Predicted Outcome: **{result}**")

    fig = px.pie(
        names=labels,
        values=probs,
        title="Prediction Probabilities",
        color=labels,
        color_discrete_map={"Dropout": "tomato", "Enrolled": "goldenrod", "Graduate": "mediumseagreen"}
    )
    fig.update_traces(textinfo="label+percent", pull=[0.1 if l == "Dropout" else 0 for l in labels])
    st.plotly_chart(fig, use_container_width=True)