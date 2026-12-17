
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Page Configuration
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

# Title
st.title("🎓 Student Performance Prediction System")
st.write("Machine Learning Project using Random Forest Classification")
st.divider()

# Dataset
data = {
    "Study_Hours": [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10
    ],

    "Attendance": [
        40, 45, 50, 55, 60, 65, 70, 90, 85, 95,
        50, 55, 60, 65, 70, 75, 80, 85, 90, 98,
        35, 48, 52, 58, 68, 72, 78, 88, 92, 99,
        45, 50, 62, 68, 75, 80, 85, 90, 95, 100,
        30, 42, 55, 60, 70, 78, 82, 88, 96, 100
    ],

    "Previous_Marks": [
        20, 25, 30, 35, 40, 45, 55, 80, 85, 90,
        25, 30, 40, 45, 50, 60, 65, 75, 85, 95,
        15, 28, 32, 38, 50, 58, 65, 78, 88, 98,
        20, 35, 42, 50, 60, 68, 75, 82, 90, 95,
        10, 22, 35, 45, 55, 65, 72, 80, 92, 100
    ],

    "Result": [
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 1, 1, 1, 1, 1, 1, 1,
        0, 0, 0, 0, 1, 1, 1, 1, 1, 1
    ]
}

df = pd.DataFrame(data)

# Dataset Display
st.subheader("📊 Student Dataset")

st.dataframe(df, use_container_width=True)

st.caption("0 = Fail | 1 = Pass")

st.write("Total Student Records:", len(df))

st.divider()

# Features and Target
X = df[
    ["Study_Hours", "Attendance", "Previous_Marks"]
]

y = df["Result"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=4,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# Model Performance
st.subheader("🤖 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Model Accuracy",
    f"{accuracy * 100:.2f}%"
)

col2.metric(
    "Total Decision Trees",
    "100"
)

col3.metric(
    "Dataset Records",
    len(df)
)

st.divider()

# User Input
st.subheader("📝 Enter Student Details")

# Initialize input values
if "hours_slider" not in st.session_state:
    st.session_state.hours_slider = 5

if "hours_input" not in st.session_state:
    st.session_state.hours_input = 5

if "attendance_slider" not in st.session_state:
    st.session_state.attendance_slider = 75

if "attendance_input" not in st.session_state:
    st.session_state.attendance_input = 75

if "marks_slider" not in st.session_state:
    st.session_state.marks_slider = 60

if "marks_input" not in st.session_state:
    st.session_state.marks_input = 60


# Synchronization Functions
def sync_hours_slider():
    st.session_state.hours_input = st.session_state.hours_slider

def sync_hours_input():
    st.session_state.hours_slider = st.session_state.hours_input


def sync_attendance_slider():
    st.session_state.attendance_input = st.session_state.attendance_slider

def sync_attendance_input():
    st.session_state.attendance_slider = st.session_state.attendance_input


def sync_marks_slider():
    st.session_state.marks_input = st.session_state.marks_slider

def sync_marks_input():
    st.session_state.marks_slider = st.session_state.marks_input


# Study Hours
st.write("📚 Study Hours per Day")

col1, col2 = st.columns([3, 1])

with col1:
    st.slider(
        "Select Study Hours",
        0, 24,
        key="hours_slider",
        on_change=sync_hours_slider
    )

with col2:
    st.number_input(
        "Type Hours",
        0, 24,
        step=1,
        key="hours_input",
        on_change=sync_hours_input
    )


# Attendance
st.write("📅 Attendance Percentage")

col1, col2 = st.columns([3, 1])

with col1:
    st.slider(
        "Select Attendance",
        0, 100,
        key="attendance_slider",
        on_change=sync_attendance_slider
    )

with col2:
    st.number_input(
        "Type Attendance",
        0, 100,
        step=1,
        key="attendance_input",
        on_change=sync_attendance_input
    )


# Previous Marks
st.write("📖 Previous Marks")

col1, col2 = st.columns([3, 1])

with col1:
    st.slider(
        "Select Previous Marks",
        0, 100,
        key="marks_slider",
        on_change=sync_marks_slider
    )

with col2:
    st.number_input(
        "Type Previous Marks",
        0, 100,
        step=1,
        key="marks_input",
        on_change=sync_marks_input
    )

st.divider()

# Prediction
if st.button("🔍 Predict Student Result", type="primary"):

    new_student = pd.DataFrame(
        [[
            st.session_state.hours_input,
            st.session_state.attendance_input,
            st.session_state.marks_input
        ]],
        columns=[
            "Study_Hours",
            "Attendance",
            "Previous_Marks"
        ]
    )

    prediction = model.predict(new_student)

    probabilities = model.predict_proba(new_student)[0]

    st.subheader("📌 Prediction Result")

    if prediction[0] == 1:
        st.success("🎉 Student is Predicted to PASS!")
    else:
        st.error("Student is Predicted to FAIL!")

    col1, col2 = st.columns(2)

    col1.metric(
        "Pass Probability",
        f"{probabilities[1] * 100:.2f}%"
    )

    col2.metric(
        "Fail Probability",
        f"{probabilities[0] * 100:.2f}%"
    )

st.divider()

# Graph 1: Student Result Distribution
st.subheader("📊 Student Performance Distribution")

result_counts = df["Result"].value_counts().sort_index()

fig1, ax1 = plt.subplots(figsize=(8, 4))

ax1.bar(
    ["Fail", "Pass"],
    [
        result_counts.get(0, 0),
        result_counts.get(1, 0)
    ]
)

ax1.set_xlabel("Student Result")
ax1.set_ylabel("Number of Students")
ax1.set_title("Pass vs Fail Students")

st.pyplot(fig1)
plt.close(fig1)

# Graph 2: Feature Importance
st.subheader("📈 Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=True
)

fig2, ax2 = plt.subplots(figsize=(8, 4))

ax2.barh(
    importance["Feature"],
    importance["Importance"]
)

ax2.set_xlabel("Importance Score")
ax2.set_title("Factors Affecting Student Prediction")

st.pyplot(fig2)
plt.close(fig2)

st.divider()

# Footer
st.caption(
    "Developed using Python, Streamlit, Pandas and Scikit-learn."
)

st.caption(
    "Educational project using sample data. "
    "Predictions are not suitable for real academic decisions."
)
