from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from pandas.api.types import is_numeric_dtype


st.set_page_config(
    page_title="Student Performance Analysis & Prediction",
    page_icon="🎓",
    layout="wide",
)

FIELD_LABELS = {
    "school": "School Name",
    "sex": "Gender",
    "age": "Student Age",
    "address": "Home Location",
    "famsize": "Family Size",
    "Pstatus": "Parents' Living Status",
    "Mjob": "Mother's Occupation",
    "Fjob": "Father's Occupation",
    "reason": "Reason for Choosing This School",
    "guardian": "Primary Guardian",
    "traveltime": "Travel Time to School",
    "studytime": "Weekly Study Hours",
    "failures": "Previous Academic Failures",
    "schoolsup": "Additional School Support",
    "famsup": "Family Educational Support",
    "paid": "Paid Extra Classes",
    "activities": "Extracurricular Activities",
    "nursery": "Attended Nursery School",
    "higher": "Interest in Higher Education",
    "internet": "Internet Access at Home",
    "romantic": "Relationship Status",
    "freetime": "Free Time After School",
    "goout": "Social Activity Frequency",
    "health": "Self-Reported Health",
    "absences": "School Absences",
    "passed_all_grades": "Passed in All Grades?",
    "failed_class": "Class/Grade Level Failed",
    "times_failed": "Times Failed in This Class/Grade",
}

FIELD_HELP = {
    "school": "The student's school. Choose the school recorded in the dataset.",
    "sex": "The student's gender as recorded in the dataset.",
    "age": "Student age in years.",
    "address": "Whether the student's home is in an urban or rural area.",
    "famsize": "Whether the family has 3 or fewer members or more than 3.",
    "Pstatus": "Whether the student's parents live together or separately.",
    "Mjob": "Mother's occupation category recorded in the dataset.",
    "Fjob": "Father's occupation category recorded in the dataset.",
    "reason": "The main recorded reason for choosing this school.",
    "guardian": "The student's primary guardian.",
    "traveltime": "One-way travel time to school, represented by dataset bands.",
    "studytime": "Weekly study time outside of school, represented by dataset bands.",
    "failures": "Number of previous class failures; the dataset groups 4 or more together.",
    "schoolsup": "Whether the student receives additional educational support from school.",
    "famsup": "Whether the student receives educational support from family.",
    "paid": "Whether the student takes paid extra classes.",
    "activities": "Whether the student participates in extracurricular activities.",
    "nursery": "Whether the student attended nursery school.",
    "higher": "Whether the student wants to pursue higher education.",
    "internet": "Whether the student's home has internet access.",
    "romantic": "Whether the student is currently in a romantic relationship.",
    "freetime": "Self-reported free time after school, from 1 (very low) to 5 (very high).",
    "goout": "How often the student goes out with friends, from 1 (very low) to 5 (very high).",
    "health": "Choose the description that best matches the dataset health scale.",
    "absences": "Number of school absences in the recorded period.",
    "passed_all_grades": "Select Yes if the student passed every previous class/grade; otherwise select No.",
    "failed_class": "Enter the class/grade level where a failure occurred (for example, 1, 2, or 3).",
    "times_failed": "Number of times the student failed in the class/grade identified.",
}

CATEGORY_LABELS = {
    "school": {"GP": "Gabriel Pereira School", "MS": "Mousinho da Silveira School"},
    "sex": {"F": "Female", "M": "Male"},
    "address": {"U": "Urban", "R": "Rural"},
    "famsize": {"LE3": "3 or fewer family members", "GT3": "More than 3 family members"},
    "Pstatus": {"T": "Parents live together", "A": "Parents live separately"},
    "Mjob": {
        "at_home": "At home",
        "health": "Healthcare",
        "other": "Other occupation",
        "services": "Services",
        "teacher": "Teacher",
    },
    "Fjob": {
        "at_home": "At home",
        "health": "Healthcare",
        "other": "Other occupation",
        "services": "Services",
        "teacher": "Teacher",
    },
    "reason": {
        "course": "Course preference",
        "home": "Close to home",
        "other": "Other reason",
        "reputation": "School reputation",
    },
    "guardian": {"mother": "Mother", "father": "Father", "other": "Other guardian"},
    "schoolsup": {"yes": "Yes", "no": "No"},
    "famsup": {"yes": "Yes", "no": "No"},
    "paid": {"yes": "Yes", "no": "No"},
    "activities": {"yes": "Yes", "no": "No"},
    "nursery": {"yes": "Yes", "no": "No"},
    "higher": {"yes": "Yes", "no": "No"},
    "internet": {"yes": "Yes", "no": "No"},
    "romantic": {"yes": "Yes", "no": "No"},
    "health": {1: "Very poor", 2: "Poor", 3: "Fair", 4: "Good", 5: "Very good"},
}

SECTIONS = [
    (
        "Student Information",
        "Basic details about the student and school.",
        ["school", "sex", "age", "address"],
    ),
    (
        "Family Background",
        "Household details, parents' occupations, and guardian.",
        ["famsize", "Pstatus", "Mjob", "Fjob", "guardian"],
    ),
    (
        "Academic Performance",
        "School-choice context.",
        ["reason"],
    ),
    (
        "Study Habits and School Support",
        "Study time, travel, learning support, and school activities.",
        [
            "traveltime",
            "studytime",
            "schoolsup",
            "famsup",
            "paid",
            "activities",
            "nursery",
            "higher",
        ],
    ),
    (
        "Lifestyle and Personal Information",
        "Personal circumstances, social habits, health, and attendance.",
        [
            "internet",
            "romantic",
            "freetime",
            "goout",
            "health",
            "absences",
        ],
    ),
    (
        "Previous Academic Grades",
        "State whether the student passed all previous classes/grades. If not, enter the failed class level and number of failures.",
        ["passed_all_grades"],
    ),
]

base_path = Path(__file__).parent
data_path = base_path / "data" / "student-mat.csv"
model_path = base_path / "models" / "student_performance_history_bundle.pkl"

if not data_path.exists():
    st.error(f"Dataset not found: {data_path}")
    st.stop()
if not model_path.exists():
    st.error(f"Trained model not found: {model_path}")
    st.stop()

df = pd.read_csv(data_path, sep=";")
bundle = joblib.load(model_path)
model = bundle["model"]
feature_names = bundle["features"]
input_columns = [column for _, _, columns in SECTIONS for column in columns]
removed_dataset_fields = {"G3", "Medu", "Fedu", "famrel", "Dalc", "Walc", "G1", "G2"}
expected_form_fields = (
    (set(df.columns) - removed_dataset_fields - {"failures"})
    | {"passed_all_grades"}
)

if set(input_columns) != expected_form_fields:
    st.error("The form fields do not match the dataset columns. Please check the dataset schema.")
    st.stop()

st.title("Student Performance Analysis & Prediction")
st.write(
    "Estimate a student's final grade using the trained Random Forest model. "
    "Complete every field with the student's actual information."
)
st.info("All fields are required. No answers are preselected or filled in for you.")

student_data = {}

for section_title, section_description, columns in SECTIONS:
    st.subheader(section_title)
    st.caption(section_description)
    field_columns = st.columns(2)

    for index, column in enumerate(columns):
        label = FIELD_LABELS[column]
        help_text = FIELD_HELP[column]
        container = field_columns[index % 2]

        with container:
            if column == "passed_all_grades":
                student_data[column] = st.selectbox(
                    label,
                    options=["Yes", "No"],
                    index=None,
                    placeholder="Choose Yes or No",
                    help=help_text,
                    key=f"input_{column}",
                )
            elif column == "health":
                student_data[column] = st.selectbox(
                    label,
                    options=sorted(df[column].dropna().unique().tolist()),
                    index=None,
                    placeholder="Choose a health description",
                    format_func=lambda value: CATEGORY_LABELS["health"].get(value, str(value)),
                    help=help_text,
                    key=f"input_{column}",
                )
            elif is_numeric_dtype(df[column]):
                student_data[column] = st.number_input(
                    label,
                    min_value=int(df[column].min()),
                    max_value=int(df[column].max()),
                    value=None,
                    step=1,
                    help=help_text,
                    key=f"input_{column}",
                )
            else:
                options = sorted(df[column].dropna().unique().tolist())
                labels = CATEGORY_LABELS.get(column, {})
                student_data[column] = st.selectbox(
                    label,
                    options=options,
                    index=None,
                    placeholder="Choose an option",
                    format_func=lambda value, value_labels=labels: value_labels.get(
                        value, str(value)
                    ),
                    help=help_text,
                    key=f"input_{column}",
                )

missing_fields = [
    FIELD_LABELS[column]
    for column in input_columns
    if student_data.get(column) is None
]

failed_class = None
times_failed = None
if student_data.get("passed_all_grades") == "No":
    st.markdown("**Failure details**")
    st.caption(
        "The class number is recorded for context. The available training data has no class-level field, "
        "so only the number of failures is used by the prediction model."
    )
    failure_columns = st.columns(2)
    with failure_columns[0]:
        failed_class = st.number_input(
            FIELD_LABELS["failed_class"],
            min_value=1,
            value=None,
            step=1,
            help=FIELD_HELP["failed_class"],
            key="input_failed_class",
        )
    with failure_columns[1]:
        times_failed = st.number_input(
            FIELD_LABELS["times_failed"],
            min_value=1,
            max_value=int(df["failures"].max()),
            value=None,
            step=1,
            help=FIELD_HELP["times_failed"]
            + f" The dataset supports counts from 1 to {int(df['failures'].max())}.",
            key="input_times_failed",
        )
    if failed_class is None:
        missing_fields.append(FIELD_LABELS["failed_class"])
    if times_failed is None:
        missing_fields.append(FIELD_LABELS["times_failed"])

if missing_fields:
    st.warning(
        "Complete all required fields before predicting. "
        f"Still required: {', '.join(missing_fields)}."
    )

predict_clicked = st.button(
    "Predict Final Grade",
    type="primary",
    disabled=bool(missing_fields),
)

if predict_clicked and not missing_fields:
    model_input = {
        column: student_data[column]
        for column in input_columns
        if column != "passed_all_grades"
    }
    if student_data["passed_all_grades"] == "Yes":
        model_input["failures"] = 0
    else:
        model_input["failures"] = times_failed

    model_input_columns = [
        column for column in df.columns if column not in removed_dataset_fields
    ]
    input_df = pd.DataFrame([{column: model_input[column] for column in model_input_columns}])
    categorical_columns = [
        column
        for column in model_input_columns
        if not is_numeric_dtype(df[column])
    ]
    for column in categorical_columns:
        categories = sorted(df[column].dropna().unique().tolist())
        input_df[column] = pd.Categorical(input_df[column], categories=categories)

    input_encoded = pd.get_dummies(
        input_df,
        columns=categorical_columns,
        drop_first=True,
        dtype=int,
    )
    unexpected_features = set(input_encoded.columns) - set(feature_names)
    missing_features = set(feature_names) - set(input_encoded.columns)
    if unexpected_features or missing_features:
        st.error("The encoded input does not match the model's expected features.")
        st.stop()

    input_encoded = input_encoded[feature_names]
    prediction = float(model.predict(input_encoded)[0])
    prediction = max(0.0, min(20.0, prediction))

    st.subheader("Prediction Result")
    st.metric("Estimated Final Grade", f"{prediction:.2f} / 20")
    st.caption(
        "This is a machine-learning estimate, not a guaranteed result. "
        "The model uses the values entered above."
    )
