
import sys
import io
from pathlib import Path
from datetime import datetime

import pandas as pd
import streamlit as st

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.database import (
    initialize_database,
    add_prediction,
    get_all_predictions,
    clear_all_predictions,
)
from src.predict import (
    load_prediction_model,
    predict_waiting_time,
)
from src.reliability import analyze_model_agreement

MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
DATASET_PATH = BASE_DIR / "data" / "queue_dataset.csv"

FEATURES = [
    "queue_length",
    "available_counters",
    "avg_service_time",
    "hour",
    "day_of_week",
]

FEATURE_LABELS = {
    "queue_length": "Queue Length",
    "available_counters": "Available Counters",
    "avg_service_time": "Average Service Time",
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
}

st.set_page_config(
    page_title="QueueWise AI | Smart Queue Intelligence",
    page_icon="⏳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# 2. THEME CONFIGURATION
# ==================================================

if "app_theme" not in st.session_state:
    st.session_state.app_theme = "Dark"

THEMES = {
    "Dark": {
        "background": "#0B1120",
        "surface": "#151F32",
        "surface2": "#1D2A40",
        "text": "#E8EEF9",
        "muted": "#9BAAC0",
        "primary": "#6C8CFF",
        "accent": "#20C9A6",
        "border": "#2B3A52",
        "input": "#101A2B",
    },
    "Light": {
        "background": "#F3F6FC",
        "surface": "#FFFFFF",
        "surface2": "#EAF0FA",
        "text": "#17243A",
        "muted": "#65748B",
        "primary": "#4568E8",
        "accent": "#079B80",
        "border": "#DCE4F0",
        "input": "#FFFFFF",
    },
}

C = THEMES[st.session_state.app_theme]

# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {C["background"]};
        color: {C["text"]};
    }}

    .block-container {{
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.4rem;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        border-radius: 9px;
        padding: 5px 8px;
        transition: background 160ms ease;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: {C["surface2"]};
    }}

    [data-testid="stSidebar"] {{
        background: {C["surface"]};
        border-right: 1px solid {C["border"]};
    }}

    .sidebar-brand {{
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 8px 5px 19px 5px;
        margin-bottom: 5px;
    }}

    .sidebar-brand-mark {{
        width: 42px;
        height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 13px;
        background: linear-gradient(135deg, {C["primary"]}, {C["accent"]});
        color: #FFFFFF !important;
        font-size: 22px;
        font-weight: 850;
        box-shadow: 0 6px 18px rgba(55, 90, 190, .22);
    }}

    .sidebar-brand-title {{
        color: {C["text"]};
        font-size: 19px;
        font-weight: 850;
        line-height: 1.15;
        letter-spacing: -.45px;
    }}

    .sidebar-brand-subtitle {{
        color: {C["muted"]};
        font-size: 8px;
        font-weight: 800;
        letter-spacing: 1.05px;
        margin-top: 5px;
    }}

    .sidebar-group-title {{
        color: {C["muted"]};
        font-size: 9px;
        font-weight: 850;
        letter-spacing: 1.35px;
        margin: 13px 0 5px 7px;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] > div {{
        gap: 3px;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label {{
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 6px 9px;
        margin: 1px 0;
        transition: background 150ms ease, border-color 150ms ease;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
        background: {C["surface2"]};
        border-color: {C["border"]};
    }}

    .sidebar-footer {{
        color: {C["muted"]};
        font-size: 9px;
        font-weight: 750;
        letter-spacing: .8px;
        padding: 13px 5px 3px;
        opacity: .85;
    }}

    [data-testid="stSidebar"] * {{
        color: {C["text"]};
    }}

    h1, h2, h3, h4 {{
        color: {C["text"]} !important;
    }}

    p, label, li {{
        color: {C["muted"]};
    }}

    .hero {{
        background: linear-gradient(
            120deg,
            {C["surface"]},
            {C["surface2"]}
        );
        border: 1px solid {C["border"]};
        border-radius: 18px;
        padding: 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.10);
    }}

    .hero h1 {{
        font-size: 34px;
        margin-bottom: 8px;
    }}

    .hero p {{
        font-size: 15px;
        margin-bottom: 0;
    }}

    .metric-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        padding: 20px;
        border-radius: 15px;
        min-height: 120px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.08);
        transition: transform 160ms ease, border-color 160ms ease;
    }}

    .metric-card:hover {{
        transform: translateY(-2px);
        border-color: {C["primary"]};
    }}

    .metric-label {{
        color: {C["muted"]};
        font-size: 13px;
        margin-bottom: 8px;
    }}

    .metric-value {{
        color: {C["text"]};
        font-size: 27px;
        font-weight: 750;
    }}

    .metric-note {{
        color: {C["muted"]};
        font-size: 12px;
        margin-top: 5px;
    }}

    .info-card {{
        background: {C["surface"]};
        border: 1px solid {C["border"]};
        padding: 18px;
        border-radius: 14px;
        margin-bottom: 12px;
    }}

    .recommendation {{
        background: {C["surface2"]};
        border-left: 4px solid {C["accent"]};
        border-radius: 10px;
        padding: 16px;
        margin: 10px 0;
    }}

    .section-note {{
        color: {C["muted"]};
        font-size: 13px;
    }}

    .stButton > button, .stFormSubmitButton > button {{
        border-radius: 10px;
        border: 0;
        background: {C["primary"]};
        color: white;
        font-weight: 650;
        padding: 10px 18px;
        transition: filter 160ms ease, transform 160ms ease;
    }}

    .stButton > button:hover, .stFormSubmitButton > button:hover {{
        filter: brightness(1.08);
        transform: translateY(-1px);
        color: white;
    }}

    .stDownloadButton > button {{
        border-radius: 9px;
        border: 1px solid {C["primary"]};
    }}

    input, textarea {{
        background-color: {C["input"]} !important;
        color: {C["text"]} !important;
    }}

    [data-testid="stMetric"] {{
        background: {C["surface"]};
        padding: 15px;
        border-radius: 12px;
        border: 1px solid {C["border"]};
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid {C["border"]};
        border-radius: 10px;
    }}

    hr {{
        border-color: {C["border"]};
    }}

    .footer {{
        text-align: center;
        color: {C["muted"]};
        font-size: 12px;
        padding: 25px 0 10px;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================
# 4. DATABASE AND MODEL
# ==================================================

initialize_database()


@st.cache_resource
def load_model():
    """Load the trained model through the centralized prediction module."""
    if not MODEL_PATH.is_file():
        return None

    try:
        return load_prediction_model(MODEL_PATH)
    except Exception as exc:
        st.error(f"Unable to load the trained Random Forest model: {exc}")
        return None


model = load_model()


def load_history():

    records = get_all_predictions()

    if not records:
        return pd.DataFrame(
            columns=[
                "id",
                "timestamp",
                "queue_length",
                "available_counters",
                "avg_service_time",
                "hour",
                "day_of_week",
                "predicted_waiting_time",
            ]
        )

    df = pd.DataFrame(records)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    numeric_columns = [
        "queue_length",
        "available_counters",
        "avg_service_time",
        "hour",
        "predicted_waiting_time",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    df = df.dropna(
        subset=["predicted_waiting_time"]
    )

    return df


def load_dataset():

    if not DATASET_PATH.exists():
        return None

    try:
        return pd.read_csv(DATASET_PATH)
    except Exception:
        return None


# ==================================================
# 5. QUEUE INTELLIGENCE FUNCTIONS
# ==================================================

def classify_queue(waiting_time):

    if waiting_time < 10:
        return "Low", "🟢"

    elif waiting_time < 25:
        return "Moderate", "🟡"

    elif waiting_time < 45:
        return "High", "🟠"

    return "Critical", "🔴"


def generate_recommendations(
    queue_length,
    available_counters,
    avg_service_time,
    waiting_time,
):

    recommendations = []

    if waiting_time >= 45:

        recommendations.append(
            "Critical queue condition: consider opening "
            "additional service counters if staff are available."
        )

    elif waiting_time >= 25:

        recommendations.append(
            "High waiting-time estimate: review counter "
            "availability and consider redistributing staff."
        )

    elif waiting_time >= 10:

        recommendations.append(
            "Moderate queue condition: monitor the queue "
            "and maintain sufficient counter availability."
        )

    else:

        recommendations.append(
            "The estimated waiting time is relatively low. "
            "Continue normal service operations."
        )

    if queue_length >= 30:

        recommendations.append(
            "The queue contains many people. Consider "
            "organizing the waiting area and managing arrivals."
        )

    if available_counters <= 1:

        recommendations.append(
            "Only one counter is available. Additional "
            "service capacity may help if staffing permits."
        )

    if avg_service_time >= 7:

        recommendations.append(
            "Average service duration is relatively high. "
            "Review the service workflow for possible delays."
        )

    return recommendations


def metric_card(label, value, note=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, description=None):

    st.subheader(title)

    if description:

        st.markdown(
            f'<p class="section-note">{description}</p>',
            unsafe_allow_html=True,
        )


# ==================================================
# 6. AI EXPLAINABILITY FUNCTION
# ==================================================

def get_feature_importance():

    if model is None:
        return None

    if not hasattr(model, "feature_importances_"):
        return None

    importance_values = model.feature_importances_

    if len(importance_values) != len(FEATURES):
        return None

    importance_df = pd.DataFrame({
        "Feature": FEATURES,
        "Feature Name": [
            FEATURE_LABELS[feature]
            for feature in FEATURES
        ],
        "Importance": importance_values,
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False,
    ).reset_index(drop=True)

    importance_df["Importance (%)"] = (
        importance_df["Importance"] * 100
    )

    return importance_df



def get_tree_prediction_range(input_data):
    """
    Return the 10th-90th percentile spread across individual forest trees.
    This is a model-dispersion indicator, NOT a calibrated confidence interval.
    """
    if model is None or not hasattr(model, "estimators_"):
        return None

    try:
        tree_values = [
            float(tree.predict(input_data)[0])
            for tree in model.estimators_
        ]
        if not tree_values:
            return None
        return (
            float(pd.Series(tree_values).quantile(0.10)),
            float(pd.Series(tree_values).quantile(0.90)),
            float(pd.Series(tree_values).std(ddof=1)) if len(tree_values) > 1 else 0.0,
        )
    except Exception:
        return None



# ==================================================
# 7. PDF REPORT GENERATION
# ==================================================

def create_pdf_report(
    history,
    feature_importance,
    dataset,
    scenario_results=None,
    scenario_context=None,
):
    """
    Build a downloadable PDF report using ReportLab.
    Returns PDF bytes.
    """
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle,
            PageBreak,
            KeepTogether,
        )
    except ImportError as exc:
        raise ImportError(
            "ReportLab is not installed. Run: pip install reportlab"
        ) from exc

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="QueueWise AI - Project Report",
        author="QueueWise AI",
    )

    navy = colors.HexColor("#14233B")
    blue = colors.HexColor("#4568E8")
    pale = colors.HexColor("#EEF3FF")
    grey = colors.HexColor("#5E6B7D")
    light_grey = colors.HexColor("#F4F6FA")
    white = colors.white

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=31,
        textColor=navy,
        alignment=TA_CENTER,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        leading=15,
        textColor=grey,
        alignment=TA_CENTER,
        spaceAfter=16,
    ))
    styles.add(ParagraphStyle(
        name="SectionHeadingCustom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=blue,
        spaceBefore=12,
        spaceAfter=7,
    ))
    styles.add(ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontSize=9,
        leading=14,
        textColor=navy,
        spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="SmallCustom",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=10,
        textColor=grey,
    ))

    story = []
    generated_at = datetime.now().strftime("%d %B %Y, %I:%M %p")

    def para(text, style="BodyCustom"):
        return Paragraph(str(text), styles[style])

    def make_table(rows, widths=None):
        table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("LEADING", (0, 0), (-1, -1), 11),
            ("BACKGROUND", (0, 1), (-1, -1), light_grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, light_grey]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D8DFEA")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return table

    def draw_page(canvas, document):
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(navy)
        canvas.rect(0, height - 8 * mm, width, 8 * mm, fill=1, stroke=0)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(grey)
        canvas.drawString(18 * mm, 10 * mm, "QueueWise AI | Project Report")
        canvas.drawRightString(
            width - 18 * mm, 10 * mm, f"Page {document.page}"
        )
        canvas.restoreState()

    story.append(Spacer(1, 18 * mm))
    story.append(para("QUEUEWISE AI", "ReportTitle"))
    story.append(para(
        "AI-Powered Queue Waiting-Time Prediction and "
        "Smart Crowd Management System",
        "ReportSubtitle",
    ))
    story.append(Spacer(1, 8 * mm))

    cover_rows = [
        ["REPORT INFORMATION", "DETAILS"],
        ["Report generated", generated_at],
        ["Selected machine-learning model", "Random Forest Regression"],
        ["Dashboard version", "10.0 - Professional Interface"],
        ["Saved prediction records", f"{len(history):,}"],
    ]
    story.append(make_table(cover_rows, [62 * mm, 95 * mm]))
    story.append(Spacer(1, 12 * mm))
    story.append(para(
        "<b>Purpose</b><br/>This report summarizes the QueueWise AI "
        "prototype, its machine-learning evaluation, explainability "
        "results, saved prediction analytics and any available scenario "
        "comparison results.",
    ))
    story.append(para(
        "<b>Important scope note</b><br/>The current model was trained "
        "using simulated data. Its predictions and evaluation scores "
        "must not be interpreted as verified real-world performance.",
    ))
    story.append(PageBreak())

    story.append(para("1. Executive Summary", "SectionHeadingCustom"))
    story.append(para(
        "QueueWise AI estimates queue waiting time from queue length, "
        "available service counters, average service duration, hour of "
        "day and day of week. The application combines a trained Random "
        "Forest regression model with a Streamlit dashboard, SQLite "
        "prediction history, queue-condition rules and model explainability."
    ))

    if not history.empty:
        summary_rows = [
            ["ANALYTIC INDICATOR", "VALUE"],
            ["Total saved predictions", f"{len(history):,}"],
            ["Average estimated waiting time",
             f"{history['predicted_waiting_time'].mean():.2f} minutes"],
            ["Minimum estimated waiting time",
             f"{history['predicted_waiting_time'].min():.2f} minutes"],
            ["Maximum estimated waiting time",
             f"{history['predicted_waiting_time'].max():.2f} minutes"],
            ["Average queue length", f"{history['queue_length'].mean():.2f} people"],
            ["Average available counters",
             f"{history['available_counters'].mean():.2f}"],
        ]
    else:
        summary_rows = [
            ["ANALYTIC INDICATOR", "VALUE"],
            ["Saved prediction records", "No records available"],
        ]
    story.append(make_table(summary_rows, [80 * mm, 77 * mm]))

    story.append(para("2. System Overview", "SectionHeadingCustom"))
    story.append(para(
        "The prediction workflow accepts queue-related inputs, prepares "
        "them in the required feature order, sends them to the trained "
        "Random Forest model, displays the estimated waiting time and "
        "stores user-initiated predictions in SQLite. Separate dashboard "
        "modules provide queue intelligence, analytics, explainability "
        "and scenario simulation."
    ))
    workflow_rows = [
        ["COMPONENT", "ROLE"],
        ["Python and Pandas", "Application logic and data handling"],
        ["Scikit-learn", "Machine-learning model development"],
        ["Random Forest", "Waiting-time regression prediction"],
        ["Streamlit", "Interactive web dashboard"],
        ["SQLite", "Persistent prediction history"],
        ["Joblib", "Loading the saved trained model"],
    ]
    story.append(make_table(workflow_rows, [55 * mm, 102 * mm]))

    story.append(para("3. Model Performance", "SectionHeadingCustom"))
    performance_rows = [
        ["MODEL", "MAE", "RMSE", "R² SCORE"],
        ["Linear Regression", "20.48", "28.33", "0.7034"],
        ["Decision Tree", "10.23", "15.18", "0.9149"],
        ["Random Forest", "3.87", "5.70", "0.9880"],
    ]
    story.append(make_table(performance_rows, [
        55 * mm, 30 * mm, 30 * mm, 42 * mm
    ]))
    story.append(para(
        "MAE and RMSE measure prediction error (lower is better). R² "
        "summarizes explained variation (higher is generally better). "
        "These recorded evaluation results come from a synthetic dataset "
        "generated using a predefined formula; they do not establish "
        "real-world accuracy."
    ))

    story.append(para("4. AI Explainability", "SectionHeadingCustom"))
    if feature_importance is not None and not feature_importance.empty:
        importance_rows = [["RANK", "FEATURE", "IMPORTANCE"]]
        for rank, row in feature_importance.iterrows():
            importance_rows.append([
                str(rank + 1),
                str(row["Feature Name"]),
                f"{float(row['Importance (%)']):.2f}%",
            ])
        story.append(make_table(importance_rows, [
            25 * mm, 82 * mm, 50 * mm
        ]))
        story.append(para(
            "Feature importance is a relative, global measure of how "
            "features contributed to tree-based splitting decisions. "
            "It does not indicate whether a feature raises or lowers "
            "waiting time and does not prove causation."
        ))
    else:
        story.append(para(
            "Feature-importance values were unavailable when this report "
            "was generated."
        ))

    story.append(para("5. Prediction History Analytics", "SectionHeadingCustom"))
    if not history.empty:
        hourly = (
            history.groupby("hour")["predicted_waiting_time"]
            .mean().sort_index()
        )
        hourly_rows = [["HOUR", "AVERAGE ESTIMATED WAIT"]]
        for hour_value, mean_value in hourly.items():
            hourly_rows.append([
                f"{int(hour_value):02d}:00",
                f"{float(mean_value):.2f} minutes",
            ])
        story.append(para(
            f"The database currently contains {len(history)} saved "
            "prediction records. Average estimates grouped by recorded "
            "hour are shown below."
        ))
        story.append(make_table(hourly_rows, [55 * mm, 102 * mm]))

        recent = history.sort_values(
            "timestamp", ascending=False
        ).head(10)
        recent_rows = [[
            "TIMESTAMP", "QUEUE", "COUNTERS", "WAIT (MIN)"
        ]]
        for _, row in recent.iterrows():
            stamp = row["timestamp"]
            stamp_text = (
                stamp.strftime("%Y-%m-%d %H:%M")
                if pd.notna(stamp) else "Unknown"
            )
            recent_rows.append([
                stamp_text,
                str(int(row["queue_length"])),
                str(int(row["available_counters"])),
                f"{float(row['predicted_waiting_time']):.2f}",
            ])
        story.append(Spacer(1, 5 * mm))
        story.append(para("Most recent saved predictions (up to 10):"))
        story.append(make_table(recent_rows, [
            62 * mm, 25 * mm, 30 * mm, 40 * mm
        ]))
    else:
        story.append(para(
            "No saved prediction records were available at report time. "
            "Run predictions from the AI Prediction page to populate "
            "this section."
        ))

    story.append(para("6. Scenario Simulator Results", "SectionHeadingCustom"))
    if scenario_results is not None and not scenario_results.empty:
        if scenario_context:
            story.append(para(
                f"Shared time conditions: {scenario_context.get('day', 'N/A')} "
                f"at {scenario_context.get('hour', 'N/A')}:00."
            ))
        scenario_rows = [[
            "SCENARIO", "QUEUE", "COUNTERS", "SERVICE (MIN)", "WAIT (MIN)"
        ]]
        for _, row in scenario_results.iterrows():
            scenario_rows.append([
                str(row["Scenario"]),
                str(int(row["Queue Length"])),
                str(int(row["Available Counters"])),
                f"{float(row['Average Service Time']):.1f}",
                f"{float(row['Estimated Waiting Time (minutes)']):.2f}",
            ])
        story.append(make_table(scenario_rows, [
            31 * mm, 22 * mm, 25 * mm, 35 * mm, 44 * mm
        ]))
        best = scenario_results.loc[
            scenario_results["Estimated Waiting Time (minutes)"].idxmin()
        ]
        story.append(para(
            f"<b>Lowest estimated wait:</b> {best['Scenario']} "
            f"({best['Estimated Waiting Time (minutes)']:.2f} minutes)."
        ))
    else:
        story.append(para(
            "No scenario comparison was present in the current dashboard "
            "session when this report was generated. Run the Scenario "
            "Simulator and generate the report again to include its results."
        ))

    story.append(para("7. Limitations and Future Work", "SectionHeadingCustom"))
    limitations = [
        "The model was trained on simulated rather than real-world queue data.",
        "Queue-condition labels use configurable prototype thresholds.",
        "Historical peak-hour analysis reflects saved prediction records only.",
        "The system does not currently implement live camera-based monitoring.",
        "Feature importance is model-specific and is not causal evidence.",
    ]
    for item in limitations:
        story.append(para(f"&bull; {item}"))
    story.append(para(
        "<b>Potential future work:</b> validate using real queue observations, "
        "integrate live counter information, evaluate additional models, "
        "and add complementary explainability techniques such as permutation "
        "importance or SHAP."
    ))

    story.append(Spacer(1, 8 * mm))
    story.append(para(
        "End of report. Generated by the QueueWise AI dashboard.",
        "SmallCustom",
    ))

    doc.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    return buffer.getvalue()




# ==================================================
# 7A. SYSTEM ARCHITECTURE AND DIAGNOSTIC CHECKS
# ==================================================

def run_system_checks():
    """Run read-only technical checks without changing project data."""
    checks = []

    def add_check(name, expected, actual, passed, detail=""):
        checks.append({
            "Test ID": f"SYS-{len(checks) + 1:02d}",
            "Test": name,
            "Expected Result": expected,
            "Actual Result": actual,
            "Status": "PASS" if passed else "CHECK",
            "Details": detail,
        })

    add_check(
        "Random Forest model file",
        "Model file exists",
        "Found" if MODEL_PATH.exists() else "Not found",
        MODEL_PATH.exists(),
        str(MODEL_PATH),
    )

    add_check(
        "Model loading",
        "Trained model is loaded",
        "Loaded" if model is not None else "Unavailable",
        model is not None,
        "Uses the saved Random Forest model.",
    )

    dataset_columns_ok = (
        dataset is not None and all(feature in dataset.columns for feature in FEATURES)
    )
    add_check(
        "Training dataset",
        "CSV is readable and contains all five input features",
        (
            f"Readable; {len(dataset):,} rows"
            if dataset is not None else "Unavailable or unreadable"
        ),
        dataset_columns_ok,
        "Checks dataset availability and input-feature columns.",
    )

    try:
        records = get_all_predictions()
        add_check(
            "SQLite database read",
            "Prediction history can be queried",
            f"Query successful; {len(records)} records",
            True,
            "Read-only check; no records were inserted or deleted.",
        )
    except Exception as exc:
        add_check(
            "SQLite database read",
            "Prediction history can be queried",
            "Query failed",
            False,
            str(exc),
        )

    if model is not None:
        try:
            prediction_value = predict_waiting_time(
                model=model,
                queue_length=20,
                available_counters=2,
                avg_service_time=5.0,
                hour=12,
                day_of_week=0,
            )
            prediction_ok = pd.notna(prediction_value)
            add_check(
                "Model prediction smoke test",
                "Model returns one numeric estimate",
                f"{prediction_value:.2f} minutes",
                prediction_ok,
                "Uses a temporary in-memory sample; does not save history.",
            )
        except Exception as exc:
            add_check(
                "Model prediction smoke test",
                "Model returns one numeric estimate",
                "Prediction failed",
                False,
                str(exc),
            )
    else:
        add_check(
            "Model prediction smoke test",
            "Model returns one numeric estimate",
            "Skipped because model is unavailable",
            False,
            "Load the trained model before rerunning this check.",
        )

    importance_ok = feature_importance is not None and len(feature_importance) == len(FEATURES)
    add_check(
        "Feature importance",
        "Five feature-importance values are available",
        (
            f"{len(feature_importance)} values"
            if feature_importance is not None else "Unavailable"
        ),
        importance_ok,
        "Checks the model's native feature_importances_ attribute.",
    )

    try:
        import reportlab  # noqa: F401
        reportlab_ok = True
        reportlab_actual = "Installed"
        reportlab_detail = "PDF report dependency is available."
    except ImportError:
        reportlab_ok = False
        reportlab_actual = "Not installed"
        reportlab_detail = "Install with: pip install reportlab"

    add_check(
        "PDF report dependency",
        "ReportLab is installed",
        reportlab_actual,
        reportlab_ok,
        reportlab_detail,
    )

    return pd.DataFrame(checks)


# ==================================================
# 8. SIDEBAR NAVIGATION
# ==================================================

def _set_active_navigation(key):
    """Remember which destination was selected across navigation groups."""
    st.session_state.active_page = st.session_state[key]


if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-mark">Q</div>
            <div class="sidebar-brand-copy">
                <div class="sidebar-brand-title">QueueWise AI</div>
                <div class="sidebar-brand-subtitle">QUEUE INTELLIGENCE PLATFORM</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-group-title">WORKSPACE</div>', unsafe_allow_html=True)
    core_pages = ["Overview", "AI Prediction", "Live Queue Monitor"]
    st.radio(
        "Workspace navigation",
        core_pages,
        key="nav_workspace",
        format_func=lambda item: {
            "Overview": "⌂   Overview",
            "AI Prediction": "✦   AI Prediction",
            "Live Queue Monitor": "◉   Live Queue Monitor",
        }[item],
        label_visibility="collapsed",
        on_change=_set_active_navigation,
        args=("nav_workspace",),
    )

    st.markdown('<div class="sidebar-group-title">QUEUE INTELLIGENCE</div>', unsafe_allow_html=True)
    intelligence_pages = [
        "Queue Intelligence",
        "Scenario Simulator",
        "Prediction Reliability",
    ]
    st.radio(
        "Queue intelligence navigation",
        intelligence_pages,
        key="nav_intelligence",
        format_func=lambda item: {
            "Queue Intelligence": "◈   Queue Intelligence",
            "Scenario Simulator": "⇄   Scenario Simulator",
            "Prediction Reliability": "✓   Prediction Reliability",
        }[item],
        label_visibility="collapsed",
        on_change=_set_active_navigation,
        args=("nav_intelligence",),
    )

    st.markdown('<div class="sidebar-group-title">ANALYTICS & MODELS</div>', unsafe_allow_html=True)
    analytics_pages = [
        "Analytics & History",
        "Advanced History Explorer",
        "AI Explainability",
        "Model Performance",
    ]
    st.radio(
        "Analytics navigation",
        analytics_pages,
        key="nav_analytics",
        format_func=lambda item: {
            "Analytics & History": "▥   Analytics & History",
            "Advanced History Explorer": "⌕   Advanced History Explorer",
            "AI Explainability": "⌘   AI Explainability",
            "Model Performance": "▤   Model Performance",
        }[item],
        label_visibility="collapsed",
        on_change=_set_active_navigation,
        args=("nav_analytics",),
    )

    st.markdown('<div class="sidebar-group-title">REPORTS & SYSTEM</div>', unsafe_allow_html=True)
    system_pages = [
        "PDF Reports",
        "System Architecture & Testing",
        "About Project",
        "Settings",
    ]
    st.radio(
        "Reports and system navigation",
        system_pages,
        key="nav_system",
        format_func=lambda item: {
            "PDF Reports": "▧   PDF Reports",
            "System Architecture & Testing": "⌬   System Architecture & Testing",
            "About Project": "ⓘ   About Project",
            "Settings": "⚙   Settings",
        }[item],
        label_visibility="collapsed",
        on_change=_set_active_navigation,
        args=("nav_system",),
    )

    page = st.session_state.active_page

    st.divider()
    st.markdown('<div class="sidebar-group-title">APPEARANCE</div>', unsafe_allow_html=True)
    selected_theme = st.selectbox(
        "Choose theme",
        ["Dark", "Light"],
        index=0 if st.session_state.app_theme == "Dark" else 1,
        label_visibility="collapsed",
    )

    if selected_theme != st.session_state.app_theme:
        st.session_state.app_theme = selected_theme
        st.rerun()

    st.divider()
    st.markdown('<div class="sidebar-group-title">SYSTEM STATUS</div>', unsafe_allow_html=True)
    if model is not None:
        st.success("AI Model Loaded", icon="🤖")
    else:
        st.error("Model File Not Found", icon="⚠️")
    st.success("Database Connected", icon="🗄️")

    st.markdown(
        '<div class="sidebar-footer">QUEUEWISE AI <span>•</span> VERSION 10.0</div>',
        unsafe_allow_html=True,
    )


# ==================================================
# 8. LOAD SHARED DATA
# ==================================================

history = load_history()
dataset = load_dataset()
feature_importance = get_feature_importance()


# ==================================================
# 9. OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <div style="font-size:12px; letter-spacing:2px; font-weight:700; opacity:.8;">
                QUEUE OPERATIONS INTELLIGENCE
            </div>
            <h1>QueueWise AI Command Center</h1>
            <p>
                Monitor saved prediction activity, understand queue conditions,
                and explore AI-powered waiting-time estimates from one workspace.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_predictions = len(history)

    if total_predictions > 0:
        avg_wait = float(history["predicted_waiting_time"].mean())
        avg_queue = float(history["queue_length"].mean())
        max_wait = float(history["predicted_waiting_time"].max())
        latest_prediction = history.sort_values("timestamp").iloc[-1]
    else:
        avg_wait = 0.0
        avg_queue = 0.0
        max_wait = 0.0
        latest_prediction = None

    # Executive KPI row
    st.markdown("### Operational Snapshot")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "Total Predictions",
            f"{total_predictions:,}",
            "Saved prediction records",
        )

    with col2:
        metric_card(
            "Average Waiting Time",
            f"{avg_wait:.1f} min",
            "Average of saved estimates",
        )

    with col3:
        metric_card(
            "Average Queue Length",
            f"{avg_queue:.1f}",
            "People per saved prediction",
        )

    with col4:
        metric_card(
            "Highest Estimated Wait",
            f"{max_wait:.1f} min",
            "Maximum saved estimate",
        )

    st.divider()

    # Current system and latest recorded prediction
    st.markdown("### System Overview")
    status_col, latest_col = st.columns([1, 2])

    with status_col:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Platform Status")
        if model is not None:
            st.success("Prediction model loaded")
        else:
            st.error("Prediction model unavailable")
        st.success("Database initialized")
        st.caption("The dashboard uses the saved prediction history shown below.")
        st.markdown("</div>", unsafe_allow_html=True)

    with latest_col:
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.markdown("#### Latest Saved Prediction")
        if latest_prediction is not None:
            latest_wait = float(latest_prediction["predicted_waiting_time"])
            latest_queue = int(latest_prediction["queue_length"])
            latest_time = latest_prediction["timestamp"]
            st.metric("Estimated waiting time", f"{latest_wait:.1f} minutes")
            st.caption(
                f"Queue length: {latest_queue} people  |  "
                f"Recorded: {latest_time.strftime('%d %b %Y, %I:%M %p') if pd.notna(latest_time) else 'Time unavailable'}"
            )
        else:
            st.info("No saved predictions yet. Create a prediction to populate this overview.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # Activity analytics
    st.markdown("### Prediction Analytics")
    st.caption("These charts are based on records saved in the local SQLite database.")

    if not history.empty:
        chart_data = history.dropna(
            subset=["timestamp", "predicted_waiting_time"]
        ).sort_values("timestamp")

        if not chart_data.empty:
            st.markdown("#### Waiting-Time Trend")
            trend_data = chart_data.set_index("timestamp")[
                "predicted_waiting_time"
            ]
            st.area_chart(
                trend_data,
                color="#6C8CFF",
                height=260,
            )

        left, right = st.columns(2)

        with left:
            st.markdown("#### Queue Length Distribution")
            queue_distribution = (
                history["queue_length"]
                .dropna()
                .value_counts()
                .sort_index()
            )
            if not queue_distribution.empty:
                st.bar_chart(queue_distribution, height=230)
            else:
                st.info("Queue-length data is not available.")

        with right:
            st.markdown("#### Waiting-Time Distribution")
            wait_distribution = (
                history["predicted_waiting_time"]
                .dropna()
                .round()
                .value_counts()
                .sort_index()
            )
            if not wait_distribution.empty:
                st.bar_chart(wait_distribution, height=230)
            else:
                st.info("Waiting-time data is not available.")

        st.divider()

        st.markdown("### Recent Prediction Records")
        recent = history.sort_values(
            "timestamp",
            ascending=False,
        ).head(8).copy()

        recent["timestamp"] = recent["timestamp"].dt.strftime(
            "%d %b %Y, %I:%M %p"
        )
        recent["predicted_waiting_time"] = recent[
            "predicted_waiting_time"
        ].map(lambda value: f"{value:.1f} min")
        recent["queue_length"] = recent["queue_length"].map(
            lambda value: f"{int(value)} people" if pd.notna(value) else "—"
        )

        display_columns = [
            column for column in [
                "timestamp",
                "queue_length",
                "available_counters",
                "avg_service_time",
                "predicted_waiting_time",
            ]
            if column in recent.columns
        ]

        st.dataframe(
            recent[display_columns],
            use_container_width=True,
            hide_index=True,
            column_config={
                "timestamp": "Recorded At",
                "queue_length": "Queue Length",
                "available_counters": "Available Counters",
                "avg_service_time": st.column_config.NumberColumn(
                    "Avg. Service Time",
                    format="%.1f min",
                ),
                "predicted_waiting_time": "AI Estimated Wait",
            },
        )

    else:
        st.info(
            "No prediction history yet. Visit AI Prediction to create "
            "your first record and populate the analytics dashboard."
        )

    st.divider()

    st.markdown("### Core Platform Capabilities")
    a, b, c = st.columns(3)

    with a:
        st.markdown(
            """
            <div class="info-card">
                <h4>🤖 AI Waiting-Time Prediction</h4>
                Estimate waiting time using the trained Random Forest regression model.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with b:
        st.markdown(
            """
            <div class="info-card">
                <h4>📊 Queue Intelligence</h4>
                Review queue conditions and explore operational recommendations.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c:
        st.markdown(
            """
            <div class="info-card">
                <h4>🧠 Model Explainability</h4>
                Examine the relative importance of the model input features.
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================================================
# 10. AI PREDICTION PAGE
# ==================================================

elif page == "AI Prediction":

    st.markdown(
        """
        <div class="hero">
            <h1>🤖 AI Waiting-Time Prediction</h1>
            <p>
                Enter queue conditions to estimate the
                expected waiting time using machine learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None:

        st.error(
            "The Random Forest model could not be loaded. "
            "Check the models folder."
        )

    else:

        with st.form("prediction_form"):

            st.markdown("### Queue Information")

            col1, col2 = st.columns(2)

            with col1:

                queue_length = st.number_input(
                    "People Waiting",
                    min_value=1,
                    max_value=50,
                    value=20,
                    step=1,
                )

                available_counters = st.number_input(
                    "Available Counters",
                    min_value=1,
                    max_value=5,
                    value=2,
                    step=1,
                )

                avg_service_time = st.number_input(
                    "Average Service Time (minutes)",
                    min_value=2.0,
                    max_value=10.0,
                    value=5.0,
                    step=0.5,
                )

            with col2:

                hour = st.slider(
                    "Hour of Day",
                    min_value=8,
                    max_value=20,
                    value=12,
                )

                selected_day = st.selectbox(
                    "Day of Week",
                    [
                        "Monday",
                        "Tuesday",
                        "Wednesday",
                        "Thursday",
                        "Friday",
                        "Saturday",
                        "Sunday",
                    ],
                )

            submitted = st.form_submit_button(
                "🚀 Predict Waiting Time",
                use_container_width=True,
            )

        if submitted:

            day_number = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ].index(selected_day)

            prediction = predict_waiting_time(
                model=model,
                queue_length=queue_length,
                available_counters=available_counters,
                avg_service_time=avg_service_time,
                hour=hour,
                day_of_week=day_number,
            )

            add_prediction(
                int(queue_length),
                int(available_counters),
                float(avg_service_time),
                int(hour),
                selected_day,
                prediction,
            )

            st.session_state.last_prediction = {
                "waiting_time": prediction,
                "queue_length": queue_length,
                "available_counters": available_counters,
                "avg_service_time": avg_service_time,
                "hour": hour,
                "day": selected_day,
            }

            st.success(
                "Prediction completed and saved successfully!"
            )

        if "last_prediction" in st.session_state:

            result = st.session_state.last_prediction

            waiting_time = result["waiting_time"]

            category, emoji = classify_queue(waiting_time)

            st.divider()

            st.markdown("### Prediction Result")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                            Estimated Waiting Time
                        </div>
                        <div class="metric-value">
                            {waiting_time:.2f} minutes
                        </div>
                        <div class="metric-note">
                            Random Forest Regression
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with col2:

                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">
                            Queue Condition
                        </div>
                        <div class="metric-value">
                            {emoji} {category}
                        </div>
                        <div class="metric-note">
                            Based on prototype classification rules
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Tree-to-tree spread is shown as an uncertainty indicator, not a guarantee.
            prediction_input_for_range = pd.DataFrame(
                [[
                    result["queue_length"],
                    result["available_counters"],
                    result["avg_service_time"],
                    result["hour"],
                    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"].index(result["day"]),
                ]],
                columns=FEATURES,
            )
            tree_range = get_tree_prediction_range(prediction_input_for_range)
            if tree_range is not None:
                low_estimate, high_estimate, tree_spread = tree_range
                st.markdown("### Model Variation Indicator")
                range_col1, range_col2, range_col3 = st.columns(3)
                range_col1.metric("10th Percentile", f"{max(0, low_estimate):.2f} min")
                range_col2.metric("90th Percentile", f"{max(0, high_estimate):.2f} min")
                range_col3.metric("Tree Prediction Std. Dev.", f"{tree_spread:.2f} min")
                st.caption(
                    "This range describes variation among individual Random Forest trees. "
                    "It is not a statistically calibrated confidence interval or a guarantee "
                    "of the actual waiting time."
                )

            st.markdown("### Smart Recommendations")

            recommendations = generate_recommendations(
                result["queue_length"],
                result["available_counters"],
                result["avg_service_time"],
                waiting_time,
            )

            for recommendation in recommendations:

                st.markdown(
                    f"""
                    <div class="recommendation">
                        💡 {recommendation}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.info(
                "This prediction is generated by a model trained "
                "on simulated data. It is an experimental estimate, "
                "not a verified real-world waiting time."
            )


# ==================================================
# 11. PREDICTION RELIABILITY / MODEL AGREEMENT
# ==================================================

elif page == "Prediction Reliability":

    st.markdown(
        """
        <div class="hero">
            <h1>📐 Prediction Reliability Analysis</h1>
            <p>
                Compare estimates from all three trained models and inspect
                how closely their predictions agree for the same queue conditions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "This page measures agreement among Linear Regression, Decision Tree, "
        "and Random Forest. Model disagreement is a diagnostic signal; it is "
        "not a probability of correctness, a guaranteed error margin, or a "
        "statistically calibrated confidence interval."
    )

    with st.form("reliability_analysis_form"):
        st.markdown("### Queue Conditions")
        reliability_col1, reliability_col2 = st.columns(2)

        with reliability_col1:
            reliability_queue = st.number_input(
                "People Waiting",
                min_value=1,
                max_value=50,
                value=20,
                step=1,
                key="reliability_queue_length",
            )
            reliability_counters = st.number_input(
                "Available Counters",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
                key="reliability_available_counters",
            )
            reliability_service = st.number_input(
                "Average Service Time (minutes)",
                min_value=2.0,
                max_value=10.0,
                value=5.0,
                step=0.5,
                key="reliability_avg_service_time",
            )

        with reliability_col2:
            reliability_hour = st.slider(
                "Hour of Day",
                min_value=8,
                max_value=20,
                value=12,
                key="reliability_hour",
            )
            reliability_day = st.selectbox(
                "Day of Week",
                [
                    "Monday", "Tuesday", "Wednesday", "Thursday",
                    "Friday", "Saturday", "Sunday",
                ],
                key="reliability_day",
            )

        reliability_submitted = st.form_submit_button(
            "🔍 Analyze Model Agreement",
            use_container_width=True,
        )

    if reliability_submitted:
        reliability_day_number = [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday",
        ].index(reliability_day)

        try:
            reliability_result = analyze_model_agreement(
                queue_length=reliability_queue,
                available_counters=reliability_counters,
                avg_service_time=reliability_service,
                hour=reliability_hour,
                day_of_week=reliability_day_number,
            )
            st.session_state.reliability_result = reliability_result
            st.session_state.reliability_inputs = {
                "Queue Length": int(reliability_queue),
                "Available Counters": int(reliability_counters),
                "Average Service Time": float(reliability_service),
                "Hour": int(reliability_hour),
                "Day": reliability_day,
            }
        except Exception as exc:
            st.error(f"Reliability analysis could not be completed: {exc}")
            st.session_state.pop("reliability_result", None)
            st.session_state.pop("reliability_inputs", None)

    if "reliability_result" in st.session_state:
        reliability_result = st.session_state.reliability_result
        reliability_inputs = st.session_state.reliability_inputs

        st.divider()
        st.markdown("### Analysis Results")
        st.caption(
            "Input scenario: "
            f"{reliability_inputs['Queue Length']} people, "
            f"{reliability_inputs['Available Counters']} counters, "
            f"{reliability_inputs['Average Service Time']:.1f} min service time, "
            f"{reliability_inputs['Hour']}:00, {reliability_inputs['Day']}"
        )

        primary_col, average_col, range_col, spread_col = st.columns(4)
        primary_col.metric(
            "Random Forest Estimate",
            f"{reliability_result['random_forest_prediction']:.2f} min",
            help="This remains the production prediction model used by the main AI Prediction page.",
        )
        average_col.metric(
            "Average of Three Models",
            f"{reliability_result['average_prediction']:.2f} min",
        )
        range_col.metric(
            "Model Disagreement Range",
            f"{reliability_result['prediction_range']:.2f} min",
            help="Highest model estimate minus lowest model estimate.",
        )
        spread_col.metric(
            "Model Standard Deviation",
            f"{reliability_result['prediction_std']:.2f} min",
            help="Population standard deviation across the three model estimates.",
        )

        predictions_frame = pd.DataFrame(
            {
                "Model": list(reliability_result["model_predictions"].keys()),
                "Estimated Waiting Time (minutes)": list(
                    reliability_result["model_predictions"].values()
                ),
            }
        )

        st.markdown("#### Model-by-Model Comparison")
        st.bar_chart(
            predictions_frame.set_index("Model"),
            y="Estimated Waiting Time (minutes)",
        )
        st.dataframe(
            predictions_frame.round(2),
            use_container_width=True,
            hide_index=True,
        )

        if reliability_result["relative_spread_pct"] is not None:
            st.metric(
                "Relative Model Spread",
                f"{reliability_result['relative_spread_pct']:.1f}%",
                help="Prediction range divided by the average model estimate. Descriptive only.",
            )

        st.markdown("#### Interpretation")
        st.write(
            f"The three models produced estimates between "
            f"**{reliability_result['minimum_prediction']:.2f}** and "
            f"**{reliability_result['maximum_prediction']:.2f} minutes**. "
            f"Their total spread is **{reliability_result['prediction_range']:.2f} minutes**."
        )
        st.caption(reliability_result["interpretation"])
        st.warning(
            "QueueWise AI is trained on a simulated dataset. These estimates "
            "and their disagreement have not been validated against real-world "
            "queue observations. This analysis does not replace operational judgment."
        )

        st.caption(
            "This analysis does not save another prediction to SQLite. "
            "It is a separate diagnostic comparison of the three saved models."
        )


# ==================================================
# 12. INTERACTIVE QUEUE SCENARIO SIMULATOR
# ==================================================

elif page == "Scenario Simulator":

    st.markdown(
        """
        <div class="hero">
            <h1>🧪 Interactive Queue Scenario Simulator</h1>
            <p>
                Compare alternative queue conditions and explore
                how operational changes affect estimated waiting time.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "This tool uses the existing trained Random Forest model. "
        "Scenario results are estimates based on simulated training data "
        "and are not saved to prediction history."
    )

    if model is None:

        st.error(
            "The Random Forest model could not be loaded. "
            "Check the models folder."
        )

    else:

        st.markdown("### Shared Time Conditions")
        time_col1, time_col2 = st.columns(2)

        with time_col1:
            scenario_hour = st.slider(
                "Hour of Day",
                min_value=8,
                max_value=20,
                value=12,
                key="scenario_hour",
            )

        with time_col2:
            scenario_day = st.selectbox(
                "Day of Week",
                [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday",
                ],
                key="scenario_day",
            )

        day_number = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ].index(scenario_day)

        st.divider()
        st.markdown("### Configure Your Scenarios")
        st.caption(
            "Adjust the queue size, available counters, and average "
            "service duration independently for each scenario."
        )

        scenario_values = []

        scenario_columns = st.columns(3)

        scenario_defaults = [
            {"queue": 30, "counters": 2, "service": 5.0},
            {"queue": 30, "counters": 4, "service": 5.0},
            {"queue": 15, "counters": 2, "service": 5.0},
        ]

        scenario_names = ["Scenario A", "Scenario B", "Scenario C"]

        with st.form("scenario_comparison_form"):

            scenario_columns = st.columns(3)

            for index, scenario_name in enumerate(scenario_names):

                defaults = scenario_defaults[index]

                with scenario_columns[index]:

                    st.markdown(f"#### {scenario_name}")

                    queue_value = st.number_input(
                        "People Waiting",
                        min_value=1,
                        max_value=50,
                        value=defaults["queue"],
                        step=1,
                        key=f"scenario_queue_{index}",
                    )

                    counter_value = st.number_input(
                        "Available Counters",
                        min_value=1,
                        max_value=5,
                        value=defaults["counters"],
                        step=1,
                        key=f"scenario_counters_{index}",
                    )

                    service_value = st.number_input(
                        "Average Service Time (minutes)",
                        min_value=2.0,
                        max_value=10.0,
                        value=defaults["service"],
                        step=0.5,
                        key=f"scenario_service_{index}",
                    )

                    scenario_values.append({
                        "Scenario": scenario_name,
                        "Queue Length": int(queue_value),
                        "Available Counters": int(counter_value),
                        "Average Service Time": float(service_value),
                    })

            compare_clicked = st.form_submit_button(
                "🔍 Compare Scenarios",
                use_container_width=True,
            )

        if compare_clicked:

            prediction_rows = []

            for scenario in scenario_values:

                estimated_wait = predict_waiting_time(
                    model=model,
                    queue_length=scenario["Queue Length"],
                    available_counters=scenario["Available Counters"],
                    avg_service_time=scenario["Average Service Time"],
                    hour=scenario_hour,
                    day_of_week=day_number,
                )

                prediction_rows.append({
                    **scenario,
                    "Estimated Waiting Time (minutes)": estimated_wait,
                })

            scenario_results = pd.DataFrame(prediction_rows)

            st.session_state.scenario_results = scenario_results
            st.session_state.scenario_context = {
                "hour": scenario_hour,
                "day": scenario_day,
            }

        if "scenario_results" in st.session_state:

            scenario_results = st.session_state.scenario_results
            scenario_context = st.session_state.scenario_context

            st.divider()
            st.markdown("### Comparison Results")

            st.caption(
                f"Shared time conditions: "
                f"{scenario_context['day']} at "
                f"{scenario_context['hour']}:00"
            )

            best_index = scenario_results[
                "Estimated Waiting Time (minutes)"
            ].idxmin()

            best_scenario = scenario_results.loc[best_index]
            best_wait = best_scenario[
                "Estimated Waiting Time (minutes)"
            ]

            metric_columns = st.columns(3)

            for index, (_, result_row) in enumerate(
                scenario_results.iterrows()
            ):

                with metric_columns[index]:

                    st.metric(
                        result_row["Scenario"],
                        f"{result_row['Estimated Waiting Time (minutes)']:.2f} min",
                        help=(
                            f"{result_row['Queue Length']} people, "
                            f"{result_row['Available Counters']} counters, "
                            f"{result_row['Average Service Time']:.1f} min "
                            f"average service time"
                        ),
                    )

            st.success(
                f"{best_scenario['Scenario']} has the shortest estimated "
                f"waiting time: **{best_wait:.2f} minutes**."
            )

            st.markdown("#### Estimated Waiting-Time Chart")

            chart_data = scenario_results.set_index("Scenario")[
                ["Estimated Waiting Time (minutes)"]
            ]

            st.bar_chart(chart_data)

            st.markdown("#### Detailed Scenario Comparison")

            display_results = scenario_results.copy()
            display_results[
                "Estimated Waiting Time (minutes)"
            ] = display_results[
                "Estimated Waiting Time (minutes)"
            ].round(2)

            display_results["Difference from A (minutes)"] = (
                display_results["Estimated Waiting Time (minutes)"]
                - display_results.loc[0, "Estimated Waiting Time (minutes)"]
            ).round(2)

            st.dataframe(
                display_results,
                use_container_width=True,
                hide_index=True,
            )

            baseline_wait = scenario_results.loc[
                0, "Estimated Waiting Time (minutes)"
            ]

            st.markdown("#### What Changed Compared with Scenario A?")

            for _, result_row in scenario_results.iterrows():

                if result_row["Scenario"] == "Scenario A":
                    continue

                difference = (
                    result_row["Estimated Waiting Time (minutes)"]
                    - baseline_wait
                )

                if difference < -0.01:
                    st.write(
                        f"**{result_row['Scenario']}** is estimated to "
                        f"reduce waiting time by **{abs(difference):.2f} "
                        f"minutes** compared with Scenario A."
                    )

                elif difference > 0.01:
                    st.write(
                        f"**{result_row['Scenario']}** is estimated to "
                        f"increase waiting time by **{difference:.2f} "
                        f"minutes** compared with Scenario A."
                    )

                else:
                    st.write(
                        f"**{result_row['Scenario']}** has approximately "
                        f"the same estimated waiting time as Scenario A."
                    )

            st.caption(
                "Interpretation: these are model-generated comparisons, "
                "not guaranteed outcomes. The model was trained on a "
                "simulated dataset, so validate it with real queue data "
                "before using it for operational decisions."
            )



# ==================================================
# 13. PROFESSIONAL PDF REPORTS PAGE
# ==================================================

elif page == "PDF Reports":

    st.markdown(
        """
        <div class="hero">
            <h1>📄 Professional PDF Reports</h1>
            <p>
                Generate a downloadable project report containing
                model performance, explainability, prediction analytics
                and available scenario comparison results.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Report contents")
    report_col1, report_col2 = st.columns(2)

    with report_col1:
        st.markdown(
            """
            - Executive summary and system overview
            - Model performance comparison
            - Random Forest feature importance
            - Prediction history analytics
            """
        )

    with report_col2:
        st.markdown(
            """
            - Recent saved predictions
            - Scenario Simulator comparison (if available)
            - Technical limitations
            - Future development scope
            """
        )

    st.divider()

    st.markdown("### Report data preview")

    preview_a, preview_b, preview_c = st.columns(3)

    with preview_a:
        metric_card(
            "Saved Predictions",
            f"{len(history):,}",
            "Records currently in SQLite",
        )

    with preview_b:
        metric_card(
            "Model",
            "Random Forest",
            "Selected regression model",
        )

    with preview_c:
        metric_card(
            "Scenario Results",
            "Available" if "scenario_results" in st.session_state else "Not yet run",
            "Current dashboard session",
        )

    st.info(
        "The PDF is generated from the current database and dashboard "
        "session. Scenario results are included only if you have run the "
        "Scenario Simulator in this session."
    )

    try:
        pdf_bytes = create_pdf_report(
            history=history,
            feature_importance=feature_importance,
            dataset=dataset,
            scenario_results=st.session_state.get("scenario_results"),
            scenario_context=st.session_state.get("scenario_context"),
        )

        st.success("Your PDF report is ready.")

        st.download_button(
            label="⬇️ Download QueueWise AI PDF Report",
            data=pdf_bytes,
            file_name="QueueWise_AI_Project_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        st.caption(
            f"Report size: {len(pdf_bytes) / 1024:.1f} KB | "
            f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}"
        )

    except ImportError:
        st.error(
            "The PDF library is not installed in this environment."
        )
        st.code("pip install reportlab", language="bash")
        st.caption(
            "After installation, restart Streamlit and return to this page."
        )

    except Exception as error:
        st.error(f"Could not generate the PDF report: {error}")
        st.caption(
            "Your existing dashboard pages and saved prediction data "
            "are not changed by this report-generation error."
        )


# ==================================================
# 13. QUEUE INTELLIGENCE PAGE
# ==================================================

elif page == "Queue Intelligence":

    st.markdown(
        """
        <div class="hero">
            <h1>🧠 Advanced Queue Intelligence</h1>
            <p>
                Monitor queue conditions, identify busy periods
                and explore operational recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history.empty:

        st.info(
            "There are no saved predictions yet. "
            "Create predictions first to activate queue intelligence."
        )

    else:

        latest = history.sort_values(
            "timestamp"
        ).iloc[-1]

        latest_wait = float(
            latest["predicted_waiting_time"]
        )

        category, emoji = classify_queue(latest_wait)

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            metric_card(
                "Latest Queue Status",
                f"{emoji} {category}",
                "Latest saved prediction",
            )

        with col2:

            metric_card(
                "Estimated Waiting Time",
                f"{latest_wait:.2f} min",
                "Latest saved prediction",
            )

        with col3:

            metric_card(
                "People Waiting",
                f"{int(latest['queue_length'])}",
                "Latest prediction input",
            )

        with col4:

            metric_card(
                "Available Counters",
                f"{int(latest['available_counters'])}",
                "Latest prediction input",
            )

        st.divider()

        section_header(
            "Queue Health Monitoring",
            "Queue categories use configurable prototype thresholds.",
        )

        health_counts = history[
            "predicted_waiting_time"
        ].apply(
            lambda x: classify_queue(x)[0]
        ).value_counts()

        health_order = [
            "Low",
            "Moderate",
            "High",
            "Critical",
        ]

        health_data = pd.DataFrame({
            "Queue Condition": health_order,
            "Number of Predictions": [
                int(health_counts.get(name, 0))
                for name in health_order
            ],
        }).set_index("Queue Condition")

        st.bar_chart(health_data)

        st.divider()

        section_header(
            "Latest Operational Recommendations",
            "Rule-based suggestions based on the latest saved prediction.",
        )

        recommendations = generate_recommendations(
            int(latest["queue_length"]),
            int(latest["available_counters"]),
            float(latest["avg_service_time"]),
            latest_wait,
        )

        for recommendation in recommendations:

            st.markdown(
                f"""
                <div class="recommendation">
                    💡 {recommendation}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        section_header(
            "Peak-Hour Analysis",
            "Uses the hour values recorded with saved predictions.",
        )

        hourly = (
            history.groupby("hour")[
                "predicted_waiting_time"
            ]
            .agg(["mean", "count"])
            .reset_index()
            .sort_values("hour")
        )

        if not hourly.empty:

            hourly_chart = hourly.set_index("hour")[
                ["mean"]
            ].rename(
                columns={
                    "mean": "Average Predicted Waiting Time"
                }
            )

            st.bar_chart(hourly_chart)

            busiest = hourly.loc[
                hourly["mean"].idxmax()
            ]

            st.info(
                f"Among the hours represented in your saved records, "
                f"{int(busiest['hour']):02d}:00 has the highest "
                f"average predicted waiting time "
                f"({busiest['mean']:.2f} minutes)."
            )

            st.caption(
                "This identifies the busiest hour in the saved "
                "prediction sample, not necessarily the actual "
                "busiest hour of a real facility."
            )

        st.divider()

        section_header(
            "Prediction Insights",
            "Explore relationships between model inputs and predictions.",
        )

        left, right = st.columns(2)

        with left:

            st.markdown("#### Queue Length vs Waiting Time")

            st.scatter_chart(
                history,
                x="queue_length",
                y="predicted_waiting_time",
            )

        with right:

            st.markdown("#### Counters vs Waiting Time")

            st.scatter_chart(
                history,
                x="available_counters",
                y="predicted_waiting_time",
            )

        st.markdown("#### Service Time vs Waiting Time")

        st.scatter_chart(
            history,
            x="avg_service_time",
            y="predicted_waiting_time",
        )

        st.caption(
            "These charts show associations in saved predictions. "
            "They do not establish real-world causation."
        )


# ==================================================
# 13. AI EXPLAINABILITY PAGE
# ==================================================

elif page == "AI Explainability":

    st.markdown(
        """
        <div class="hero">
            <h1>🧠 AI Explainability Center</h1>
            <p>
                Understand how the Random Forest model uses
                different input features when estimating queue
                waiting times.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model is None:

        st.error(
            "The trained model could not be loaded."
        )

    elif feature_importance is None:

        st.error(
            "Feature importance is unavailable for this model, "
            "or its feature count does not match the expected inputs."
        )

    else:

        st.markdown("### How does the AI make its predictions?")

        st.write(
            """
            QueueWise AI uses a Random Forest Regression model.
            A Random Forest combines the predictions of multiple
            decision trees to estimate waiting time.

            During training, the model learns how different input
            features help reduce prediction error. Its built-in
            feature importance values summarize the relative
            contribution of each feature across the forest.
            """
        )

        st.divider()

        # Most important feature

        top_feature = feature_importance.iloc[0]

        col1, col2, col3 = st.columns(3)

        with col1:

            metric_card(
                "Most Important Feature",
                top_feature["Feature Name"],
                "Highest relative importance",
            )

        with col2:

            metric_card(
                "Importance Score",
                f"{top_feature['Importance (%)']:.2f}%",
                "Relative model importance",
            )

        with col3:

            metric_card(
                "Total Features",
                str(len(feature_importance)),
                "Inputs used by the model",
            )

        st.divider()

        section_header(
            "Feature Importance Ranking",
            "A higher score means the feature contributed more "
            "to the model's tree-based splitting decisions.",
        )

        importance_chart = feature_importance[
            ["Feature Name", "Importance (%)"]
        ].set_index("Feature Name").sort_values(
            "Importance (%)"
        )

        st.bar_chart(importance_chart)

        st.divider()

        section_header(
            "Detailed Feature Importance",
            "The importance values are normalized by the model.",
        )

        display_importance = feature_importance[
            ["Feature Name", "Importance (%)"]
        ].copy()

        display_importance["Importance (%)"] = (
            display_importance["Importance (%)"].round(2)
        )

        display_importance.index = range(
            1,
            len(display_importance) + 1,
        )

        display_importance.index.name = "Rank"

        st.dataframe(
            display_importance,
            use_container_width=True,
        )

        st.divider()

        section_header("Understanding Each Feature")

        explanations = {
            "queue_length": (
                "Represents the number of people waiting "
                "in the queue."
            ),
            "available_counters": (
                "Represents the number of service counters "
                "available to serve people."
            ),
            "avg_service_time": (
                "Represents the average time required to "
                "serve one person."
            ),
            "hour": (
                "Represents the hour of the day when the "
                "queue information is entered."
            ),
            "day_of_week": (
                "Represents the weekday encoded as a number "
                "from 0 to 6."
            ),
        }

        for _, row in feature_importance.iterrows():

            feature = row["Feature"]

            importance_percent = row["Importance (%)"]

            with st.expander(
                f"{row['Feature Name']} — "
                f"{importance_percent:.2f}% importance"
            ):

                st.write(explanations[feature])

                st.progress(
                    float(row["Importance"])
                )

                st.caption(
                    f"Relative importance score: "
                    f"{importance_percent:.2f}%"
                )

        st.divider()

        section_header(
            "Feature Importance Interpretation"
        )

        st.markdown(
            """
            **How should we interpret these scores?**

            - A higher feature importance score means the
              Random Forest relied more heavily on that feature
              when making its tree-based decisions.

            - A lower score means that the feature contributed
              less to the model's overall splitting decisions.

            - The scores are relative to this particular trained
              model and dataset.

            - Feature importance does not tell us whether a
              feature increases or decreases waiting time.

            - Feature importance does not prove that a feature
              causes a change in waiting time.
            """
        )

        st.warning(
            "Dataset limitation: QueueWise AI was trained using "
            "simulated data generated from a predefined mathematical "
            "formula. These importance scores describe the trained "
            "model's behavior on that synthetic dataset. They should "
            "not be interpreted as verified real-world relationships."
        )

        st.divider()

        # Dataset information

        section_header("Training Dataset Information")

        if dataset is not None:

            col1, col2, col3 = st.columns(3)

            with col1:

                metric_card(
                    "Dataset Records",
                    f"{len(dataset):,}",
                    "Available training dataset rows",
                )

            with col2:

                metric_card(
                    "Input Features",
                    str(len(FEATURES)),
                    "Features used by the model",
                )

            with col3:

                missing_values = int(
                    dataset.isnull().sum().sum()
                )

                metric_card(
                    "Missing Values",
                    str(missing_values),
                    "In the available dataset",
                )

        else:

            st.info(
                "The original training CSV was not found. "
                "Model feature importance is still available."
            )

        st.divider()

        st.markdown("### Technical Note")

        st.write(
            """
            This page uses the Random Forest model's native
            `feature_importances_` attribute. It is a global
            model interpretation technique based on the reduction
            in impurity achieved by features across the trees.

            It is computationally efficient, but it can favor
            features with more possible split points and can
            distribute importance across correlated features.
            """
        )

        st.caption(
            "Future enhancement: permutation importance and SHAP "
            "can provide additional model interpretation methods."
        )


# ==================================================
# 13. ANALYTICS AND HISTORY PAGE
# ==================================================

elif page == "Analytics & History":

    st.markdown(
        """
        <div class="hero">
            <h1>📊 Analytics & Prediction History</h1>
            <p>
                Review saved predictions, explore historical trends
                and export your project data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history.empty:

        st.info("No prediction records are available yet.")

    else:

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Total Records",
                len(history),
            )

        with col2:

            st.metric(
                "Average Waiting Time",
                f"{history['predicted_waiting_time'].mean():.2f} min",
            )

        with col3:

            st.metric(
                "Average Queue Length",
                f"{history['queue_length'].mean():.1f}",
            )

        st.divider()

        section_header("Waiting-Time Trend")

        trend = history.sort_values("timestamp")

        st.line_chart(
            trend.set_index("timestamp")[
                "predicted_waiting_time"
            ]
        )

        left, right = st.columns(2)

        with left:

            st.markdown("#### Waiting-Time Distribution")

            st.bar_chart(
                history["predicted_waiting_time"]
                .round()
                .value_counts()
                .sort_index()
            )

        with right:

            st.markdown("#### Queue-Length Distribution")

            st.bar_chart(
                history["queue_length"]
                .value_counts()
                .sort_index()
            )

        st.divider()

        section_header("Complete Prediction Records")

        display_history = history.sort_values(
            "timestamp",
            ascending=False,
        ).copy()

        display_history[
            "predicted_waiting_time"
        ] = display_history[
            "predicted_waiting_time"
        ].round(2)

        st.dataframe(
            display_history,
            use_container_width=True,
            hide_index=True,
        )

        st.divider()

        section_header("Export Your Project Data")

        csv_data = history.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction History (CSV)",
            data=csv_data,
            file_name="queuewise_prediction_history.csv",
            mime="text/csv",
        )

        report = f"""
QUEUEWISE AI
PREDICTION ANALYTICS REPORT
========================================

Report Generated:
{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

PROJECT SUMMARY
----------------------------------------
Total Predictions: {len(history)}

Average Predicted Waiting Time:
{history['predicted_waiting_time'].mean():.2f} minutes

Maximum Predicted Waiting Time:
{history['predicted_waiting_time'].max():.2f} minutes

Minimum Predicted Waiting Time:
{history['predicted_waiting_time'].min():.2f} minutes

Average Queue Length:
{history['queue_length'].mean():.2f}

Average Available Counters:
{history['available_counters'].mean():.2f}

AVERAGE WAITING TIME BY HOUR
----------------------------------------
{history.groupby('hour')['predicted_waiting_time'].mean().round(2).to_string()}

IMPORTANT LIMITATION
----------------------------------------
Predictions are produced by a model trained on simulated data.
This report does not represent verified real-world measurements.

QueueWise AI
"""

        st.download_button(
            label="📄 Download Analytics Report (TXT)",
            data=report,
            file_name="queuewise_analytics_report.txt",
            mime="text/plain",
        )

        st.divider()

        with st.expander("⚠️ Database Management"):

            st.warning(
                "Clearing history permanently deletes saved "
                "prediction records from SQLite. It does not "
                "delete the trained machine-learning model."
            )

            confirm_clear = st.checkbox(
                "I understand that this will delete all prediction records."
            )

            if st.button("Clear Prediction History"):

                if confirm_clear:

                    clear_all_predictions()

                    st.success(
                        "Prediction history cleared successfully."
                    )

                    st.rerun()

                else:

                    st.error(
                        "Please confirm before clearing prediction history."
                    )


# ==================================================
# 15. MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.markdown(
        """
        <div class="hero">
            <h1>📈 Machine Learning Performance</h1>
            <p>
                Evaluate and compare the regression models
                used during QueueWise AI development.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    performance = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest",
        ],
        "MAE": [
            20.48,
            10.23,
            3.87,
        ],
        "RMSE": [
            28.33,
            15.18,
            5.70,
        ],
        "R² Score": [
            0.7034,
            0.9149,
            0.9880,
        ],
    })

    st.markdown("### Model Comparison")

    st.dataframe(
        performance,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### Mean Absolute Error")

        st.bar_chart(
            performance.set_index("Model")["MAE"]
        )

    with col2:

        st.markdown("#### Root Mean Squared Error")

        st.bar_chart(
            performance.set_index("Model")["RMSE"]
        )

    st.markdown("#### R² Score")

    st.bar_chart(
        performance.set_index("Model")["R² Score"]
    )

    st.success(
        "Random Forest is the selected model based on "
        "the recorded evaluation results."
    )

    st.markdown("### Understanding the Metrics")

    st.markdown(
        """
        - **MAE:** Average absolute difference between actual
          and predicted waiting times. Lower is better.

        - **RMSE:** Penalizes larger prediction errors more heavily.
          Lower is better.

        - **R² Score:** Indicates how much variation in the
          target values is explained by the model. Higher is better.
        """
    )

    st.warning(
        "These evaluation results were obtained using a synthetic "
        "dataset generated from a predefined mathematical formula. "
        "The high Random Forest score does not demonstrate equivalent "
        "accuracy in real-world queues."
    )

    if feature_importance is not None:

        st.divider()

        section_header(
            "Model Explainability Preview",
            "See which input feature has the highest relative importance.",
        )

        st.write(
            f"The most important feature is "
            f"**{feature_importance.iloc[0]['Feature Name']}**, "
            f"with a relative importance of "
            f"**{feature_importance.iloc[0]['Importance (%)']:.2f}%**."
        )

        st.info(
            "Visit AI Explainability in the sidebar for the complete "
            "feature ranking and interpretation."
        )



# ==================================================
# 15. SYSTEM ARCHITECTURE & TESTING PAGE
# ==================================================

elif page == "System Architecture & Testing":

    st.markdown(
        """
        <div class="hero">
            <h1>🏗️ System Architecture & Testing</h1>
            <p>
                Explore the QueueWise AI system structure, data flow,
                machine-learning workflow and live technical diagnostics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 1. High-Level System Architecture")
    st.caption(
        "The diagram describes the current prototype implementation. "
        "It does not imply live camera monitoring or external data integration."
    )

    architecture_svg = """
    <div style="width:100%; overflow-x:auto; background:#101a2b; border:1px solid #2b3a52; border-radius:14px; padding:12px;">
    <svg viewBox="0 0 1000 490" role="img" aria-label="QueueWise AI system architecture" style="width:100%; min-width:680px; height:auto;">
      <defs>
        <marker id="qwa" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#8da7ff"/></marker>
      </defs>
      <rect x="350" y="20" width="300" height="62" rx="12" fill="#24385d" stroke="#8da7ff" stroke-width="2"/>
      <text x="500" y="46" fill="#ffffff" text-anchor="middle" font-size="18" font-weight="bold">User / Project Evaluator</text>
      <text x="500" y="66" fill="#dce6ff" text-anchor="middle" font-size="12">Enters queue conditions · views results</text>

      <path d="M500 82 V125" stroke="#8da7ff" stroke-width="2.5" marker-end="url(#qwa)"/>
      <rect x="300" y="130" width="400" height="72" rx="12" fill="#174d59" stroke="#20c9a6" stroke-width="2"/>
      <text x="500" y="158" fill="#ffffff" text-anchor="middle" font-size="18" font-weight="bold">Streamlit Dashboard</text>
      <text x="500" y="180" fill="#d5fff5" text-anchor="middle" font-size="12">Prediction · Scenario · Analytics · Explainability · PDF</text>

      <path d="M400 202 V248 H170 V278" fill="none" stroke="#8da7ff" stroke-width="2.2" marker-end="url(#qwa)"/>
      <path d="M500 202 V278" fill="none" stroke="#8da7ff" stroke-width="2.2" marker-end="url(#qwa)"/>
      <path d="M600 202 V248 H830 V278" fill="none" stroke="#8da7ff" stroke-width="2.2" marker-end="url(#qwa)"/>

      <rect x="35" y="282" width="270" height="88" rx="12" fill="#25334b" stroke="#6c8cff" stroke-width="2"/>
      <text x="170" y="312" fill="#ffffff" text-anchor="middle" font-size="17" font-weight="bold">ML Prediction Layer</text>
      <text x="170" y="336" fill="#dce6ff" text-anchor="middle" font-size="12">Pandas input frame</text>
      <text x="170" y="354" fill="#dce6ff" text-anchor="middle" font-size="12">Random Forest · Joblib model</text>

      <rect x="365" y="282" width="270" height="88" rx="12" fill="#25334b" stroke="#20c9a6" stroke-width="2"/>
      <text x="500" y="312" fill="#ffffff" text-anchor="middle" font-size="17" font-weight="bold">SQLite Database</text>
      <text x="500" y="336" fill="#d5fff5" text-anchor="middle" font-size="12">Saved prediction history</text>
      <text x="500" y="354" fill="#d5fff5" text-anchor="middle" font-size="12">Read · Insert · Clear history</text>

      <rect x="695" y="282" width="270" height="88" rx="12" fill="#25334b" stroke="#d6a85d" stroke-width="2"/>
      <text x="830" y="312" fill="#ffffff" text-anchor="middle" font-size="17" font-weight="bold">Local Project Files</text>
      <text x="830" y="336" fill="#ffe7bd" text-anchor="middle" font-size="12">CSV training dataset</text>
      <text x="830" y="354" fill="#ffe7bd" text-anchor="middle" font-size="12">Saved model · PDF output</text>

      <path d="M170 370 V410 H500" fill="none" stroke="#8da7ff" stroke-width="2"/>
      <path d="M500 370 V410" fill="none" stroke="#8da7ff" stroke-width="2"/>
      <path d="M830 370 V410 H500" fill="none" stroke="#8da7ff" stroke-width="2"/>
      <path d="M500 410 V432" stroke="#8da7ff" stroke-width="2.2" marker-end="url(#qwa)"/>
      <rect x="350" y="436" width="300" height="42" rx="10" fill="#24385d" stroke="#8da7ff" stroke-width="2"/>
      <text x="500" y="462" fill="#ffffff" text-anchor="middle" font-size="15" font-weight="bold">Results, Reports & Insights</text>
    </svg>
    </div>
    """
    st.markdown(architecture_svg, unsafe_allow_html=True)

    st.markdown("### 2. Data Flow Diagram")
    dfd_svg = """
    <div style="width:100%; overflow-x:auto; background:#101a2b; border:1px solid #2b3a52; border-radius:14px; padding:12px;">
    <svg viewBox="0 0 1000 300" role="img" aria-label="QueueWise AI data flow diagram" style="width:100%; min-width:680px; height:auto;">
      <defs><marker id="qwd" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#8da7ff"/></marker></defs>
      <rect x="20" y="95" width="170" height="90" rx="12" fill="#24385d" stroke="#8da7ff" stroke-width="2"/>
      <text x="105" y="130" fill="white" text-anchor="middle" font-size="16" font-weight="bold">Queue Inputs</text>
      <text x="105" y="153" fill="#dce6ff" text-anchor="middle" font-size="12">5 model features</text>
      <path d="M190 140 H285" stroke="#8da7ff" stroke-width="2.5" marker-end="url(#qwd)"/>
      <rect x="290" y="95" width="180" height="90" rx="12" fill="#174d59" stroke="#20c9a6" stroke-width="2"/>
      <text x="380" y="130" fill="white" text-anchor="middle" font-size="16" font-weight="bold">Input Preparation</text>
      <text x="380" y="153" fill="#d5fff5" text-anchor="middle" font-size="12">Order · encode · validate</text>
      <path d="M470 140 H565" stroke="#8da7ff" stroke-width="2.5" marker-end="url(#qwd)"/>
      <rect x="570" y="95" width="170" height="90" rx="12" fill="#25334b" stroke="#6c8cff" stroke-width="2"/>
      <text x="655" y="130" fill="white" text-anchor="middle" font-size="16" font-weight="bold">Random Forest</text>
      <text x="655" y="153" fill="#dce6ff" text-anchor="middle" font-size="12">Regression estimate</text>
      <path d="M740 140 H835" stroke="#8da7ff" stroke-width="2.5" marker-end="url(#qwd)"/>
      <rect x="840" y="95" width="140" height="90" rx="12" fill="#24385d" stroke="#8da7ff" stroke-width="2"/>
      <text x="910" y="130" fill="white" text-anchor="middle" font-size="16" font-weight="bold">Output</text>
      <text x="910" y="153" fill="#dce6ff" text-anchor="middle" font-size="12">Wait estimate</text>
      <path d="M655 185 V235 H380 V190" fill="none" stroke="#20c9a6" stroke-width="2" stroke-dasharray="6 5" marker-end="url(#qwd)"/>
      <text x="515" y="257" fill="#d5fff5" text-anchor="middle" font-size="12">User-initiated prediction is stored in SQLite history</text>
    </svg>
    </div>
    """
    st.markdown(dfd_svg, unsafe_allow_html=True)

    st.markdown("### 3. Machine-Learning Workflow")
    workflow_cols = st.columns(5)
    workflow_steps = [
        ("01", "Dataset", "Simulated queue records"),
        ("02", "Preprocessing", "Feature and target preparation"),
        ("03", "Training", "Train regression models"),
        ("04", "Evaluation", "MAE · RMSE · R²"),
        ("05", "Deployment", "Load Random Forest for inference"),
    ]
    for column, (number, title, detail) in zip(workflow_cols, workflow_steps):
        with column:
            st.markdown(
                f"""
                <div class="info-card" style="min-height:145px;">
                    <div style="font-size:12px;color:{C['accent']};font-weight:800;">STEP {number}</div>
                    <h4>{title}</h4>
                    <div style="font-size:12px;color:{C['muted']};">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "The currently deployed model is loaded from models/random_forest_model.pkl. "
        "The dashboard does not retrain the model when a user makes a prediction."
    )

    st.divider()
    st.markdown("### 4. Live System Diagnostics")
    st.write(
        "These checks inspect the current files, model, dataset, database access "
        "and PDF dependency. They use a temporary in-memory prediction sample "
        "and do not modify saved prediction history."
    )

    diagnostics = run_system_checks()
    passed_count = int((diagnostics["Status"] == "PASS").sum())
    check_count = len(diagnostics)
    failed_count = check_count - passed_count

    diag_a, diag_b, diag_c = st.columns(3)
    with diag_a:
        st.metric("Checks Passed", f"{passed_count}/{check_count}")
    with diag_b:
        st.metric("Needs Attention", failed_count)
    with diag_c:
        st.metric("Saved Predictions", len(history))

    if failed_count == 0:
        st.success("All automated system diagnostics passed.")
    else:
        st.warning(
            "Some diagnostics need attention. Review the table below for "
            "the exact component and recommended action."
        )

    st.dataframe(
        diagnostics,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Status": st.column_config.TextColumn("Status"),
            "Details": st.column_config.TextColumn("Details", width="large"),
        },
    )

    st.divider()
    st.markdown("### 5. Functional Test Plan")
    st.caption(
        "The following are documented manual acceptance tests. "
        "They are not automatically marked as passed because they require "
        "a person to interact with the dashboard."
    )

    manual_tests = pd.DataFrame([
        {
            "Test ID": "MAN-01",
            "Feature": "AI Prediction",
            "Test Action": "Enter valid queue inputs and submit",
            "Expected Result": "A non-negative estimate is displayed and saved to SQLite",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-02",
            "Feature": "Input Validation",
            "Test Action": "Try values outside the allowed input ranges",
            "Expected Result": "Streamlit input controls prevent invalid values",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-03",
            "Feature": "Scenario Simulator",
            "Test Action": "Configure three scenarios and compare",
            "Expected Result": "Three estimates, chart and comparison table appear; no history insert",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-04",
            "Feature": "PDF Reports",
            "Test Action": "Generate and download the report",
            "Expected Result": "A readable PDF is downloaded with current available report data",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-05",
            "Feature": "Theme Switch",
            "Test Action": "Switch between Dark and Light",
            "Expected Result": "Dashboard styling changes and selected theme remains in session",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-06",
            "Feature": "Prediction History",
            "Test Action": "Open Analytics & History",
            "Expected Result": "Saved records and analytics are displayed",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-07",
            "Feature": "CSV Export",
            "Test Action": "Download prediction history",
            "Expected Result": "CSV file contains the saved prediction records",
            "Execution": "Manual test required",
        },
        {
            "Test ID": "MAN-08",
            "Feature": "Database Clear",
            "Test Action": "Confirm and clear history in database management",
            "Expected Result": "All prediction records are removed only after explicit confirmation",
            "Execution": "Manual test required",
        },
    ])
    st.dataframe(manual_tests, use_container_width=True, hide_index=True)

    st.info(
        "Testing note: automated diagnostics verify selected technical "
        "components, while the functional test plan records the expected "
        "behavior of interactive features. Complete the manual tests and "
        "capture screenshots before claiming full system acceptance."
    )

    st.divider()
    st.markdown("### 6. Architecture and Design Notes")
    st.markdown(
        """
        - **Presentation layer:** Streamlit pages, forms, charts and downloads.
        - **Application layer:** Python functions for prediction, classification,
          recommendations, analytics and report generation.
        - **Machine-learning layer:** A serialized Random Forest regression model
          loaded with Joblib and called through Pandas feature frames.
        - **Data layer:** CSV training dataset and SQLite prediction history.
        - **Reporting layer:** ReportLab builds a PDF from available model,
          history and session information.

        **Current boundary:** the application uses simulated training data and
        manually entered queue inputs. It does not currently collect live
        camera feeds, detect people automatically or connect to real service
        counter hardware.
        """
    )


# ==================================================
# 16. ABOUT PROJECT PAGE
# ==================================================

elif page == "About Project":

    st.markdown(
        """
        <div class="hero">
            <h1>ℹ️ About QueueWise AI</h1>
            <p>
                An AI-powered queue waiting-time prediction
                and smart crowd management prototype.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Project Overview")

    st.write(
        """
        QueueWise AI is a machine-learning-based system designed
        to estimate queue waiting times using information about
        queue length, available service counters, average service
        duration and time-related features.

        The system combines predictive modelling, data storage,
        interactive visualization, model explainability and
        rule-based operational insights.
        """
    )

    st.divider()

    st.markdown("### Technology Stack")

    technologies = pd.DataFrame({
        "Technology": [
            "Python",
            "Pandas",
            "NumPy",
            "Scikit-learn",
            "Streamlit",
            "SQLite",
            "Joblib",
        ],
        "Purpose": [
            "Core programming language",
            "Data processing",
            "Numerical operations",
            "Machine learning",
            "Interactive dashboard",
            "Prediction history storage",
            "Model serialization",
        ],
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.markdown("### System Workflow")

    st.markdown(
        """
        1. Collect queue-related input values.
        2. Validate and prepare the input data.
        3. Pass the input to the trained Random Forest model.
        4. Generate the estimated waiting time.
        5. Classify the queue condition using prototype rules.
        6. Generate operational recommendations.
        7. Save prediction information in SQLite.
        8. Analyze prediction history.
        9. Explain the model using feature importance.\n        10. Generate a downloadable PDF project report.
        """
    )

    st.divider()

    st.markdown("### Current Limitations")

    st.markdown(
        """
        - The training dataset is simulated.
        - Predictions have not been validated against
          real-world queue observations.
        - Queue classification uses configurable rules.
        - Feature importance describes model behavior,
          not real-world causation.
        - Peak-hour analysis uses saved prediction inputs,
          not live crowd measurements.
        - Real-time camera-based monitoring is not implemented.
        """
    )

    st.markdown("### Future Scope")

    st.markdown(
        """
        - Integration with real-world queue datasets.
        - Real-time queue monitoring.
        - Live counter availability updates.
        - Advanced model interpretation using SHAP.
        - More advanced forecasting techniques.
        - Deployment for practical service environments.
        """
    )



# ==================================================
# 16. VERSION 8.0 - LIVE QUEUE MONITOR (SIMULATED)
# ==================================================

elif page == "Live Queue Monitor":

    st.markdown(
        """
        <div class="hero">
            <h1>📡 Interactive Queue Monitor</h1>
            <p>Explore changing queue conditions through a controlled simulation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.warning(
        "SIMULATION ONLY — values are generated locally for demonstration. "
        "This page is not connected to cameras, sensors, or a real facility."
    )

    if "monitor_tick" not in st.session_state:
        st.session_state.monitor_tick = 0
    if "monitor_running" not in st.session_state:
        st.session_state.monitor_running = False

    control_a, control_b, control_c = st.columns(3)
    with control_a:
        if st.button("▶ Start Simulation", use_container_width=True):
            st.session_state.monitor_running = True
            st.session_state.monitor_tick += 1
    with control_b:
        if st.button("⏸ Pause Simulation", use_container_width=True):
            st.session_state.monitor_running = False
    with control_c:
        if st.button("↻ Next Simulated Update", use_container_width=True):
            st.session_state.monitor_tick += 1

    if st.session_state.monitor_running:
        st.info("Simulation is marked as running. Select 'Next Simulated Update' to advance one step.")
    else:
        st.caption("Simulation paused. You can still advance it manually.")

    tick = st.session_state.monitor_tick
    simulated_queue = max(1, min(50, 18 + ((tick * 7) % 27) - (tick % 4) * 2))
    simulated_counters = 2 + (tick % 3)
    simulated_service = round(4.0 + (tick % 5) * 0.7, 1)
    simulated_hour = 9 + (tick % 10)
    if model is not None:
        simulated_wait = predict_waiting_time(
            model=model,
            queue_length=simulated_queue,
            available_counters=simulated_counters,
            avg_service_time=simulated_service,
            hour=simulated_hour,
            day_of_week=tick % 7,
        )
        status, status_icon = classify_queue(simulated_wait)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Simulated Queue", f"{simulated_queue} people")
        m2.metric("Available Counters", simulated_counters)
        m3.metric("Estimated Wait", f"{simulated_wait:.2f} min")
        m4.metric("Queue Status", f"{status_icon} {status}")
        st.markdown("### Simulated Operating Conditions")
        st.write(
            f"Step **{tick}** · Hour **{simulated_hour}:00** · "
            f"Average service duration **{simulated_service:.1f} minutes**"
        )
        st.progress(min(1.0, simulated_queue / 50))
        st.caption(
            "The waiting-time estimate comes from the trained Random Forest model. "
            "The changing input values are illustrative and are not real observations."
        )
    else:
        st.error("The trained Random Forest model is unavailable.")


# ==================================================
# 17. VERSION 8.0 - ADVANCED HISTORY EXPLORER
# ==================================================

elif page == "Advanced History Explorer":

    st.markdown(
        """
        <div class="hero">
            <h1>🔎 Advanced History Explorer</h1>
            <p>Search, filter, sort, and export saved prediction records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if history.empty:
        st.info("No saved predictions are available yet. Create predictions on the AI Prediction page.")
    else:
        explorer = history.copy()
        search_text = st.text_input("Search weekday or timestamp", placeholder="e.g. Monday")
        min_wait = float(explorer["predicted_waiting_time"].min())
        max_wait = float(explorer["predicted_waiting_time"].max())
        if max_wait <= min_wait:
            wait_range = (min_wait, max_wait)
            st.caption(f"All saved estimates are {min_wait:.2f} minutes.")
        else:
            wait_range = st.slider(
                "Estimated waiting-time range (minutes)",
                min_value=min_wait,
                max_value=max_wait,
                value=(min_wait, max_wait),
            )
        queue_limit = st.slider(
            "Minimum queue length",
            min_value=int(explorer["queue_length"].min()),
            max_value=int(explorer["queue_length"].max()),
            value=int(explorer["queue_length"].min()),
        )
        explorer = explorer[
            explorer["predicted_waiting_time"].between(wait_range[0], wait_range[1])
            & (explorer["queue_length"] >= queue_limit)
        ]
        if search_text.strip():
            mask = (
                explorer["day_of_week"].astype(str).str.contains(search_text, case=False, na=False)
                | explorer["timestamp"].astype(str).str.contains(search_text, case=False, na=False)
            )
            explorer = explorer[mask]

        sort_choice = st.selectbox(
            "Sort records",
            ["Newest first", "Oldest first", "Longest estimated wait", "Largest queue"],
        )
        sort_map = {
            "Newest first": ("timestamp", False),
            "Oldest first": ("timestamp", True),
            "Longest estimated wait": ("predicted_waiting_time", False),
            "Largest queue": ("queue_length", False),
        }
        sort_column, ascending = sort_map[sort_choice]
        explorer = explorer.sort_values(sort_column, ascending=ascending)

        k1, k2, k3 = st.columns(3)
        k1.metric("Matching Records", len(explorer))
        k2.metric(
            "Average Estimated Wait",
            f"{explorer['predicted_waiting_time'].mean():.2f} min" if not explorer.empty else "—",
        )
        k3.metric(
            "Average Queue",
            f"{explorer['queue_length'].mean():.1f}" if not explorer.empty else "—",
        )
        st.dataframe(explorer.round(2), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Export Filtered Results (CSV)",
            data=explorer.to_csv(index=False).encode("utf-8"),
            file_name="queuewise_filtered_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if explorer.empty:
            st.info("No records match the selected filters. Try widening the range.")


# ==================================================
# 18. VERSION 10.0 - SETTINGS
# ==================================================

elif page == "Settings":

    st.markdown(
        """
        <div class="hero">
            <h1>⚙️ Dashboard Settings</h1>
            <p>Review presentation preferences and project environment information.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Appearance")
    theme_choice = st.radio(
        "Dashboard theme",
        ["Dark", "Light"],
        index=0 if st.session_state.app_theme == "Dark" else 1,
        horizontal=True,
    )
    if theme_choice != st.session_state.app_theme:
        st.session_state.app_theme = theme_choice
        st.rerun()

    st.markdown("### Project Environment")
    setting_a, setting_b, setting_c = st.columns(3)
    setting_a.metric("Dashboard Version", "10.0")
    setting_b.metric("Model Status", "Loaded" if model is not None else "Unavailable")
    setting_c.metric("Saved Records", len(history))
    st.markdown("### Data and Model Scope")
    st.info(
        "QueueWise AI currently uses a Random Forest model trained on a simulated dataset. "
        "The application does not currently receive real-time data from external sensors, "
        "cameras, or service-counter systems."
    )
    if st.button("Refresh Dashboard Data"):
        st.cache_data.clear()
        st.rerun()
    st.caption(
        "Theme selection applies to the current dashboard session. "
        "No account information or external service settings are stored here."
    )



# ==================================================
# 17. FOOTER
# ==================================================

st.markdown(
    """
    <div class="footer">
        QueueWise AI · Intelligent Queue Prediction System · Version 10.0 Professional Edition<br>
        Built with Python, Machine Learning, Streamlit and SQLite
    </div>
    """,
    unsafe_allow_html=True,
)
