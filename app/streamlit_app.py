"""
Screens, Sleep & Students — Streamlit dashboard (Person 4)

Run from the repo root:
    streamlit run app/streamlit_app.py

Expected repo layout (files sit in the repo's main folder):
    AI_SocialMedia_Student_Dataset_clean.csv   from Person 1 (cleaned data, with group columns)
    AI_SocialMedia_Student_Dataset 1.csv       raw data (fallback only)
    models/mental_health_model.joblib          from Person 3 (03_modeling.ipynb)
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# CONFIG — update things here when teammates send their work
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "AI_SocialMedia_Student_Dataset 1.csv"         # fallback only
CLEAN_DATA_PATH = ROOT / "AI_SocialMedia_Student_Dataset_clean.csv"   # Person 1
MODEL_PATH = ROOT / "models" / "mental_health_model.joblib"           # Person 3

TARGET = "Mental_Health_Score"

# Features the model expects, IN ORDER. Must match what Person 3 trained on
# (03_modeling.ipynb: NUM_FEATURES + CAT_FEATURES).
# Number inputs:  column name -> (label, min, max, default, step)   -> slider
# Choice inputs:  column name -> (label, [options], default)        -> dropdown
FEATURES = {
    "Age":                       ("Your age",                      13, 25, 19, 1),
    "Daily_Social_Media_Hours":  ("Social media (hours/day)",      0.0, 14.0, 4.5, 0.25),
    "Daily_AI_Tool_Usage_Hours": ("AI tools (hours/day)",          0.0, 10.0, 2.5, 0.25),
    "Sleep_Hours":               ("Sleep (hours/night)",           2.0, 12.0, 6.5, 0.25),
    "Physical_Activity_Hours":   ("Physical activity (hours/day)", 0.0, 5.0, 1.25, 0.25),
    "Gender":                    ("Gender", ["Female", "Male", "Non-binary"], "Female"),
}


def is_choice(spec):
    """True for a dropdown feature (label, options, default), False for a slider."""
    return len(spec) == 3


def default_of(spec):
    return spec[2] if is_choice(spec) else spec[3]


NUMERIC_FEATURES = [f for f, spec in FEATURES.items() if not is_choice(spec)]
CHOICE_FEATURES = [f for f, spec in FEATURES.items() if is_choice(spec)]

# Person 1's group columns (from "term project part 1.ipynb"), in display order.
SM_GROUP, SLEEP_GROUP = "Social_Media_Group", "Sleep_Category"
SM_GROUP_ORDER = ["Low", "Medium", "High"]               # <3h | 3 to <6h | 6h or more
SM_GROUP_TICKS = ["Low (under 3h)", "Medium (3–6h)", "High (6h+)"]
SLEEP_GROUP_ORDER = ["Under 6h", "6-8h", "Over 8h"]      # <6h | 6–8h inclusive | >8h

# How the Predict tab words a habit change: column -> (sentence for "more", sentence for "less").
# {amt} becomes e.g. "1 hour" or "30 minutes". Only the features listed here are tried as
# "what would raise this score" changes: Age and Gender are model inputs but not habits.
HABIT_PHRASES = {
    "Daily_Social_Media_Hours":  ("Spend {amt} more a day on social media",
                                  "Spend {amt} less a day on social media"),
    "Daily_AI_Tool_Usage_Hours": ("Use AI tools {amt} more a day", "Use AI tools {amt} less a day"),
    "Sleep_Hours":               ("Sleep {amt} more a night", "Sleep {amt} less a night"),
    "Physical_Activity_Hours":   ("Add {amt} of physical activity a day",
                                  "Cut {amt} of physical activity a day"),
}
WHAT_IF_STEP_HOURS = 1.0  # how big a change the Predict tab tries for each habit

# Friendly names for chart axes, hover text and the heatmap.
LABELS = {
    "Age": "Age",
    "Daily_Social_Media_Hours": "Social media (hours/day)",
    "Daily_AI_Tool_Usage_Hours": "AI tools (hours/day)",
    "Sleep_Hours": "Sleep (hours/night)",
    "Physical_Activity_Hours": "Physical activity (hours/day)",
    "Mental_Health_Score": "Mental health score",
    "Physical_Health_Score": "Physical health score",
    SM_GROUP: "Daily social media use",
    SLEEP_GROUP: "Nightly sleep",
}
SHORT_LABELS = {  # for the heatmap, where space is tight
    "Age": "Age",
    "Daily_Social_Media_Hours": "Social media",
    "Daily_AI_Tool_Usage_Hours": "AI tools",
    "Sleep_Hours": "Sleep",
    "Physical_Activity_Hours": "Activity",
    "Mental_Health_Score": "Mental health",
    "Physical_Health_Score": "Physical health",
}

# Chart colours, one set per light/dark mode. "data" is every dot and box,
# "trend" is every trend line. The heatmap runs blue (negative) -> grey (zero) -> red (positive).
# This pair was checked for colour-blind separation and contrast in both modes.
PALETTE = {
    "light": {"data": "#2a78d6", "trend": "#eb6834", "neg": "#2a78d6", "mid": "#f0efec",
              "pos": "#e34948", "text": "#0b0b0b"},
    "dark":  {"data": "#3987e5", "trend": "#d95926", "neg": "#3987e5", "mid": "#383835",
              "pos": "#e66767", "text": "#f0efec"},
}
CHART_HEIGHT = 380

st.set_page_config(page_title="Screens, Sleep & Students", page_icon="📱", layout="wide")


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Use Person 1's clean file if it exists, otherwise the raw CSV."""
    if CLEAN_DATA_PATH.exists():
        df, source = pd.read_csv(CLEAN_DATA_PATH), f"{CLEAN_DATA_PATH.name} (Person 1)"
    else:
        df, source = pd.read_csv(RAW_DATA_PATH), "raw dataset (fallback, not cleaned)"

    # The clean file already has Person 1's group columns. Only the raw fallback needs them
    # rebuilt, using Person 1's exact cut-offs so the app behaves the same either way.
    if SM_GROUP not in df.columns:
        df[SM_GROUP] = pd.cut(df["Daily_Social_Media_Hours"], bins=[-np.inf, 3, 6, np.inf],
                              labels=SM_GROUP_ORDER, right=False)
    if SLEEP_GROUP not in df.columns:
        df[SLEEP_GROUP] = np.select([df["Sleep_Hours"] < 6, df["Sleep_Hours"] <= 8],
                                    SLEEP_GROUP_ORDER[:2], default=SLEEP_GROUP_ORDER[2])
    return df, source


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
def check_model(model):
    """Make sure a loaded model fits the app's FEATURES.

    Returns (column order to feed the model, None) if it's usable,
    or (None, a plain-language problem description) if it isn't.
    """
    expected = list(FEATURES)
    if not hasattr(model, "predict"):
        return None, f"the file holds a {type(model).__name__}, which has no `.predict()` method."

    # Models trained on a pandas table remember their column names.
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        names = [str(n) for n in names]
        missing = [f for f in expected if f not in names]
        extra = [n for n in names if n not in expected]
        if missing or extra:
            parts = []
            if extra:
                parts.append("it expects " + ", ".join(f"`{n}`" for n in extra)
                             + ", which " + ("isn't" if len(extra) == 1 else "aren't") + " in FEATURES")
            if missing:
                parts.append("it doesn't use " + ", ".join(f"`{m}`" for m in missing)
                             + ", which " + ("is" if len(missing) == 1 else "are") + " in FEATURES")
            return None, "; ".join(parts) + "."
        order = names  # same columns: feed them in the order the model was trained on
    else:
        # Trained on a plain array: only the number of columns can be checked.
        count = getattr(model, "n_features_in_", None)
        if count is not None and count != len(expected):
            return None, (f"it was trained on {count} input columns, but FEATURES lists "
                          f"{len(expected)}.")
        order = expected

    # Final check: a test prediction with the slider defaults must work and return one number.
    try:
        test_row = pd.DataFrame([{f: default_of(spec) for f, spec in FEATURES.items()}])[order]
        result = np.asarray(model.predict(test_row), dtype=float).ravel()
        if result.size != 1 or not np.isfinite(result[0]):
            return None, "a test prediction didn't return a single number."
    except Exception as err:  # any model error becomes a warning instead of a crash
        return None, f"a test prediction failed ({type(err).__name__}: {err})."
    return order, None


@st.cache_resource
def load_model(_df):
    """Use Person 3's model if it exists and fits FEATURES, otherwise train a quick placeholder.

    Returns (model, source label, input column order, warning text or None).
    """
    problem = None
    if MODEL_PATH.exists():
        try:
            loaded = joblib.load(MODEL_PATH)
        except Exception as err:
            problem = f"the file couldn't be opened ({type(err).__name__}: {err})."
        else:
            order, problem = check_model(loaded)
            if problem is None:
                return loaded, "Person 3's model", order, None

    # Same preprocessing as Person 3's pipeline, so text columns like Gender work too.
    placeholder = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CHOICE_FEATURES),
        ])),
        ("model", LinearRegression()),
    ]).fit(_df[list(FEATURES)], _df[TARGET])
    warning = None
    if problem:
        warning = (f"**`models/{MODEL_PATH.name}` can't be used:** {problem}\n\n"
                   "The app is using the temporary placeholder model instead. To fix this, either "
                   "update the `FEATURES` block at the top of `app/streamlit_app.py` to match the "
                   "model, or re-save the model trained on the FEATURES columns. Then clear the "
                   "cache (press **C**) or restart the app.")
        return (placeholder, f"placeholder linear regression ({MODEL_PATH.name} rejected)",
                list(FEATURES), warning)
    return placeholder, "placeholder linear regression (temporary)", list(FEATURES), None


df, data_source = load_data()
model, model_source, MODEL_COLUMNS, model_warning = load_model(df)


# ---------------------------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
age_range = st.sidebar.slider("Age", age_min, age_max, (age_min, age_max))
genders = st.sidebar.multiselect("Gender", sorted(df["Gender"].unique()),
                                 default=sorted(df["Gender"].unique()))
edu_order = ["High School", "College", "University"]
education = st.sidebar.multiselect("Education level", edu_order, default=edu_order)

filtered = df[
    df["Age"].between(*age_range)
    & df["Gender"].isin(genders)
    & df["Education_Level"].isin(education)
]

st.sidebar.caption(f"Data: {data_source}")
st.sidebar.caption(f"Model: {model_source}")
if model_warning:
    st.sidebar.warning(f"models/{MODEL_PATH.name} doesn't match the app's features. "
                       "See the Predict my score tab.", icon="⚠️")


# ---------------------------------------------------------------------------
# HEADER + KPIs
# ---------------------------------------------------------------------------
st.title("📱 Screens, Sleep & Students")
st.write("How social media and AI tool use relate to student mental and physical health.")

if filtered.empty:
    st.warning("No students match these filters. Try widening them.")
    st.stop()

# A wrapping row: 4 across on wide screens, 2×2 or stacked on narrow ones.
with st.container(horizontal=True, wrap=True, gap="small"):
    for label, value in [
        ("Students", f"{len(filtered):,}"),
        ("Mental health (0–100)", f"{filtered[TARGET].mean():.1f}"),
        ("Social media (h/day)", f"{filtered['Daily_Social_Media_Hours'].mean():.1f}"),
        ("Sleep (h/night)", f"{filtered['Sleep_Hours'].mean():.1f}"),
    ]:
        st.metric(label, value, border=True, width="stretch")


# ---------------------------------------------------------------------------
# KEY FINDINGS — plain-language takeaways recomputed from the filtered data
# ---------------------------------------------------------------------------
def group_gap(data, group_col, a, b, value_col):
    """Average of value_col in group b minus group a, or None if either group is empty."""
    means = data.groupby(group_col, observed=False)[value_col].mean()
    if pd.isna(means.get(a)) or pd.isna(means.get(b)):
        return None
    return means[b] - means[a]


def trend_slope(data, x, y):
    """Change in y per one-unit increase in x, or None if there isn't enough spread to fit."""
    if len(data) < 2 or data[x].nunique() < 2:
        return None
    return np.polyfit(data[x], data[y], 1)[0]


def more_or_less(value, more="higher", less="lower"):
    return more if value >= 0 else less


def key_findings(data):
    findings = []

    gap = group_gap(data, SM_GROUP, "Low", "High", TARGET)
    if gap is not None:
        findings.append(
            f"**Social media:** students on social media 6 hours or more a day score "
            f"**{abs(gap):.1f} points {more_or_less(gap)}** on mental health than those "
            f"using it under 3 hours."
        )

    gap = group_gap(data, SLEEP_GROUP, "Under 6h", "Over 8h", TARGET)
    if gap is not None:
        findings.append(
            f"**Sleep:** students sleeping more than 8 hours score **{abs(gap):.1f} points "
            f"{more_or_less(gap)}** on mental health than those sleeping under 6 hours."
        )

    slope = trend_slope(data, "Physical_Activity_Hours", "Physical_Health_Score")
    if slope is not None:
        findings.append(
            f"**Exercise:** each extra hour of daily physical activity goes with about "
            f"**{abs(slope):.1f} points {more_or_less(slope)}** physical health."
        )

    slope = trend_slope(data, "Daily_AI_Tool_Usage_Hours", "Sleep_Hours")
    if slope is not None:
        findings.append(
            f"**AI tools:** each extra hour of AI tool use a day goes with about "
            f"**{abs(slope) * 60:.0f} minutes {more_or_less(slope, 'more', 'less')}** sleep."
        )
    return findings


st.subheader("Key findings", anchor=False)
findings = key_findings(filtered)
if findings:
    st.markdown("\n".join(f"- {f}" for f in findings))
else:
    st.write("Not enough students in this selection to draw comparisons.")
st.caption(f"Based on the {len(filtered):,} students in your current filters. "
           "These are associations, not proof of cause.")


# ---------------------------------------------------------------------------
# CHART STYLE — every chart goes through these so they look the same
# ---------------------------------------------------------------------------
def colors():
    """Pick the light or dark chart colours to match the viewer's Streamlit theme."""
    mode = getattr(st.context.theme, "type", None)
    return PALETTE["dark" if mode == "dark" else "light"]


def describe_r(r):
    """Turn a correlation into words, e.g. 'Moderate negative link'."""
    size = abs(r)
    if size < 0.1:
        return "No clear link"
    strength = "Weak" if size < 0.3 else "Moderate" if size < 0.5 else "Strong"
    return f"{strength} {'positive' if r > 0 else 'negative'} link"


def style_fig(fig, title, subtitle, height=CHART_HEIGHT):
    """Shared title, sizing and spacing for every chart."""
    fig.update_layout(
        title=dict(text=title, subtitle=dict(text=subtitle), x=0, xanchor="left"),
        height=height,
        margin=dict(l=8, r=8, t=72, b=8),
        showlegend=False,
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def scatter_with_trend(data, x, y, title):
    """Scatter (sampled for speed) plus a straight trend line fitted on all rows."""
    c = colors()
    sample = data.sample(min(len(data), 2000), random_state=42)
    fig = px.scatter(sample, x=x, y=y, opacity=0.35, labels=LABELS)
    fig.update_traces(marker=dict(color=c["data"], size=6),
                      hovertemplate=f"{LABELS[x]}: %{{x:.1f}}<br>{LABELS[y]}: %{{y:.1f}}<extra></extra>")
    r = data[x].corr(data[y])
    if data[x].nunique() > 1:
        slope, intercept = np.polyfit(data[x], data[y], 1)
        x_start, x_end = data[x].min(), data[x].max()
        # Stop the line where it leaves the range of real scores (e.g. it never goes past 100).
        if slope != 0:
            y_lo, y_hi = data[y].min(), data[y].max()
            x_at_lo, x_at_hi = (y_lo - intercept) / slope, (y_hi - intercept) / slope
            x_start = max(x_start, min(x_at_lo, x_at_hi))
            x_end = min(x_end, max(x_at_lo, x_at_hi))
        xs = np.array([x_start, x_end])  # a straight line only needs its two ends
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend",
                                 line=dict(width=2.5, color=c["trend"]), hoverinfo="skip"))
    subtitle = ("Not enough data" if pd.isna(r)
                else f"{describe_r(r)} (r = {r:.2f}) · dots = students, line = trend")
    return style_fig(fig, title, subtitle)


# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab_charts, tab_corr, tab_predict, tab_data = st.tabs(
    ["📊 Key charts", "🔗 Correlations", "🔮 Predict my score", "📄 Data"]
)

with tab_charts:
    c1, c2 = st.columns(2)
    with c1:
        show(scatter_with_trend(filtered, "Daily_Social_Media_Hours", TARGET,
                                "Social media vs. mental health"))
    with c2:
        fig = px.box(filtered, x=SM_GROUP, y=TARGET, labels=LABELS,
                     category_orders={SM_GROUP: SM_GROUP_ORDER})
        fig.update_traces(marker_color=colors()["data"], line_color=colors()["data"])
        fig.update_xaxes(tickvals=SM_GROUP_ORDER, ticktext=SM_GROUP_TICKS)
        show(style_fig(fig, "Mental health by social media use",
                       "Line in each box = middle student; box = middle half"))

    c3, c4 = st.columns(2)
    with c3:
        show(scatter_with_trend(filtered, "Sleep_Hours", TARGET, "Sleep vs. mental health"))
    with c4:
        show(scatter_with_trend(filtered, "Physical_Activity_Hours", "Physical_Health_Score",
                                "Physical activity vs. physical health"))

    c5, c6 = st.columns(2)
    with c5:
        show(scatter_with_trend(filtered, "Daily_AI_Tool_Usage_Hours", "Sleep_Hours",
                                "AI tool use vs. sleep"))
    with c6:
        show(scatter_with_trend(filtered, "Daily_AI_Tool_Usage_Hours", TARGET,
                                "AI tool use vs. mental health"))

with tab_corr:
    c = colors()
    num_cols = NUMERIC_FEATURES + [TARGET, "Physical_Health_Score"]
    corr = filtered[num_cols].corr().round(2).rename(index=SHORT_LABELS, columns=SHORT_LABELS)
    fig = px.imshow(corr, text_auto=True, zmin=-1, zmax=1, aspect="auto",
                    color_continuous_scale=[[0, c["neg"]], [0.5, c["mid"]], [1, c["pos"]]])
    fig.update_traces(textfont=dict(color=c["text"]),
                      hovertemplate="%{y} & %{x}: r = %{z:.2f}<extra></extra>")
    # No colour bar: every cell shows its number and the subtitle explains the colours,
    # which leaves more room for the grid on phones.
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(tickangle=-30, side="bottom")
    show(style_fig(fig, "How the measures move together",
                   "Red: rise together · Blue: one rises as the other falls · Grey: no link",
                   height=520))
    st.caption("Correlation shows association, not causation.")

def describe_amount(hours):
    """0.5 -> '30 minutes', 1 -> '1 hour', 1.5 -> '1.5 hours'."""
    minutes = round(abs(hours) * 60)
    if minutes < 60:
        return f"{minutes} minutes"
    if minutes == 60:
        return "1 hour"
    return f"{minutes / 60:g} hours"


def best_habit_changes(model, inputs, step=WHAT_IF_STEP_HOURS):
    """Try nudging each habit up and down by `step` hours (staying inside the slider range),
    ask the model for the new score, and return the changes that raise it, biggest first.
    Works with any model that has .predict(), so it keeps working when Person 3's model arrives."""
    candidates = []
    for col in HABIT_PHRASES:
        _label, lo, hi, _default, _step = FEATURES[col]
        for direction in (1, -1):
            new_value = min(hi, max(lo, inputs[col] + direction * step))
            if new_value != inputs[col]:
                candidates.append((col, new_value))
    if not candidates:
        return []

    rows = [inputs] + [{**inputs, col: value} for col, value in candidates]
    scores = model.predict(pd.DataFrame(rows)[MODEL_COLUMNS])
    base = scores[0]

    best = {}  # keep only the better direction for each habit
    for (col, value), score in zip(candidates, scores[1:]):
        gain = score - base
        if gain > 0.05 and (col not in best or gain > best[col]["gain"]):
            best[col] = {"col": col, "new": value, "change": value - inputs[col], "gain": gain}
    return sorted(best.values(), key=lambda c: c["gain"], reverse=True)


def habit_sentence(change):
    col = change["col"]
    more, less = HABIT_PHRASES.get(
        col, (f"Increase {FEATURES[col][0]} by {{amt}}", f"Decrease {FEATURES[col][0]} by {{amt}}"))
    template = more if change["change"] > 0 else less
    return template.format(amt=describe_amount(change["change"]))


with tab_predict:
    st.subheader("Predict a mental health score from daily habits")
    if model_warning:
        st.warning(model_warning, icon="⚠️")
    st.caption(f"Using: {model_source}")

    inputs = {}
    cols = st.columns(2)
    for i, (col, spec) in enumerate(FEATURES.items()):
        if is_choice(spec):
            label, options, default = spec
            inputs[col] = cols[i % 2].selectbox(label, options, index=options.index(default))
        else:
            label, lo, hi, default, step = spec
            inputs[col] = cols[i % 2].slider(label, lo, hi, default, step)

    X = pd.DataFrame([inputs])[MODEL_COLUMNS]
    pred = float(model.predict(X)[0])
    avg = df[TARGET].mean()

    with st.container(horizontal=True, wrap=True, gap="small"):
        st.metric("Predicted mental health score", f"{pred:.1f} / 100",
                  f"{pred - avg:+.1f} vs. average", border=True, width=260)
        st.metric("Dataset average", f"{avg:.1f} / 100", border=True, width=260)

    st.markdown("**What would raise this score most?**")
    changes = best_habit_changes(model, inputs)[:3]
    if changes:
        st.markdown("\n".join(
            f"{i}. {habit_sentence(c)} (to {c['new']:g} h): **+{c['gain']:.1f} points**"
            for i, c in enumerate(changes, start=1)
        ))
    else:
        st.write("None of these habits can be changed in a way that raises the predicted score. "
                 "These settings are already the model's best within the slider ranges.")
    st.caption(f"Each line changes one habit by up to {describe_amount(WHAT_IF_STEP_HOURS)}, "
               "keeps the others as they are, and asks the model for a new score. "
               "It shows what the model links with higher scores, not a guaranteed effect.")
    st.info("This is a demo based on a synthetic dataset, not a health assessment.")

with tab_data:
    st.dataframe(filtered, width="stretch", height=400)
    st.download_button("Download filtered data (CSV)",
                       filtered.to_csv(index=False), "filtered_students.csv", "text/csv")
