import base64
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Road Accident Severity Predictor", page_icon="🚦", layout="wide")


# ----------------------------------------------------------------------------- assets
@st.cache_resource
def load_assets():
    bundle = joblib.load(APP_DIR / "road_accident_model.joblib")
    with open(APP_DIR / "model_options.json") as f:
        opts = json.load(f)
    return bundle, opts


def find_banner():
    """Looks for banner.jpg / banner.png / banner.jpeg / banner.webp next to app.py."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        p = APP_DIR / f"banner.{ext}"
        if p.exists():
            mime = "jpeg" if ext in ("jpg", "jpeg") else ext
            return f"data:image/{mime};base64," + base64.b64encode(p.read_bytes()).decode()
    return None


bundle, opts = load_assets()
cat_opts, num_ranges = opts["categorical"], opts["numeric"]

# ----------------------------------------------------------------------------- styling
st.markdown(
    """
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {
    position: relative; border-radius: 22px; padding: 56px 40px; margin-bottom: 22px;
    background-size: cover; background-position: center; color: #fff; overflow: hidden;
    box-shadow: 0 10px 30px rgba(0,0,0,.25);
}
.hero h1 {margin: 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -.5px; color: #fff;}
.hero p  {margin: 8px 0 0; font-size: 1.1rem; opacity: .92; max-width: 760px; color: #fff;}
.chips span {
    display: inline-block; margin: 16px 8px 0 0; padding: 5px 14px; border-radius: 999px;
    background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35);
    font-size: .85rem; backdrop-filter: blur(4px); color: #fff;
}
.section-title {font-size: 1.05rem; font-weight: 700; margin: 4px 0 10px;}
.result-card {
    border-radius: 20px; padding: 28px 30px; margin: 10px 0 18px; color: #fff;
    box-shadow: 0 8px 24px rgba(0,0,0,.22);
}
.result-card .label {font-size: .85rem; letter-spacing: 1.5px; text-transform: uppercase; opacity: .9;}
.result-card .value {font-size: 2.3rem; font-weight: 800; margin: 2px 0 6px;}
.result-card .note  {font-size: 1rem; opacity: .95;}
.bar-row {margin: 12px 0;}
.bar-head {display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px;}
.bar-bg {background: rgba(128,128,128,.22); border-radius: 999px; height: 14px; overflow: hidden;}
.bar-fill {height: 14px; border-radius: 999px;}
.footer {text-align: center; opacity: .65; font-size: .85rem; margin-top: 28px;}
div.stButton > button {border-radius: 12px; font-weight: 700; padding: .6rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🖼️ Banner image")
    uploaded = st.file_uploader("Upload a banner (optional)", type=["jpg", "jpeg", "png", "webp"])
    st.caption("Or save an image as `banner.jpg` in the app folder.")
    st.divider()
    st.header("ℹ️ About")
    st.write(
        "A machine-learning model (LightGBM) that estimates the severity of a reported road accident "
        "from 24 details known at report time."
    )
    st.caption("Trained on Addis Ababa (Ethiopia) accident data, 2017-2020. Decision support only.")

if uploaded is not None:
    ext = uploaded.name.rsplit(".", 1)[-1].lower()
    mime = "jpeg" if ext in ("jpg", "jpeg") else ext
    banner = f"data:image/{mime};base64," + base64.b64encode(uploaded.getvalue()).decode()
else:
    banner = find_banner()

if banner:
    hero_bg = f"linear-gradient(100deg, rgba(10,20,40,.82), rgba(10,20,40,.35)), url('{banner}')"
else:
    hero_bg = "linear-gradient(120deg, #0f2027 0%, #203a43 45%, #2c5364 100%)"

st.markdown(
    f"""
<div class="hero" style="background-image: {hero_bg};">
  <h1>🚦 Road Accident Severity Predictor</h1>
  <p>Enter the details of a reported accident and get an instant estimate of whether it is
     likely to be a slight, serious or fatal injury accident.</p>
  <div class="chips"><span>🤖 LightGBM model</span><span>📊 24 input factors</span><span>⚡ Instant result</span></div>
</div>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------- presets
TYPICAL = {
    "Day_of_week": "Tuesday", "Age_band_of_driver": "31-50", "Sex_of_driver": "Male",
    "Educational_level": "High school", "Vehicle_driver_relation": "Employee",
    "Driving_experience": "5-10yr", "Type_of_vehicle": "Automobile", "Owner_of_vehicle": "Owner",
    "Service_year_of_vehicle": "2-5yrs", "Defect_of_vehicle": "No defect",
    "Area_accident_occured": "Office areas",
    "Lanes_or_Medians": "Two-way (divided with broken lines road marking)",
    "Road_allignment": "Tangent road with flat terrain", "Types_of_Junction": "Y Shape",
    "Road_surface_type": "Asphalt roads", "Road_surface_conditions": "Dry",
    "Light_conditions": "Daylight", "Weather_conditions": "Normal",
    "Type_of_collision": "Vehicle with vehicle collision", "Number_of_vehicles_involved": 2,
    "Number_of_casualties": 1, "Vehicle_movement": "Going straight",
    "Cause_of_accident": "No distancing", "Hour": 11,
}
RISKY = {
    "Day_of_week": "Saturday", "Age_band_of_driver": "18-30", "Sex_of_driver": "Male",
    "Educational_level": "Junior high school", "Vehicle_driver_relation": "Employee",
    "Driving_experience": "Below 1yr", "Type_of_vehicle": "Lorry (11–40Q)", "Owner_of_vehicle": "Owner",
    "Service_year_of_vehicle": "Above 10yr", "Defect_of_vehicle": "No defect",
    "Area_accident_occured": "Outside rural areas", "Lanes_or_Medians": "Undivided Two way",
    "Road_allignment": "Steep grade downward with mountainous terrain",
    "Types_of_Junction": "No junction", "Road_surface_type": "Earth roads",
    "Road_surface_conditions": "Wet or damp", "Light_conditions": "Darkness - no lighting",
    "Weather_conditions": "Raining", "Type_of_collision": "Rollover",
    "Number_of_vehicles_involved": 1, "Number_of_casualties": 4,
    "Vehicle_movement": "Going straight", "Cause_of_accident": "Overspeed", "Hour": 2,
}
NUM_FEATURES = set(num_ranges)


def safe_value(feature, value):
    """Only keep a preset value if the model's option list contains it."""
    if feature in NUM_FEATURES:
        lo, hi = num_ranges[feature]
        return min(max(int(value), lo), hi)
    return value if value in cat_opts[feature] else cat_opts[feature][0]


def apply_preset(preset):
    for feat in bundle["feature_columns"]:
        st.session_state[f"f_{feat}"] = safe_value(feat, preset[feat])


if "f_Hour" not in st.session_state:
    apply_preset(TYPICAL)

b1, b2, _ = st.columns([1, 1, 3])
b1.button("🌤️ Load typical day case", on_click=apply_preset, args=(TYPICAL,), use_container_width=True)
b2.button("🌙 Load high-risk night case", on_click=apply_preset, args=(RISKY,), use_container_width=True)

# ----------------------------------------------------------------------------- inputs
GROUPS = {
    "👤 Driver": ["Age_band_of_driver", "Sex_of_driver", "Educational_level",
                  "Vehicle_driver_relation", "Driving_experience"],
    "🚗 Vehicle": ["Type_of_vehicle", "Owner_of_vehicle", "Service_year_of_vehicle",
                   "Defect_of_vehicle", "Vehicle_movement"],
    "🛣️ Road & environment": ["Area_accident_occured", "Lanes_or_Medians", "Road_allignment",
                              "Types_of_Junction", "Road_surface_type", "Road_surface_conditions",
                              "Light_conditions", "Weather_conditions"],
    "💥 Accident details": ["Day_of_week", "Hour", "Type_of_collision", "Number_of_vehicles_involved",
                            "Number_of_casualties", "Cause_of_accident"],
}
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NICE = {"Road_allignment": "Road alignment", "Area_accident_occured": "Area of accident",
        "Number_of_vehicles_involved": "Vehicles involved", "Number_of_casualties": "Casualties",
        "Types_of_Junction": "Junction type", "Hour": "Hour of day (0-23)"}

inputs = {}
tabs = st.tabs(list(GROUPS))
for tab, (_, features) in zip(tabs, GROUPS.items()):
    with tab:
        cols = st.columns(2)
        for i, feat in enumerate(features):
            label = NICE.get(feat, feat.replace("_", " "))
            with cols[i % 2]:
                if feat in cat_opts:
                    options = [d for d in DAY_ORDER if d in cat_opts[feat]] if feat == "Day_of_week" else cat_opts[feat]
                    inputs[feat] = st.selectbox(label, options, key=f"f_{feat}")
                else:
                    lo, hi = num_ranges[feat]
                    inputs[feat] = st.slider(label, lo, hi, key=f"f_{feat}")

st.write("")
predict = st.button("🔮 Predict accident severity", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------- result
THEME = {
    "Slight Injury": ("#2e9e5b", "#1f7a45", "🟢", "Lower risk. Standard response is likely enough."),
    "Serious Injury": ("#f08c1a", "#c96a00", "🟠", "Elevated risk. Prepare medical support and traffic control."),
    "Fatal injury": ("#d63b3b", "#a52323", "🔴", "High risk. Treat as an emergency and prioritise rescue response."),
}

if predict:
    row = pd.DataFrame([inputs])[bundle["feature_columns"]]
    proba = bundle["pipeline"].predict_proba(row)[0]
    label = bundle["classes"][int((proba * bundle["class_weights"]).argmax())]
    c1, c2, emoji, note = THEME[label]

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown(
            f"""
<div class="result-card" style="background: linear-gradient(135deg, {c1}, {c2});">
  <div class="label">Predicted severity</div>
  <div class="value">{emoji} {label}</div>
  <div class="note">{note}</div>
</div>""",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown('<div class="section-title">Model probabilities</div>', unsafe_allow_html=True)
        bars = ""
        for cls, p in zip(bundle["classes"], proba):
            color = THEME[cls][0]
            bars += (
                f'<div class="bar-row"><div class="bar-head"><span>{cls}</span><span>{p * 100:.1f}%</span></div>'
                f'<div class="bar-bg"><div class="bar-fill" style="width:{max(p * 100, 1.5):.1f}%; background:{color};"></div></div></div>'
            )
        st.markdown(bars, unsafe_allow_html=True)
    st.caption(
        "The predicted class uses tuned decision weights so that rare Serious/Fatal cases are not ignored; "
        "the bars show the raw model probabilities."
    )

st.markdown(
    '<div class="footer">Decision-support tool, not a certainty. Trained on Addis Ababa (Ethiopia) data.</div>',
    unsafe_allow_html=True,
)
