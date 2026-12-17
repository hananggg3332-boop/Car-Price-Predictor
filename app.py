"""
Used-Car Price Dashboard (Streamlit)
------------------------------------
Run:  streamlit run app.py
Uses the files made by train.py: price_model.joblib, metrics.json, sample_cars.csv, test_predictions.csv
"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pricing import FEATURES, TARGET

st.set_page_config(page_title="Car Price Predictor", page_icon="🚘", layout="wide")

# ----------------------------------------------------------------------------
# Design tokens (taken from the red / graphite / silver poster look)
# ----------------------------------------------------------------------------
RED, RED_DARK, GRAPHITE, SILVER, MIST = "#C1121F", "#5B0A10", "#25272B", "#8D9197", "#F2F2F0"

CAR_SVG = """
<svg viewBox="0 0 640 220" xmlns="http://www.w3.org/2000/svg" class="car">
  <defs>
    <linearGradient id="body" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#d9dadc"/><stop offset="0.55" stop-color="#9a9da2"/><stop offset="1" stop-color="#6d7075"/>
    </linearGradient>
  </defs>
  <ellipse cx="320" cy="198" rx="290" ry="9" fill="rgba(0,0,0,.18)"/>
  <path d="M22 150 C22 132 44 124 86 118 L176 98 C208 74 258 54 322 52 C386 52 436 64 474 92
           L540 104 C586 110 612 124 616 148 L616 160 L22 160 Z" fill="url(#body)"/>
  <path d="M214 98 C244 74 288 62 326 62 L404 66 C430 74 452 88 462 98 Z" fill="#26282c"/>
  <path d="M232 112 L440 112" stroke="#6b6e73" stroke-width="2"/>
  <path d="M230 120 C260 118 300 122 330 138 L330 150 L230 150 Z" fill="#4a4c50" opacity=".55"/>
  <circle cx="138" cy="160" r="40" fill="#111"/><circle cx="138" cy="160" r="27" fill="#2d2f33"/>
  <circle cx="138" cy="160" r="9" fill="#9a9da2"/><path d="M150 138 A24 24 0 0 1 164 156" stroke="#C1121F" stroke-width="7" fill="none"/>
  <circle cx="500" cy="160" r="40" fill="#111"/><circle cx="500" cy="160" r="27" fill="#2d2f33"/>
  <circle cx="500" cy="160" r="9" fill="#9a9da2"/><path d="M512 138 A24 24 0 0 1 526 156" stroke="#C1121F" stroke-width="7" fill="none"/>
  <path d="M588 118 L612 126 L612 134 L582 128 Z" fill="#f4f4f4"/>
</svg>
"""

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@500;700;800;900&family=Barlow:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stApp {{ font-family: 'Barlow', sans-serif; }}
.stApp {{ background: {MIST}; }}
h1, h2, h3, h4 {{ font-family: 'Montserrat', sans-serif !important; color: {GRAPHITE}; letter-spacing: -.01em; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; max-width: 1280px; }}
[data-testid="stSidebar"] {{ background: #E7E7E4; border-right: 4px solid {RED}; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ font-size: 1rem; }}

.topbar {{ display:flex; justify-content:space-between; font:700 .72rem 'Montserrat'; letter-spacing:.08em;
          color:{GRAPHITE}; margin-bottom:.4rem; }}
.topbar span {{ border-bottom: 2px solid {GRAPHITE}; padding-bottom: 3px; }}
.hero {{ position:relative; height:430px; overflow:hidden; border-radius:4px; background:
         linear-gradient(180deg,#fff 0%, #ececea 100%); }}
.hero .band {{ position:absolute; inset:0; background: linear-gradient(160deg, {RED} 0%, {RED_DARK} 100%);
               clip-path: polygon(34% 0, 56% 0, 86% 100%, 64% 100%); }}
.hero .ghost {{ position:absolute; right:18px; top:6px; bottom:6px; writing-mode: vertical-rl; font:900 9.5rem/1 'Montserrat';
                color: rgba(141,145,151,.35); letter-spacing:-.04em; user-select:none; }}
.hero .copy {{ position:absolute; left:34px; top:52px; max-width: 470px; }}
.hero h1 {{ font:800 2.7rem/1.08 'Montserrat'; margin:0 0 14px 0; color:{GRAPHITE}; }}
.hero p {{ font-size:1.02rem; color:#44464b; margin:0; line-height:1.55; }}
.hero svg.car {{ position:absolute; left:26%; bottom:22px; width:52%; filter: drop-shadow(0 14px 18px rgba(0,0,0,.25)); }}
.spec {{ display:grid; grid-template-columns: repeat(4,1fr); background: linear-gradient(90deg,{RED_DARK},{RED});
         color:#fff; border-radius:0 0 4px 4px; }}
.spec div {{ padding:16px 20px; border-right:1px solid rgba(255,255,255,.28); }}
.spec div:last-child {{ border-right:none; }}
.spec small {{ display:block; font:600 .68rem 'Montserrat'; letter-spacing:.08em; opacity:.8; margin-bottom:4px; }}
.spec b {{ font:800 1.35rem 'Montserrat'; }}

.panel {{ background:#fff; border-left:5px solid {RED}; padding:16px 20px; border-radius:2px;
          box-shadow:0 1px 0 rgba(0,0,0,.06); margin-bottom:12px; }}
.panel h4 {{ margin:0 0 6px 0; font-size:1rem; }}
.panel p {{ margin:0; color:#44464b; }}
.tag {{ display:inline-block; padding:2px 10px; background:{GRAPHITE}; color:#fff; font:700 .72rem 'Montserrat';
        border-radius:2px; margin-right:6px; }}
.tag.red {{ background:{RED}; }}
.bignum {{ font:900 3.4rem/1 'Montserrat'; color:{RED}; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 2px solid #d8d8d5; }}
.stTabs [data-baseweb="tab"] {{ font-family:'Montserrat'; font-weight:700; font-size:.86rem; padding: 10px 18px; }}
.stTabs [aria-selected="true"] {{ color:{RED} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{RED} !important; height:3px; }}
[data-testid="stMetric"] {{ background:#fff; padding:12px 16px; border-top:3px solid {GRAPHITE}; border-radius:2px; }}
[data-testid="stMetricValue"] {{ font-family:'Montserrat'; font-weight:800; }}
.stButton > button, .stFormSubmitButton > button {{ background:{RED}; color:#fff; border:none; border-radius:2px;
        font-family:'Montserrat'; font-weight:700; }}
.stButton > button:hover, .stFormSubmitButton > button:hover {{ background:{RED_DARK}; color:#fff; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)



def style_fig(fig, height=380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Barlow, sans-serif", color=GRAPHITE),
        colorway=[RED, GRAPHITE, SILVER, "#E4572E", "#7A7D82"],
        title_font=dict(family="Montserrat", size=15), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2),
    )
    return fig



@st.cache_resource
def load_model():
    return joblib.load("price_model.joblib")


@st.cache_data
def load_files():
    with open("metrics.json") as f:
        metrics = json.load(f)
    return metrics, pd.read_csv("sample_cars.csv"), pd.read_csv("test_predictions.csv")


metrics, cars, check = load_files()
res = pd.DataFrame(metrics["rows"])
best = res[res["Model"] == metrics["best"]].iloc[0]

st.markdown(f"""
<div class="topbar"><span>CAR PRICE PREDICTOR</span><span>REGRESSION DASHBOARD</span><span>USED-CAR INTELLIGENCE</span></div>
<div class="hero">
  <div class="band"></div>
  <div class="ghost">COST</div>
  <div class="copy">
    <h1>What is this car worth?</h1>
    <p>Models trained on US auction sales estimate the selling price of a used car
    from its age, mileage, condition and model.</p>
  </div>
  {CAR_SVG}
</div>
<div class="spec">
  <div><small>CARS AFTER CLEANING</small><b>{metrics['clean_rows']:,}</b></div>
  <div><small>BEST MODEL</small><b>{best['Model'].replace(' Regressor', '')}</b></div>
  <div><small>TEST R&sup2;</small><b>{best['R2 (Test)']:.3f}</b></div>
  <div><small>AVERAGE ERROR</small><b>${best['MAE']:,.0f}</b></div>
</div>
""", unsafe_allow_html=True)
st.write("")

tab_predict, tab_models, tab_data, tab_about = st.tabs(["Price a car", "Models", "Data", "About"])

with tab_predict:
    f1, f2, f3 = st.columns(3)
    with f1:
        makes = cars["make"].value_counts()
        make = st.selectbox("Make", sorted(makes.index), index=sorted(makes.index).index("toyota"))
        of_make = cars[cars["make"] == make]
        model_name = st.selectbox("Model", of_make["model"].value_counts().index.tolist())
    with f2:
        of_model = of_make[of_make["model"] == model_name]
        trim = st.selectbox("Trim", of_model["trim"].value_counts().index.tolist() or ["unknown"])
        bodies = of_model["body"].value_counts().index.tolist() or ["unknown"]
        body = st.selectbox("Body", bodies)
        transmission = st.selectbox("Transmission", ["automatic", "manual"])
    with f3:
        age = st.slider("Car age (years)", 0, 25, 4)
        odometer = st.number_input("Odometer (miles)", 1_000, 400_000, 50_000, 1_000)
        condition = st.slider("Condition grade", 1.0, 5.0, 3.5, 0.1)
    row = pd.DataFrame([{"car_age": age, "odometer": odometer, "condition": condition * 10, "make": make,
                         "model": model_name, "trim": trim, "body": body, "transmission": transmission}])
    price = float(load_model().predict(row[FEATURES])[0])
    g1, g2 = st.columns([1, 1.3])
    with g1:
        st.markdown(f"""<div class="panel"><h4>Estimated auction price</h4><div class="bignum">${price:,.0f}</div>
<p>Half of the test predictions were within {best['Median % error']:.0f}% of the real price.</p></div>""", unsafe_allow_html=True)
    with g2:
        ages = np.arange(0, 16)
        line = pd.concat([row] * len(ages), ignore_index=True)
        line["car_age"] = ages
        line["odometer"] = (odometer / max(age, 1) * ages).clip(min=1_000)
        fig = go.Figure(go.Scatter(x=ages, y=load_model().predict(line[FEATURES]), mode="lines+markers",
                                   line=dict(color=RED, width=3)))
        fig.update_layout(title="Same car at other ages, with mileage in proportion", xaxis_title="Age (years)", yaxis_title="Price ($)")
        st.plotly_chart(style_fig(fig, 340))

with tab_models:
    shown = res.rename(columns={"MAE": "MAE ($)", "RMSE": "RMSE ($)"})
    st.dataframe(shown.style.format({"MAE ($)": "{:,.0f}", "RMSE ($)": "{:,.0f}", "R2 (Test)": "{:.3f}", "R2 (Train)": "{:.3f}",
                                     "R2 (CV)": "{:.3f}", "Median % error": "{:.1f}"}), hide_index=True)
    st.caption("The best model was chosen on cross-validation. KNN scores 1.0 on its training cars because each car "
               "finds itself, so compare the CV and Test columns.")
    m1, m2 = st.columns(2)
    with m1:
        fig = px.scatter(check, x="actual", y="predicted", opacity=.45, title="Actual and predicted price, 2,000 test cars ($)")
        fig.update_traces(marker=dict(color=RED, size=5))
        fig.add_trace(go.Scatter(x=[0, 60000], y=[0, 60000], mode="lines", line=dict(color=GRAPHITE, dash="dash"), showlegend=False))
        fig.update_xaxes(range=[0, 60000])
        fig.update_yaxes(range=[0, 60000])
        st.plotly_chart(style_fig(fig))
    with m2:
        imp = pd.Series(metrics["importance"]).sort_values()
        fig = px.bar(x=imp.values, y=imp.index, orientation="h", title="What the random forest relies on")
        fig.update_traces(marker_color=GRAPHITE)
        fig.update_layout(xaxis_title="Share of importance", yaxis_title="")
        st.plotly_chart(style_fig(fig))

with tab_data:
    st.caption(f"Charts use a random sample of {len(cars):,} cleaned cars.")
    d1, d2 = st.columns(2)
    with d1:
        fig = px.histogram(cars[cars[TARGET] < 60000], x=TARGET, nbins=50, title="Selling price ($)")
        fig.update_traces(marker_color=RED)
        st.plotly_chart(style_fig(fig))
    with d2:
        med = cars[cars["car_age"] <= 20].groupby("car_age")[TARGET].median().reset_index()
        fig = px.line(med, x="car_age", y=TARGET, markers=True, title="Median price by age ($)")
        fig.update_traces(line_color=GRAPHITE)
        st.plotly_chart(style_fig(fig))

with tab_about:
    st.markdown(f"""
<div class="panel"><h4>Why price and not remaining years</h4><p>The first version predicted remaining years, which came from a
formula over age, mileage and condition. The models saw the same columns, so the near-perfect score only showed they could copy the formula.
The selling price is a recorded value.</p></div>
<div class="panel"><h4>What is left out</h4><p>The auction's own estimate (MMR) is excluded because it would hand the model the answer.</p></div>
<div class="panel"><h4>Limits</h4><p>US auctions, mostly 2014 and 2015. No accident or service history. Do not use it to set a price in Egypt.</p></div>
""", unsafe_allow_html=True)
