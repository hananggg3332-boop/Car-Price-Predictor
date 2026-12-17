"""
Used-Car Price Dashboard (Streamlit)
------------------------------------
Run:  streamlit run app.py
Uses the files made by train.py: price_model.joblib, metrics.json, catalog.json, sales.csv.gz, test_predictions.csv
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pricing import TARGET, for_boosting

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
.hero .copy {{ position:absolute; left:34px; top:52px; max-width: min(470px, 34%); }}
.hero h1 {{ font:800 2.7rem/1.08 'Montserrat'; margin:0 0 14px 0; color:{GRAPHITE}; }}
.hero p {{ font-size:1.02rem; color:#44464b; margin:0; line-height:1.55; }}
.hero svg.car {{ position:absolute; left:26%; bottom:22px; width:52%; filter: drop-shadow(0 14px 18px rgba(0,0,0,.25)); }}
.topbar {{ padding-right: 190px; }}
@media (max-width: 1000px) {{ .hero h1 {{ font-size: 2rem; }} .hero p {{ font-size: .92rem; }} }}
@media (max-width: 760px) {{ .topbar {{ padding-right: 0; }} .hero {{ height: 330px; }} .hero .band, .hero .ghost {{ display: none; }}
 .hero .copy {{ left: 22px; right: 22px; top: 26px; max-width: none; }} .hero svg.car {{ left: 14%; width: 72%; }} }}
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
    saved = joblib.load("price_model.joblib")
    saved["booster"] = lgb.Booster(model_str=saved["booster"])
    return saved


@st.cache_data
def load_files():
    with open("metrics.json") as f, open("catalog.json") as g:
        return json.load(f), json.load(g), pd.read_csv("sales.csv.gz"), pd.read_csv("test_predictions.csv")


def estimate(rows):
    """Price for each row, with the range that held 8 of 10 real prices in the check."""
    m = load_model()
    price = np.exp(m["booster"].predict(for_boosting(rows, m["levels"])))
    low, high = np.array(m["ranges"])[np.digitize(price, m["edges"])].T
    return price, price * low, price * high


def nice(name):
    return name.upper() if len(name) <= 3 else name.title()


metrics, catalog, sales, check = load_files()
res = pd.DataFrame(metrics["rows"])
best = res.iloc[-1]

st.markdown(f"""
<div class="topbar"><span>CAR PRICE PREDICTOR</span><span>{metrics['clean_rows']:,} US AUCTION SALES</span></div>
<div class="hero">
  <div class="band"></div>
  <div class="ghost">COST</div>
  <div class="copy">
    <h1>What is this car worth?</h1>
    <p>Describe a used car to see its likely auction price, the range it usually falls in, and what similar cars really sold for.</p>
  </div>
  {CAR_SVG}
</div>
""", unsafe_allow_html=True)
st.write("")

tab_predict, tab_models, tab_about = st.tabs(["Price a car", "How good is it", "About the project"])

with tab_predict:
    form, result = st.columns([1, 1.25], gap="large")
    with form:
        a, b = st.columns(2)
        makes = sorted(catalog)
        make = a.selectbox("Make", makes, index=makes.index("toyota"), format_func=nice)
        names = sorted(catalog[make], key=lambda n: -catalog[make][n]["n"])
        name = b.selectbox("Model", names, format_func=nice)
        known = catalog[make][name]
        a, b = st.columns(2)
        trim = a.selectbox("Trim", known["trim"] or [None], format_func=lambda t: "Not known" if t is None else t.upper())
        body = b.selectbox("Body", known["body"] or [None], format_func=lambda t: "Not known" if t is None else nice(t))
        key = f"{make}/{name}"
        age = st.slider("Age in years", 0, max(known["max_age"], 1), known["age"], key=f"age {key}")
        odometer = st.number_input("Mileage in miles", 100, 400_000, int(round(known["odometer"], -3)) or 1000, 5_000, key=f"odo {key}")
        condition = st.slider("Condition, from 1 (poor) to 5 (like new)", 1.0, 5.0, 3.5, 0.1)
        gears = known["transmission"] or ["automatic"]
        gear = st.radio("Gearbox", gears, format_func=nice, horizontal=True) if len(gears) > 1 else gears[0]
    row = pd.DataFrame([{"car_age": age, "odometer": odometer, "condition": condition * 10, "make": make, "model": name,
                         "trim": trim, "body": body, "transmission": gear}])
    price, low, high = (float(v[0]) for v in estimate(row))
    same = sales[(sales["make"] == make) & (sales["model"] == name)]
    near = same[(same["car_age"] - age).abs().le(1) & same["odometer"].between(odometer * 0.7, odometer * 1.3)]
    if trim and (near["trim"] == trim).sum() >= 3:
        near = near[near["trim"] == trim]
    with result:
        st.markdown(f"""<div class="panel"><h4>Estimated auction price</h4><div class="bignum">${price:,.0f}</div>
<p>Most likely between <b>${low:,.0f}</b> and <b>${high:,.0f}</b>.</p></div>""", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_vrect(x0=low, x1=high, fillcolor=RED, opacity=.13, line_width=0)
        if len(near):
            fig.add_trace(go.Scatter(x=near[TARGET], y=np.random.RandomState(0).uniform(-.3, .3, len(near)), mode="markers",
                                     marker=dict(color=GRAPHITE, size=9, opacity=.55), hovertemplate="Sold for $%{x:,.0f}<extra></extra>"))
        fig.add_vline(x=price, line_color=RED, line_width=4)
        fig.update_yaxes(visible=False, range=[-.6, .6])
        fig.update_layout(title=f"{len(near)} similar real sales" if len(near) else "No similar sales in the sample", xaxis_title="Price ($)", showlegend=False)
        st.plotly_chart(style_fig(fig, 230), width="stretch", config={"displayModeBar": False})
        st.caption("Each dot is one sale of the same model, about the same age and mileage. The line is the estimate and the shaded part is the range.")

    left, right = st.columns(2, gap="large")
    with left:
        ages = np.arange(0, known["max_age"] + 1)
        line = pd.concat([row] * len(ages), ignore_index=True)
        line["car_age"] = ages
        line["odometer"] = np.maximum(odometer / max(age, 1) * ages, 1_000)
        mid, lo, hi = estimate(line)
        fig = go.Figure([go.Scatter(x=ages, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip"),
                         go.Scatter(x=ages, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(193,18,31,.13)", hoverinfo="skip"),
                         go.Scatter(x=ages, y=mid, mode="lines", line=dict(color=RED, width=4), hovertemplate="%{x} years: $%{y:,.0f}<extra></extra>")])
        fig.add_vline(x=age, line_color=GRAPHITE, line_dash="dash")
        fig.update_layout(title="How it loses value, at the same miles per year", xaxis_title="Age (years)", yaxis_title="Price ($)", showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch", config={"displayModeBar": False})
    with right:
        changes = {"One year older": {"car_age": age + 1}, "10,000 more miles": {"odometer": odometer + 10_000},
                   "Condition one grade lower": {"condition": max(condition - 1, 1) * 10}, "Condition one grade higher": {"condition": min(condition + 1, 5) * 10}}
        moved = {k: float(estimate(row.assign(**v))[0][0]) - price for k, v in changes.items()}
        fig = go.Figure(go.Bar(x=list(moved.values()), y=list(moved), orientation="h", marker_color=[RED if v < 0 else GRAPHITE for v in moved.values()],
                               text=[f"{'+' if v > 0 else '-'}${abs(v):,.0f}" for v in moved.values()], textposition="outside", cliponaxis=False))
        span = max(abs(v) for v in moved.values()) or 1
        fig.update_layout(title="What would change the price")
        fig.update_xaxes(range=[-span * 1.5, span * 1.5], title="Change in dollars")
        st.plotly_chart(style_fig(fig, 340), width="stretch", config={"displayModeBar": False})

with tab_models:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Average miss", f"${best['MAE']:,.0f}")
    k2.metric("Typical miss", f"{best['Median % error']:.1f}%")
    k3.metric("Within 10% of the real price", f"{best['Within 10%']:.0f}%")
    k4.metric("R²", f"{best['R2']:.3f}")
    st.caption(f"Measured on {metrics['test_rows']:,} cars the model never saw. The price range held the real price for {metrics['coverage']:.0f}% of them.")
    table = res.iloc[::-1].rename(columns={"MAE": "Average miss ($)", "RMSE": "RMSE ($)", "Median % error": "Typical miss (%)"})
    st.dataframe(table.style.format({"Trained on": "{:,.0f}", "Average miss ($)": "{:,.0f}", "RMSE ($)": "{:,.0f}", "R2": "{:.3f}", "Typical miss (%)": "{:.1f}", "Within 10%": "{:.0f}%"}),
                 hide_index=True, width="stretch")
    m1, m2 = st.columns(2, gap="large")
    with m1:
        fig = px.scatter(check, x="actual", y="predicted", opacity=.4, title="Real and estimated price, 2,500 test cars")
        fig.update_traces(marker=dict(color=RED, size=5))
        fig.add_trace(go.Scatter(x=[0, 60000], y=[0, 60000], mode="lines", line=dict(color=GRAPHITE, dash="dash"), showlegend=False))
        fig.update_xaxes(range=[0, 60000], title="Real price ($)")
        fig.update_yaxes(range=[0, 60000], title="Estimate ($)")
        st.plotly_chart(style_fig(fig, 420), width="stretch")
    with m2:
        by_make = pd.Series(metrics["by_make"]).sort_values(ascending=False)
        fig = go.Figure(go.Bar(x=by_make.values, y=[nice(m) for m in by_make.index], orientation="h", marker_color=GRAPHITE))
        fig.update_layout(title="Typical miss by make (%)")
        fig.update_yaxes(tickfont_size=10, dtick=1)
        st.plotly_chart(style_fig(fig, 420), width="stretch")

with tab_about:
    st.markdown(f"""
<div class="panel"><h4>Why price and not remaining years</h4><p>The first version predicted remaining years, which came from a formula over age, mileage and
condition. The models saw the same columns, so the near-perfect score only showed they could copy the formula. The selling price is a recorded value.</p></div>
<div class="panel"><h4>How it was trained</h4><p>{metrics['train_rows']:,} cars for training, {metrics['test_rows']:,} for setting the price range and {metrics['test_rows']:,} for the final
test. A car that was sold twice is kept once. The auction's own estimate (MMR) is left out because it would give the model the answer.</p></div>
<div class="panel"><h4>Limits</h4><p>US auction sales, mostly from 2014 and 2015, with no accident or service history. Do not use it to set a price in Egypt.</p></div>
""", unsafe_allow_html=True)
    imp = pd.Series(metrics["importance"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values * 100, y=["Age" if n == "car_age" else "Mileage" if n == "odometer" else nice(n) for n in imp.index], orientation="h", marker_color=RED))
    fig.update_layout(title="What the model relies on (%)")
    st.plotly_chart(style_fig(fig, 340), width="stretch")
    st.caption("Data: Vehicle Sales Data on Kaggle. University team project, Machine Learning, Delta University.")
