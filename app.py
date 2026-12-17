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

from lang import is_ar, rtl, rtl_chart, setup, t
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
.block-container {{ padding-top: 3.4rem; max-width: 1280px; }}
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
@media (max-width: 1000px) {{ .hero h1 {{ font-size: 2rem; }} .hero p {{ font-size: .92rem; }} }}
@media (max-width: 760px) {{ .hero {{ height: 330px; }} .hero .band, .hero .ghost {{ display: none; }}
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

AR_FONT = "Alexandria"
# The header and the panels are mirrored for Arabic
setup(AR_FONT, """
.topbar, .hero h1, .hero p, .panel, .bignum { font-family: 'Alexandria', sans-serif; letter-spacing: 0; }
.bignum, .bignum + p b { direction: ltr; unicode-bidi: isolate; }
.bignum { text-align: right; }
.panel { border-left: 0; border-right: 5px solid #C1121F; }
.hero .band, .hero svg.car { transform: scaleX(-1); }
.hero .ghost { right: auto; left: 18px; }
.hero h1 { line-height: 1.35; font-size: 2.3rem; }
.hero p { line-height: 1.8; }
@media (min-width: 761px) { .hero .copy { left: auto; right: 34px; } }
@media (max-width: 1000px) { .hero h1 { font-size: 1.7rem; } }
""", keep=("make", "model ", "trim ", "body ", "gear "))

# Names from the data that have an Arabic word. Car makes and models stay in English.
ARABIC = {"sedan": "سيدان", "suv": "دفع رباعي (SUV)", "hatchback": "هاتشباك", "coupe": "كوبيه", "wagon": "ستيشن", "convertible": "مكشوفة",
          "minivan": "ميني فان", "van": "فان", "automatic": "أوتوماتيك", "manual": "يدوي", "car_age": "عمر السيارة", "odometer": "المسافة المقطوعة",
          "condition": "الحالة", "make": "الماركة", "model": "الموديل", "trim": "الفئة", "body": "شكل السيارة", "transmission": "ناقل الحركة",
          "Median price": "السعر الوسيط", "Linear regression": "الانحدار الخطي", "Random forest": "الغابة العشوائية", "Gradient boosting": "التعزيز المتدرج"}



def style_fig(fig, height=380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Barlow, sans-serif", color=GRAPHITE),
        colorway=[RED, GRAPHITE, SILVER, "#E4572E", "#7A7D82"],
        title_font=dict(family="Montserrat", size=15), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2),
    )
    return rtl_chart(fig, AR_FONT)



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
    if is_ar() and name in ARABIC:
        return ARABIC[name]
    return name.upper() if len(name) <= 3 else name.title()


metrics, catalog, sales, check = load_files()
res = pd.DataFrame(metrics["rows"])
best = res.iloc[-1]

st.markdown(f"""
<div class="topbar"><span>{t("CAR PRICE PREDICTOR", "توقع أسعار السيارات")}</span><span>{t(f"{metrics['clean_rows']:,} US AUCTION SALES", f"{metrics['clean_rows']:,} عملية بيع في مزادات أمريكية")}</span></div>
<div class="hero">
  <div class="band"></div>
  <div class="ghost">COST</div>
  <div class="copy">
    <h1>{t("What is this car worth?", "كم تساوي هذه السيارة؟")}</h1>
    <p>{t("Describe a used car to see its likely auction price, the range it usually falls in, and what similar cars really sold for.", "أدخل مواصفات سيارة مستعملة لترى سعرها المتوقع في المزاد، والمدى المعتاد للسعر، وأسعار بيع سيارات مشابهة.")}</p>
  </div>
  {CAR_SVG}
</div>
""", unsafe_allow_html=True)
st.write("")

tab_predict, tab_models, tab_about = st.tabs([t("Price a car", "سعر سيارة"), t("How good is it", "دقة النموذج"), t("About the project", "عن المشروع")])

with tab_predict:
    form, result = st.columns([1, 1.25], gap="large")
    with form:
        a, b = st.columns(2)
        makes = sorted(catalog)
        make = a.selectbox(t("Make", "الماركة"), makes, index=makes.index("toyota"), format_func=nice, key="make")
        names = sorted(catalog[make], key=lambda n: -catalog[make][n]["n"])
        name = b.selectbox(t("Model", "الموديل"), names, format_func=nice, key=f"model {make}")
        known = catalog[make][name]
        a, b = st.columns(2)
        trim = a.selectbox(t("Trim", "الفئة"), known["trim"] or [None], format_func=lambda v: t("Not known", "غير معروف") if v is None else v.upper(), key=f"trim {make}/{name}")
        body = b.selectbox(t("Body", "شكل السيارة"), known["body"] or [None], format_func=lambda v: t("Not known", "غير معروف") if v is None else nice(v), key=f"body {make}/{name}")
        key = f"{make}/{name}"
        age = st.slider(t("Age in years", "العمر بالسنوات"), 0, max(known["max_age"], 1), known["age"], key=f"age {key}")
        odometer = st.number_input(t("Mileage in miles", "المسافة المقطوعة بالميل"), 100, 400_000, int(round(known["odometer"], -3)) or 1000, 5_000, key=f"odo {key}")
        condition = st.slider(t("Condition, from 1 (poor) to 5 (like new)", "الحالة، من 1 (سيئة) إلى 5 (كالجديدة)"), 1.0, 5.0, 3.5, 0.1, key="condition")
        gears = known["transmission"] or ["automatic"]
        gear = st.radio(t("Gearbox", "ناقل الحركة"), gears, format_func=nice, horizontal=True, key=f"gear {key}") if len(gears) > 1 else gears[0]
    row = pd.DataFrame([{"car_age": age, "odometer": odometer, "condition": condition * 10, "make": make, "model": name,
                         "trim": trim, "body": body, "transmission": gear}])
    price, low, high = (float(v[0]) for v in estimate(row))
    same = sales[(sales["make"] == make) & (sales["model"] == name)]
    near = same[(same["car_age"] - age).abs().le(1) & same["odometer"].between(odometer * 0.7, odometer * 1.3)]
    if trim and (near["trim"] == trim).sum() >= 3:
        near = near[near["trim"] == trim]
    with result:
        st.markdown(f"""<div class="panel"><h4>{t("Estimated auction price", "السعر المتوقع في المزاد")}</h4><div class="bignum">${price:,.0f}</div>
<p>{t("Most likely between", "الأرجح أن يكون بين")} <b>${low:,.0f}</b> {t("and", "و")} <b>${high:,.0f}</b>.</p></div>""", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_vrect(x0=low, x1=high, fillcolor=RED, opacity=.13, line_width=0)
        if len(near):
            fig.add_trace(go.Scatter(x=near[TARGET], y=np.random.RandomState(0).uniform(-.3, .3, len(near)), mode="markers",
                                     marker=dict(color=GRAPHITE, size=9, opacity=.55), hovertemplate=t("Sold for $%{x:,.0f}<extra></extra>", "بيعت بسعر $%{x:,.0f}<extra></extra>")))
        fig.add_vline(x=price, line_color=RED, line_width=4)
        fig.update_yaxes(visible=False, range=[-.6, .6])
        fig.update_layout(title=t(f"{len(near)} similar real sales", f"{len(near)} عملية بيع حقيقية مشابهة") if len(near) else t("No similar sales in the sample", "لا توجد مبيعات مشابهة في العينة"), xaxis_title=t("Price ($)", "السعر ($)"), showlegend=False)
        st.plotly_chart(style_fig(fig, 230), width="stretch", config={"displayModeBar": False})
        st.caption(t("Each dot is one sale of the same model, about the same age and mileage. The line is the estimate and the shaded part is the range.", "كل نقطة عملية بيع لنفس الموديل بعمر ومسافة متقاربين. الخط هو السعر المتوقع، والجزء المظلل هو المدى."))

    left, right = st.columns(2, gap="large")
    with left:
        ages = np.arange(0, known["max_age"] + 1)
        line = pd.concat([row] * len(ages), ignore_index=True)
        line["car_age"] = ages
        line["odometer"] = np.maximum(odometer / max(age, 1) * ages, 1_000)
        mid, lo, hi = estimate(line)
        fig = go.Figure([go.Scatter(x=ages, y=hi, mode="lines", line=dict(width=0), hoverinfo="skip"),
                         go.Scatter(x=ages, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(193,18,31,.13)", hoverinfo="skip"),
                         go.Scatter(x=ages, y=mid, mode="lines", line=dict(color=RED, width=4), hovertemplate=t("%{x} years: $%{y:,.0f}<extra></extra>", "%{x} سنة: $%{y:,.0f}<extra></extra>"))])
        fig.add_vline(x=age, line_color=GRAPHITE, line_dash="dash")
        fig.update_layout(title=t("How it loses value, at the same miles per year", "كيف تفقد قيمتها، بنفس معدل الاستخدام سنويًا"), xaxis_title=t("Age (years)", "العمر (سنة)"), yaxis_title=t("Price ($)", "السعر ($)"), showlegend=False)
        st.plotly_chart(style_fig(fig, 340), width="stretch", config={"displayModeBar": False})
    with right:
        changes = {t("One year older", "أقدم بسنة"): {"car_age": age + 1}, t("10,000 more miles", "10,000 ميل إضافية"): {"odometer": odometer + 10_000},
                   t("Condition one grade lower", "الحالة أقل بدرجة"): {"condition": max(condition - 1, 1) * 10}, t("Condition one grade higher", "الحالة أعلى بدرجة"): {"condition": min(condition + 1, 5) * 10}}
        moved = {k: float(estimate(row.assign(**v))[0][0]) - price for k, v in changes.items()}
        fig = go.Figure(go.Bar(x=list(moved.values()), y=list(moved), orientation="h", marker_color=[RED if v < 0 else GRAPHITE for v in moved.values()],
                               text=[f"{'+' if v > 0 else '-'}${abs(v):,.0f}" for v in moved.values()], textposition="outside", cliponaxis=False))
        span = max(abs(v) for v in moved.values()) or 1
        fig.update_layout(title=t("What would change the price", "ما الذي يغيّر السعر"))
        fig.update_xaxes(range=[-span * 1.5, span * 1.5], title=t("Change in dollars", "التغير بالدولار"))
        st.plotly_chart(style_fig(fig, 340), width="stretch", config={"displayModeBar": False})

with tab_models:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("Average miss", "متوسط الخطأ"), f"${best['MAE']:,.0f}")
    k2.metric(t("Typical miss", "الخطأ المعتاد"), f"{best['Median % error']:.1f}%")
    k3.metric(t("Within 10% of the real price", "ضمن 10% من السعر الحقيقي"), f"{best['Within 10%']:.0f}%")
    k4.metric("R²", f"{best['R2']:.3f}")
    st.caption(t(f"Measured on {metrics['test_rows']:,} cars the model never saw. The price range held the real price for {metrics['coverage']:.0f}% of them.", f"تم القياس على {metrics['test_rows']:,} سيارة لم يرها النموذج من قبل. السعر الحقيقي كان داخل المدى المتوقع في {metrics['coverage']:.0f}% منها."))
    table = res.iloc[::-1].assign(Model=lambda d: d["Model"].map(lambda n: ARABIC.get(n, n) if is_ar() else n))
    heads = {"Model": t("Model", "النموذج"), "Trained on": t("Trained on", "سيارات التدريب"), "MAE": t("Average miss ($)", "متوسط الخطأ ($)"), "RMSE": "RMSE ($)",
             "R2": "R²", "Median % error": t("Typical miss (%)", "الخطأ المعتاد (%)"), "Within 10%": t("Within 10%", "ضمن 10%")}
    heads = {k: rtl(v) for k, v in heads.items()}
    shape = {"Trained on": "{:,.0f}", "MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2": "{:.3f}", "Median % error": "{:.1f}", "Within 10%": "{:.0f}%"}
    st.dataframe(table.rename(columns=heads).style.format({heads[k]: v for k, v in shape.items()}),
                 hide_index=True, width="stretch")
    m1, m2 = st.columns(2, gap="large")
    with m1:
        fig = px.scatter(check, x="actual", y="predicted", opacity=.4, title=t("Real and estimated price, 2,500 test cars", "السعر الحقيقي والمتوقع، 2,500 سيارة اختبار"))
        fig.update_traces(marker=dict(color=RED, size=5))
        fig.add_trace(go.Scatter(x=[0, 60000], y=[0, 60000], mode="lines", line=dict(color=GRAPHITE, dash="dash"), showlegend=False))
        fig.update_xaxes(range=[0, 60000], title=t("Real price ($)", "السعر الحقيقي ($)"))
        fig.update_yaxes(range=[0, 60000], title=t("Estimate ($)", "السعر المتوقع ($)"))
        st.plotly_chart(style_fig(fig, 420), width="stretch")
    with m2:
        by_make = pd.Series(metrics["by_make"]).sort_values(ascending=False)
        fig = go.Figure(go.Bar(x=by_make.values, y=[nice(m) for m in by_make.index], orientation="h", marker_color=GRAPHITE))
        fig.update_layout(title=t("Typical miss by make (%)", "الخطأ المعتاد لكل ماركة (%)"))
        fig.update_yaxes(tickfont_size=10, dtick=1)
        st.plotly_chart(style_fig(fig, 420), width="stretch")

with tab_about:
    st.markdown(t(f"""
<div class="panel"><h4>Why price and not remaining years</h4><p>The first version predicted remaining years, which came from a formula over age, mileage and
condition. The models saw the same columns, so the near-perfect score only showed they could copy the formula. The selling price is a recorded value.</p></div>
<div class="panel"><h4>How it was trained</h4><p>{metrics['train_rows']:,} cars for training, {metrics['test_rows']:,} for setting the price range and {metrics['test_rows']:,} for the final
test. A car that was sold twice is kept once. The auction's own estimate (MMR) is left out because it would give the model the answer.</p></div>
<div class="panel"><h4>Limits</h4><p>US auction sales, mostly from 2014 and 2015, with no accident or service history. Do not use it to set a price in Egypt.</p></div>
""", f"""
<div class="panel"><h4>لماذا السعر وليس العمر المتبقي</h4><p>كانت النسخة الأولى تتوقع العمر المتبقي للسيارة، وهو رقم محسوب بمعادلة من العمر والمسافة والحالة.
وكانت النماذج ترى الأعمدة نفسها، فالنتيجة شبه الكاملة كانت تعني فقط أنها حفظت المعادلة. أما سعر البيع فهو رقم حقيقي مسجل.</p></div>
<div class="panel"><h4>كيف تم التدريب</h4><p>{metrics['train_rows']:,} سيارة للتدريب، و{metrics['test_rows']:,} لتحديد مدى السعر، و{metrics['test_rows']:,} للاختبار النهائي.
السيارة التي بيعت مرتين تُحسب مرة واحدة. واستُبعد تقدير المزاد نفسه (MMR) لأنه يعطي النموذج الإجابة جاهزة.</p></div>
<div class="panel"><h4>حدود النموذج</h4><p>البيانات من مزادات أمريكية، أغلبها في 2014 و2015، ولا تشمل الحوادث أو سجل الصيانة. لا تستخدمه لتحديد سعر سيارة في مصر.</p></div>
"""), unsafe_allow_html=True)
    imp = pd.Series(metrics["importance"]).sort_values()
    fig = go.Figure(go.Bar(x=imp.values * 100, y=[nice(n) if is_ar() else {"car_age": "Age", "odometer": "Mileage"}.get(n, nice(n)) for n in imp.index], orientation="h", marker_color=RED))
    fig.update_layout(title=t("What the model relies on (%)", "على ماذا يعتمد النموذج (%)"))
    st.plotly_chart(style_fig(fig, 340), width="stretch")
    st.caption(t("Data: Vehicle Sales Data on Kaggle. University team project, Machine Learning, Delta University.", "البيانات: Vehicle Sales Data على Kaggle. مشروع جماعي لمادة تعلم الآلة، جامعة الدلتا."))
