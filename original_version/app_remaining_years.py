"""
Car Remaining-Life Dashboard (Streamlit)
----------------------------------------
Run:   streamlit run app.py
Needs: car_prices.csv next to this file (or upload it from the sidebar).
"""
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Car Life Predictor", page_icon="🚘", layout="wide")

# ----------------------------------------------------------------------------
# Design tokens (taken from the red / graphite / silver poster look)
# ----------------------------------------------------------------------------
RED, RED_DARK, GRAPHITE, SILVER, MIST = "#C1121F", "#5B0A10", "#25272B", "#8D9197", "#F2F2F0"
NUM_FEATURES = ["year", "car_age", "odometer", "condition"]
CAT_FEATURES = ["make", "body", "transmission"]
FEATURES = NUM_FEATURES + CAT_FEATURES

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


def show_df(data, **kw):
    """st.dataframe that stretches on both old and new Streamlit versions."""
    try:
        st.dataframe(data, width="stretch", **kw)
    except Exception:
        show_df(data, **kw)


def style_fig(fig, height=380):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=50, b=10),
        font=dict(family="Barlow, sans-serif", color=GRAPHITE),
        colorway=[RED, GRAPHITE, SILVER, "#E4572E", "#7A7D82"],
        title_font=dict(family="Montserrat", size=15), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ----------------------------------------------------------------------------
# Data layer
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading dataset...")
def load_raw(source_key: str, uploaded: bytes | None):
    if uploaded is not None:
        import io
        return pd.read_csv(io.BytesIO(uploaded))
    return pd.read_csv(source_key)


@st.cache_data(show_spinner="Cleaning data and building the target...")
def build_clean(_raw: pd.DataFrame, source_key: str, base: float, w_age: float, w_use: float, w_cond: float):
    df = _raw.copy()
    # sale year: fast regex first, fall back to to_datetime if the format is different
    yr = pd.to_numeric(df["saledate"].astype(str).str.extract(r"\b((?:19|20)\d{2})\b")[0], errors="coerce")
    if yr.isna().mean() > 0.5:
        yr = pd.to_datetime(df["saledate"], errors="coerce", utc=True).dt.year
    df["sale_year"] = yr
    df = df.dropna(subset=["year", "sale_year", "odometer", "condition"]).copy()
    df["car_age"] = (df["sale_year"] - df["year"]).clip(lower=0)
    df = df[(df["odometer"] > 0) & (df["odometer"] < 900000)].copy()
    annual = df["odometer"] / df["car_age"].replace(0, 1)
    df["annual_km"] = annual
    df["remaining_years"] = (base - df["car_age"] * w_age - (annual / 15000.0) * w_use
                             + (df["condition"] - 25.0) * w_cond).clip(lower=0.0, upper=20.0)
    for c in CAT_FEATURES:
        df[c] = df[c].astype(str).str.strip().str.lower().replace({"nan": np.nan})
    return df


def make_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), CAT_FEATURES),
    ])


@st.cache_data(show_spinner="Training models...")
def train_all(_df: pd.DataFrame, key: tuple, sample_n: int, test_size: float, seed: int, k: int,
              n_est: int, depth: int, run_cv: bool, tune: bool):
    sample = _df.sample(n=min(sample_n, len(_df)), random_state=seed).copy()
    X_tr, X_te, y_tr, y_te = train_test_split(sample[FEATURES], sample["remaining_years"],
                                              test_size=test_size, random_state=seed)
    base_models = {
        "Linear Regression": LinearRegression(),
        "KNN Regressor": KNeighborsRegressor(n_neighbors=k),
        "Random Forest (Base)": RandomForestRegressor(n_estimators=n_est, max_depth=depth,
                                                      random_state=seed, n_jobs=-1),
    }
    fitted, rows, preds = {}, [], {}
    for name, reg in base_models.items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", reg)])
        pipe.fit(X_tr, y_tr)
        fitted[name] = pipe
    if tune:
        rf_pipe = Pipeline([("prep", make_preprocessor()),
                            ("model", RandomForestRegressor(random_state=seed, n_jobs=-1))])
        search = RandomizedSearchCV(rf_pipe, {
            "model__n_estimators": [80, 120], "model__max_depth": [8, 12, 16],
            "model__min_samples_split": [2, 5, 10], "model__min_samples_leaf": [1, 2, 4]},
            n_iter=8, cv=3, scoring="r2", random_state=seed, n_jobs=-1)
        search.fit(X_tr, y_tr)
        fitted["Random Forest (Tuned)"] = search.best_estimator_

    for name, pipe in fitted.items():
        p_te, p_tr = pipe.predict(X_te), pipe.predict(X_tr)
        mse = mean_squared_error(y_te, p_te)
        if run_cv and name in base_models:
            cv = cross_val_score(Pipeline([("prep", make_preprocessor()), ("model", base_models[name])]),
                                 X_tr, y_tr, cv=5, scoring="r2", n_jobs=-1).mean()
        elif run_cv:
            cv = float(search.best_score_)
        else:
            cv = np.nan
        rows.append({"Model": name, "MAE": mean_absolute_error(y_te, p_te), "MSE": mse, "RMSE": np.sqrt(mse),
                     "R2 (Test)": r2_score(y_te, p_te), "R2 (Train)": r2_score(y_tr, p_tr), "R2 (CV)": cv})
        preds[name] = p_te
    res = pd.DataFrame(rows)
    res["Train-Test gap"] = res["R2 (Train)"] - res["R2 (Test)"]

    # feature importance of the base forest, grouped by original feature
    rf = fitted["Random Forest (Base)"]
    names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
    grouped = {}
    for n, v in imp.items():
        n = n.split("__", 1)[1]
        grp = next((c for c in CAT_FEATURES if n.startswith(c + "_")), n)
        grouped[grp] = grouped.get(grp, 0) + v
    importance = pd.Series(grouped).sort_values()
    return dict(res=res, fitted=fitted, y_te=y_te.reset_index(drop=True), preds=preds,
                n_train=len(X_tr), n_test=len(X_te), importance=importance, sample=sample)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.sidebar.markdown("## Settings")
uploaded = st.sidebar.file_uploader("Upload car_prices.csv (optional)", type="csv")
path = st.sidebar.text_input("...or file path", "car_prices.csv")

with st.sidebar.form("cfg"):
    st.markdown("### Target formula")
    base = st.slider("Base lifespan (years)", 10.0, 25.0, 18.0, 0.5)
    w_age = st.slider("Penalty per year of age", 0.2, 1.2, 0.7, 0.05)
    w_use = st.slider("Heavy-use penalty", 0.0, 3.0, 1.5, 0.1)
    w_cond = st.slider("Bonus per condition point", 0.0, 0.2, 0.05, 0.01)
    st.markdown("### Sampling & split")
    sample_n = st.select_slider("Sample size", [5000, 10000, 15000, 25000, 40000], value=15000)
    test_size = st.slider("Test share", 0.1, 0.4, 0.2, 0.05)
    seed = st.number_input("Random seed", 0, 9999, 42)
    st.markdown("### Models")
    k = st.slider("KNN neighbours (k)", 1, 25, 7)
    n_est = st.slider("Forest trees", 20, 300, 80, 10)
    depth = st.slider("Forest max depth", 3, 25, 12)
    run_cv = st.checkbox("Run 5-fold cross-validation", True)
    tune = st.checkbox("Include tuned Random Forest", True)
    st.form_submit_button("Apply and retrain")

# ----------------------------------------------------------------------------
# Load + train
# ----------------------------------------------------------------------------
src_key = f"upload:{uploaded.name}:{uploaded.size}" if uploaded else f"{path}:{os.path.getmtime(path) if os.path.exists(path) else 0}"
if not uploaded and not os.path.exists(path):
    st.markdown('<div class="topbar"><span>CAR LIFE PREDICTOR</span><span>DATASET NEEDED</span><span>STREAMLIT</span></div>',
                unsafe_allow_html=True)
    st.error("car_prices.csv was not found. Put it next to app.py or upload it from the sidebar.")
    st.stop()

raw = load_raw(path if not uploaded else "upload", uploaded.getvalue() if uploaded else None)
df = build_clean(raw, src_key, base, w_age, w_use, w_cond)
out = train_all(df, (src_key, base, w_age, w_use, w_cond), int(sample_n), float(test_size), int(seed),
                int(k), int(n_est), int(depth), bool(run_cv), bool(tune))
res = out["res"]
best = res.sort_values("R2 (Test)", ascending=False).iloc[0]

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="topbar"><span>CAR LIFE PREDICTOR</span><span>REGRESSION DASHBOARD</span><span>USED-CAR INTELLIGENCE</span></div>
<div class="hero">
  <div class="band"></div>
  <div class="ghost">LIFE</div>
  <div class="copy">
    <h1>How many years does this car have left?</h1>
    <p>Machine-learning models trained on {len(raw):,} real auction sales estimate the remaining
    service life of a used car from its age, mileage and condition.</p>
  </div>
  {CAR_SVG}
</div>
<div class="spec">
  <div><small>AUCTION SALES</small><b>{len(raw):,}</b></div>
  <div><small>TARGET RANGE</small><b>0 to 20 yrs</b></div>
  <div><small>BEST MODEL</small><b>{best['Model'].replace(' (Base)', '').replace(' (Tuned)', ' tuned')}</b></div>
  <div><small>TEST R&sup2; / MAE</small><b>{best['R2 (Test)']:.4f} / {best['MAE']:.3f} yr</b></div>
</div>
""", unsafe_allow_html=True)
st.write("")

tab_over, tab_data, tab_models, tab_predict = st.tabs(["Project", "Data", "Models", "Try a car"])

# ----------------------------------------------------------------------------
# Tab 1: Project / target
# ----------------------------------------------------------------------------
with tab_over:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown("""
<div class="panel"><h4>The problem</h4><p>Someone buying a used car can compare prices, but nobody tells them how many
years the car will still last. We train models on thousands of past sales so a buyer gets a number instead of a guess.</p></div>
<div class="panel"><h4>The gap in the data</h4><p>The dataset holds specs and prices, but no column for remaining life
(nobody records when each car is scrapped). So we derive the target with an engineering formula and train on it.</p></div>
<div class="panel"><h4>Task type</h4><p><span class="tag red">Regression</span> The target is a continuous number of years.</p></div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("#### Target: `remaining_years`")
        st.latex(rf"\text{{remaining}} = {base:g} - {w_age:g}\cdot age - {w_use:g}\cdot\frac{{annual\ miles}}{{15000}} + {w_cond:g}\cdot(condition - 25)")
        st.caption("Clipped between 0 and 20 years. Change any coefficient in the sidebar and the dashboard retrains.")
        formula_rows = pd.DataFrame({
            "Term": ["Base lifespan", "Age", "Usage intensity", "Condition", "Clip"],
            "Meaning": ["Years a new car is expected to last", "Years lost per year of age",
                        "Penalty when annual mileage exceeds 15,000", "Auction grade 1 to 49, 25 is neutral",
                        "No negative life, no more than 20 years"],
        })
        show_df(formula_rows, hide_index=True)

    st.markdown("#### Worked examples")
    ex = []
    for age, odo, cond in [(3, 45000, 35), (10, 150000, 20), (4, 120000, 25)]:
        use = odo / max(age, 1)
        val = float(np.clip(base - age * w_age - use / 15000 * w_use + (cond - 25) * w_cond, 0, 20))
        ex.append({"Car age": age, "Odometer (mi)": f"{odo:,}", "Condition": cond,
                   "Annual miles": f"{use:,.0f}", "Remaining years": round(val, 2)})
    show_df(pd.DataFrame(ex), hide_index=True)

    st.markdown(f"""
<div class="panel"><h4>Read the scores with care</h4><p>The target is computed from age, mileage and condition, and the models
receive those same columns. A near-perfect R&sup2; therefore shows how well a model <b>approximates the formula</b>, not how well it
predicts real-world failures. The Limitations list in the report covers this, plus the US-auction bias and the missing maintenance history.</p></div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Tab 2: Data
# ----------------------------------------------------------------------------
with tab_data:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Raw rows", f"{len(raw):,}")
    k2.metric("Columns", raw.shape[1])
    k3.metric("After cleaning", f"{len(df):,}", f"-{len(raw) - len(df):,} rows", delta_color="off")
    k4.metric("Training rows", f"{out['n_train']:,}")
    k5.metric("Test rows", f"{out['n_test']:,}")
    st.caption(f"Memory: {raw.memory_usage(deep=True).sum() / 1e6:,.0f} MB raw. Models train on a random sample of "
               f"{min(int(sample_n), len(df)):,} rows ({min(int(sample_n), len(df)) / len(df):.1%} of the cleaned data).")

    st.markdown("#### How the data is classified")
    ROLE = {
        "year": ("Feature", "Model year, drives car age"), "make": ("Feature", "Brand"),
        "body": ("Feature", "Body style"), "transmission": ("Feature", "Automatic or manual"),
        "condition": ("Feature", "Auction condition grade, 1 to 49"), "odometer": ("Feature", "Miles driven"),
        "saledate": ("Used to derive", "Gives sale_year, then car_age"),
        "vin": ("Excluded", "Unique identifier, says nothing about life"),
        "model": ("Excluded", "About a thousand values, too sparse"), "trim": ("Excluded", "About two thousand values, too sparse"),
        "state": ("Excluded", "No engineering link to lifespan"), "color": ("Excluded", "Cosmetic"),
        "interior": ("Excluded", "Cosmetic"), "seller": ("Excluded", "No engineering link to lifespan"),
        "mmr": ("Excluded", "Price-based, leakage risk"), "sellingprice": ("Excluded", "Price-based, leakage risk"),
    }
    rows = []
    for c in raw.columns:
        s = raw[c]
        if c == "vin":
            kind = "Identifier"
        elif c == "saledate":
            kind = "Date-time"
        elif pd.api.types.is_numeric_dtype(s):
            kind = "Numeric (discrete)" if s.nunique() < 60 and c != "condition" else "Numeric (continuous)"
        else:
            kind = "Categorical"
        rows.append({"Column": c, "Storage type": str(s.dtype), "Data class": kind,
                     "Missing %": round(s.isna().mean() * 100, 2), "Unique values": int(s.nunique()),
                     "Role": ROLE.get(c, ("Other", ""))[0], "Why": ROLE.get(c, ("", ""))[1]})
    schema = pd.DataFrame(rows)
    cc1, cc2 = st.columns([1.7, 1])
    with cc1:
        show_df(schema, hide_index=True, height=420,
                     column_config={"Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.2f")})
    with cc2:
        cnt = schema["Data class"].value_counts().reset_index()
        cnt.columns = ["Data class", "Columns"]
        fig = px.pie(cnt, names="Data class", values="Columns", hole=.55, title="Column types",
                     color_discrete_sequence=[RED, GRAPHITE, SILVER, "#E4572E"])
        st.plotly_chart(style_fig(fig, 420))

    st.markdown("#### The target `remaining_years`")
    t1, t2 = st.columns(2)
    with t1:
        fig = px.histogram(df.sample(min(len(df), 60000), random_state=1), x="remaining_years", nbins=40,
                           title="Distribution of the target (years)")
        fig.update_traces(marker_color=RED)
        st.plotly_chart(style_fig(fig))
    with t2:
        s = df.sample(min(len(df), 8000), random_state=1)
        fig = px.scatter(s, x="car_age", y="remaining_years", color="condition", opacity=.55,
                         color_continuous_scale=["#bdbfc3", RED, RED_DARK], title="Target against car age")
        st.plotly_chart(style_fig(fig))
    t3, t4 = st.columns(2)
    with t3:
        top = df["make"].value_counts().head(12).iloc[::-1]
        fig = px.bar(x=top.values, y=top.index, orientation="h", title="Top makes in the cleaned data")
        fig.update_traces(marker_color=GRAPHITE)
        st.plotly_chart(style_fig(fig))
    with t4:
        corr = df[["year", "car_age", "odometer", "condition", "annual_km", "remaining_years"]].corr().round(2)
        fig = px.imshow(corr, text_auto=True, color_continuous_scale=["#2f5d8a", "#f5f5f5", RED], zmin=-1, zmax=1,
                        title="Correlation matrix")
        st.plotly_chart(style_fig(fig))

# ----------------------------------------------------------------------------
# Tab 3: Models
# ----------------------------------------------------------------------------
with tab_models:
    st.markdown(f"""<div class="panel"><h4>Best model on the test set</h4>
<p><span class="tag red">{best['Model']}</span> R&sup2; {best['R2 (Test)']:.4f}, MAE {best['MAE']:.4f} years,
RMSE {best['RMSE']:.4f} years.</p></div>""", unsafe_allow_html=True)

    show = res.copy()
    show_df(
        show.style.format({c: "{:.4f}" for c in show.columns if c != "Model"}, na_rep="n/a")
            .highlight_max(subset=["R2 (Test)"], color="#f6c9cd")
            .highlight_min(subset=["MAE", "MSE", "RMSE"], color="#f6c9cd"),
        hide_index=True)

    m1, m2 = st.columns(2)
    with m1:
        fig = px.bar(res, x="Model", y="R2 (Test)", text=res["R2 (Test)"].map("{:.4f}".format), title="Test R² (higher is better)")
        fig.update_traces(marker_color=RED, textposition="outside")
        lo = max(0.0, float(res["R2 (Test)"].min()) - 0.05)
        fig.update_yaxes(range=[lo, 1.005])
        st.plotly_chart(style_fig(fig))
        st.caption("The y-axis starts near the lowest score so small gaps are visible. It exaggerates the differences.")
    with m2:
        fig = px.bar(res, x="Model", y="MAE", text=res["MAE"].map("{:.4f}".format), title="Test MAE in years (lower is better)")
        fig.update_traces(marker_color=GRAPHITE, textposition="outside")
        st.plotly_chart(style_fig(fig))

    st.markdown("#### Overfitting check")
    long = res.melt(id_vars="Model", value_vars=["R2 (CV)", "R2 (Train)", "R2 (Test)"], var_name="Split", value_name="R²")
    fig = px.bar(long.dropna(), x="Model", y="R²", color="Split", barmode="group",
                 color_discrete_map={"R2 (CV)": SILVER, "R2 (Train)": GRAPHITE, "R2 (Test)": RED},
                 title="Cross-validation vs train vs test")
    lo = max(0.0, float(long["R²"].min()) - 0.03) if long["R²"].notna().any() else 0
    fig.update_yaxes(range=[lo, 1.005])
    st.plotly_chart(style_fig(fig))
    st.caption("Train far above test would mean memorising. Close bars mean the model generalises on this data.")

    st.markdown("#### Look inside one model")
    choice = st.selectbox("Model", list(out["fitted"].keys()), index=2)
    y_te, p = out["y_te"], out["preds"][choice]
    i1, i2 = st.columns(2)
    with i1:
        n = min(2500, len(y_te))
        idx = np.random.RandomState(0).choice(len(y_te), n, replace=False)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_te.iloc[idx], y=p[idx], mode="markers", marker=dict(color=RED, size=5, opacity=.45), name="Cars"))
        fig.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", line=dict(color=GRAPHITE, dash="dash"), name="Perfect"))
        fig.update_layout(title="Actual vs predicted", xaxis_title="Actual years", yaxis_title="Predicted years")
        st.plotly_chart(style_fig(fig))
    with i2:
        fig = px.histogram(x=p - y_te.values, nbins=50, title="Prediction errors (predicted minus actual)")
        fig.update_traces(marker_color=GRAPHITE)
        st.plotly_chart(style_fig(fig))

    imp = out["importance"]
    fig = px.bar(x=imp.values, y=imp.index, orientation="h", title="Which inputs the forest relies on")
    fig.update_traces(marker_color=RED)
    st.plotly_chart(style_fig(fig, 320))

    with st.expander("Results from the original notebook"):
        show_df(pd.DataFrame({
            "Model": ["Linear Regression", "KNN Regressor", "Random Forest (Base)", "Random Forest (Tuned)"],
            "MAE": [0.4125, 0.2899, 0.0561, 0.0565], "RMSE": [0.5849, 0.4370, 0.1014, 0.1021],
            "R2 (Test)": [0.9611, 0.9783, 0.9988, 0.9988]}), hide_index=True)

# ----------------------------------------------------------------------------
# Tab 4: Try a car
# ----------------------------------------------------------------------------
with tab_predict:
    st.markdown("Describe a car and compare what the trained model says with what the formula gives.")
    sale_year = int(df["sale_year"].max())
    makes = sorted(df["make"].dropna().unique())
    bodies = sorted(df["body"].dropna().unique())
    trans = sorted(df["transmission"].dropna().unique())
    f1, f2, f3 = st.columns(3)
    with f1:
        pick_model = st.selectbox("Model used", list(out["fitted"].keys()), index=2, key="pm")
        make = st.selectbox("Make", makes, index=makes.index("toyota") if "toyota" in makes else 0)
        body = st.selectbox("Body", bodies, index=bodies.index("sedan") if "sedan" in bodies else 0)
    with f2:
        year = st.slider("Model year", int(df["year"].min()), sale_year, max(sale_year - 5, int(df["year"].min())))
        transmission = st.selectbox("Transmission", trans)
    with f3:
        odometer = st.number_input("Odometer (miles)", 1000, 500000, 60000, 1000)
        condition = st.slider("Condition grade", 1.0, 49.0, 30.0, 0.5)

    age = max(sale_year - year, 0)
    row = pd.DataFrame([{"year": year, "car_age": age, "odometer": odometer, "condition": condition,
                         "make": make, "body": body, "transmission": transmission}])
    model_pred = float(np.clip(out["fitted"][pick_model].predict(row[FEATURES])[0], 0, 20))
    rule = float(np.clip(base - age * w_age - (odometer / max(age, 1)) / 15000 * w_use + (condition - 25) * w_cond, 0, 20))

    g1, g2 = st.columns([1.2, 1])
    with g1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=model_pred, number={"suffix": " yrs", "font": {"family": "Montserrat", "size": 46}},
            gauge={"axis": {"range": [0, 20]}, "bar": {"color": RED}, "bgcolor": "#e3e3e0",
                   "threshold": {"line": {"color": GRAPHITE, "width": 4}, "value": rule}},
            title={"text": f"{pick_model} estimate (dark marker = formula)"}))
        st.plotly_chart(style_fig(fig, 340))
    with g2:
        st.markdown(f"""<div class="panel"><h4>Model estimate</h4><div class="bignum">{model_pred:.1f}</div><p>years remaining</p></div>
<div class="panel"><h4>Formula value</h4><p><b>{rule:.2f}</b> years. Difference: {model_pred - rule:+.2f}</p></div>
<div class="panel"><h4>Inputs used</h4><p>Age {age} years at sale year {sale_year}, {odometer / max(age, 1):,.0f} miles per year.</p></div>""",
                    unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with scikit-learn, Streamlit and Plotly. The target is derived by formula, so scores show how well models "
           "learn that rule, not real failure data.")
