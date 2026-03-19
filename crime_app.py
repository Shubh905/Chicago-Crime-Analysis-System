import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import time

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import r2_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chicago Crime Analysis",
    page_icon="🔍",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
        padding: 2rem 2.5rem; border-radius: 14px;
        text-align: center; margin-bottom: 1.8rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    }
    .main-header h1 { color: #e94560; font-size: 2.5rem; margin: 0; letter-spacing: 1px; }
    .main-header p  { color: #a8b2d8; margin: 0.4rem 0 0; font-size: 1.05rem; }
    .result-box {
        background: #1a2540; border-radius: 10px;
        padding: 1.4rem 1.8rem; border-left: 5px solid #e94560;
        margin-top: 0.8rem;
    }
    .result-box h3 { color: #e94560; margin: 0 0 0.5rem; font-size: 1.3rem; }
    .result-box p  { color: #c8d3e8; margin: 0.2rem 0; font-size: 1rem; }
    .section-caption { color: #7f8fa6; font-size: 0.88rem; margin-top: -0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔍 Chicago Crime Analysis System</h1>
    <p>ML-Based Crime Analysis &nbsp;|&nbsp; Chicago Dataset 2001–Present &nbsp;|&nbsp; 7.8M+ Records</p>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  LOAD DATA  (cached)
# ════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="📂 Loading dataset...")
def load_data():
    data = pd.read_csv(r"C:\Users\KIIT0001\Desktop\-\python\6th-semester\crime_data.csv")#, nrows=1000)
    data = data.dropna()
    data["Date"] = pd.to_datetime(data["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    data = data.dropna(subset=["Date"])
    data["Month"] = data["Date"].dt.month
    data["Year"]  = data["Date"].dt.year
    return data

data = load_data()


# ════════════════════════════════════════════════════════════════════════════
#  TRAIN ALL MODELS
# ════════════════════════════════════════════════════════════════════════════
def train_arrest(pb):
    t0 = time.time()
    df = data[["Primary Type", "Location Description", "Year", "Month", "Arrest"]].dropna().copy()
    le_type = LabelEncoder(); le_loc = LabelEncoder(); le_arr = LabelEncoder()
    df["Primary Type"]         = le_type.fit_transform(df["Primary Type"])
    df["Location Description"] = le_loc.fit_transform(df["Location Description"])
    df["Arrest"]               = le_arr.fit_transform(df["Arrest"])
    Xtr, Xte, ytr, yte = train_test_split(
        df[["Primary Type", "Location Description", "Year", "Month"]],
        df["Arrest"], test_size=0.2, random_state=42)
    N = 100
    m = RandomForestClassifier(n_estimators=1, warm_start=True, n_jobs=-1, random_state=42)
    for i in range(1, N + 1):
        m.n_estimators = i
        m.fit(Xtr, ytr)
        pb.progress(i, text=f"🟡 Model 1 / 4 — Arrest Prediction — tree {i}/{N}")
    return {"model": m, "le_type": le_type, "le_loc": le_loc, "le_arr": le_arr,
            "acc": round(accuracy_score(yte, m.predict(Xte)) * 100, 2),
            "time": round(time.time() - t0, 2)}

def train_crime_type(pb):
    t0 = time.time()
    df = data[["Primary Type", "Location Description", "Year", "Month"]].dropna().copy()
    le_type = LabelEncoder(); le_loc = LabelEncoder()
    df["Primary Type"]         = le_type.fit_transform(df["Primary Type"])
    df["Location Description"] = le_loc.fit_transform(df["Location Description"])
    Xtr, Xte, ytr, yte = train_test_split(
        df[["Location Description", "Year", "Month"]],
        df["Primary Type"], test_size=0.2, random_state=42)
    N = 100
    m = RandomForestClassifier(n_estimators=1, warm_start=True, n_jobs=-1, random_state=42)
    for i in range(1, N + 1):
        m.n_estimators = i
        m.fit(Xtr, ytr)
        pb.progress(i, text=f"🟡 Model 2 / 4 — Crime Type Prediction — tree {i}/{N}")
    return {"model": m, "le_type": le_type, "le_loc": le_loc,
            "acc": round(accuracy_score(yte, m.predict(Xte)) * 100, 2),
            "time": round(time.time() - t0, 2)}

def train_crime_count(pb):
    t0 = time.time()
    mc = data.groupby(["Year", "Month"]).size().reset_index(name="Crime Count")
    mc = mc.sort_values(["Year", "Month"]).reset_index(drop=True)
    mc["TimeIndex"] = np.arange(len(mc))
    pb.progress(40, text="🟡 Model 3 / 4 — Crime Count — aggregating monthly data...")
    m = LinearRegression()
    m.fit(mc[["TimeIndex"]], mc["Crime Count"])
    pb.progress(80, text="🟡 Model 3 / 4 — Crime Count — computing error...")
    # mae = mean_absolute_error(mc["Crime Count"], m.predict(mc[["TimeIndex"]]))
    # preds = m.predict(mc[["TimeIndex"]])
    # mape = round(float(np.mean(np.abs((mc["Crime Count"] - preds) / mc["Crime Count"]) * 100)), 2)
    acc = round(r2_score(mc["Crime Count"], m.predict(mc[["TimeIndex"]])) * 100, 2)

    pb.progress(100, text="✅ Model 3 / 4 — Crime Count — done!")
    return {"model": m, "monthly_counts": mc, "acc": round(acc, 2),
            "min_year": int(mc["Year"].min()), "max_year": int(mc["Year"].max()),
            "first_year": int(mc.iloc[0]["Year"]), "first_month": int(mc.iloc[0]["Month"]),
            "time": round(time.time() - t0, 2)}

def train_hotspot(pb):
    t0 = time.time()
    df = data[["Location Description", "Year", "Month"]].dropna().copy()
    pb.progress(20, text="🟡 Model 4 / 4 — Hotspot Detection — grouping by location...")
    lc = df.groupby(["Location Description", "Year", "Month"]).size().reset_index(name="Crime Count")
    le = LabelEncoder()
    lc["Location Encoded"] = le.fit_transform(lc["Location Description"])
    pb.progress(50, text="🟡 Model 4 / 4 — Hotspot Detection — scaling features...")
    X = StandardScaler().fit_transform(lc[["Location Encoded", "Year", "Month", "Crime Count"]])
    pb.progress(70, text="🟡 Model 4 / 4 — Hotspot Detection — running KMeans...")
    m = KMeans(n_clusters=3, random_state=42)
    lc["Cluster"] = m.fit_predict(X)
    pb.progress(90, text="🟡 Model 4 / 4 — Hotspot Detection — labelling clusters...")
    cord = lc.groupby("Cluster")["Crime Count"].mean().sort_values().index.tolist()
    lc["YearMonth"] = pd.to_datetime(lc[["Year", "Month"]].assign(DAY=1))
    lc = lc.sort_values("YearMonth")
    pb.progress(100, text="✅ Model 4 / 4 — Hotspot Detection — done!")
    return {"loc_counts": lc,
            "risk_labels": {cord[0]: "Low Crime", cord[1]: "Medium Crime", cord[2]: "High Crime"},
            "color_map":   {cord[0]: "green",     cord[1]: "orange",       cord[2]: "red"},
            "time": round(time.time() - t0, 2)}


import joblib
import os

MODEL_DIR = r"C:\Users\KIIT0001\Desktop\-\python\6th-semester\saved_models"
MODEL_PATHS = {
    "arrest":     os.path.join(MODEL_DIR, "arrest.pkl"),
    "crime_type": os.path.join(MODEL_DIR, "crime_type.pkl"),
    "count":      os.path.join(MODEL_DIR, "count.pkl"),
    "hotspot":    os.path.join(MODEL_DIR, "hotspot.pkl"),
}

def models_saved():
    return all(os.path.exists(p) for p in MODEL_PATHS.values())


# ── Train all models — only on first load, stored in session_state ────────────
if "models" not in st.session_state:

    if models_saved():
        # ── Fast path: load from disk (instant, no retraining) ───────────────
        with st.spinner("📂 Loading saved models from disk..."):
            st.session_state["models"] = {k: joblib.load(p) for k, p in MODEL_PATHS.items()}

    else:
        # ── Slow path: train from scratch, then save to disk ─────────────────
        os.makedirs(MODEL_DIR, exist_ok=True)
        st.markdown("#### 🤖 Training ML Models — First Time Setup")
        st.caption("Models will be saved to disk after training — next launch will be instant.")
        pb1 = st.progress(0, text="🔴 Model 1 / 4 — Arrest Prediction — waiting...")
        pb2 = st.progress(0, text="🔴 Model 2 / 4 — Crime Type Prediction — waiting...")
        pb3 = st.progress(0, text="🔴 Model 3 / 4 — Crime Count — waiting...")
        pb4 = st.progress(0, text="🔴 Model 4 / 4 — Hotspot Detection — waiting...")

        # Build into local dict first — only write to session_state when ALL done
        # Prevents a mid-training rerun from saving a partial dict and crashing sidebar
        _models = {}

        pb1.progress(0, text="🟡 Model 1 / 4 — Arrest Prediction — starting...")
        _models["arrest"]     = train_arrest(pb1)
        pb1.progress(100, text="✅ Model 1 / 4 — Arrest Prediction — done!")
        joblib.dump(_models["arrest"],     MODEL_PATHS["arrest"])

        pb2.progress(0, text="🟡 Model 2 / 4 — Crime Type Prediction — starting...")
        _models["crime_type"] = train_crime_type(pb2)
        pb2.progress(100, text="✅ Model 2 / 4 — Crime Type Prediction — done!")
        joblib.dump(_models["crime_type"], MODEL_PATHS["crime_type"])

        _models["count"]   = train_crime_count(pb3)
        joblib.dump(_models["count"],      MODEL_PATHS["count"])

        _models["hotspot"] = train_hotspot(pb4)
        joblib.dump(_models["hotspot"],    MODEL_PATHS["hotspot"])

        time.sleep(0.8)
        pb1.empty(); pb2.empty(); pb3.empty(); pb4.empty()

        # All 4 done — now safe to save to session_state
        st.session_state["models"] = _models

models = st.session_state["models"]

# ── Session State Init ────────────────────────────────────────────────────────
for _key in ["res_top", "res_area", "res_ct", "res_trend",
             "res_arrest", "res_ctype", "res_count", "res_hs"]:
    if _key not in st.session_state:
        st.session_state[_key] = None


# ════════════════════════════════════════════════════════════════════════════
#  ALGORITHMS  (MergeSort + Binary Search)
# ════════════════════════════════════════════════════════════════════════════
def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    L = merge_sort(arr[:mid])
    R = merge_sort(arr[mid:])
    result, i, j = [], 0, 0
    while i < len(L) and j < len(R):
        if L[i][1] > R[j][1]: result.append(L[i]); i += 1
        else:                   result.append(R[j]); j += 1
    result.extend(L[i:]); result.extend(R[j:])
    return result

def binary_search(arr, target):
    lo, hi = 0, len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if arr[mid][0] == target:   return arr[mid]
        elif arr[mid][0] < target:  lo = mid + 1
        else:                        hi = mid - 1
    return None


# ════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📊 Dataset Overview")
    st.metric("Total Records",   f"{len(data):,}")
    st.metric("Crime Types",      data["Primary Type"].nunique())
    st.metric("Unique Locations", data["Location Description"].nunique())
    st.metric("Year Range",      f"{int(data['Year'].min())} – {int(data['Year'].max())}")
    st.divider()
    st.markdown("### 🤖 Model Performance")
    st.success(f"Arrest Prediction:  **{models['arrest']['acc']}%** accuracy")
    st.info(   f"Crime Type Pred:    **{models['crime_type']['acc']}%** accuracy")
    # st.warning(f"Crime Count MAE:    **{models['count']['mae']:,}**")
    # st.warning(f"Crime Count Accuracy: **~{models['count']['mape']}% avg error**")
    st.warning(f"Crime Count Pred:   **{models['count']['acc']}%** accuracy")
    st.divider()
    st.caption("Chicago Crime Dataset · Kaggle · 2001–Present")


# ════════════════════════════════════════════════════════════════════════════
#  MAIN TABS
# ════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "📊 Top Areas",
    "🔎 Search Area",
    "🔎 Crime Type",
    "📈 Monthly Trend",
    "🤖 Predict Arrest",
    "🤖 Predict Crime Type",
    "📉 Predict Count",
    "🗺️ Hotspots",
    "ℹ️ About",
])


# ── Tab 1: Top Crime Areas ────────────────────────────────────────────────────
with tabs[0]:
    st.subheader("Top Crime-Affected Locations")
    st.markdown('<p class="section-caption">Ranked using custom MergeSort algorithm</p>', unsafe_allow_html=True)
    with st.form("form_top"):
        n_top = st.slider("Number of areas to display", 5, 50, 25, 5)
        submit_top = st.form_submit_button("Show Top Areas", type="primary")
    if submit_top:
        pb = st.progress(0, text="📊 Step 1 / 3 — Counting crimes per area...")
        area_count = data["Location Description"].value_counts().to_dict()
        pb.progress(40, text="📊 Step 2 / 3 — Sorting with MergeSort...")
        sorted_areas = merge_sort(list(area_count.items()))[:n_top]
        pb.progress(80, text="📊 Step 3 / 3 — Building chart...")
        st.session_state["res_top"] = {"sorted_areas": sorted_areas, "n_top": n_top}
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_top"] is not None:
        r = st.session_state["res_top"]
        sorted_areas = r["sorted_areas"]
        n_top_disp   = r["n_top"]
        col1, col2 = st.columns([1, 2])
        with col1:
            df_tbl = pd.DataFrame(
                [(i+1, a, f"{c:,}") for i,(a,c) in enumerate(sorted_areas)],
                columns=["Rank", "Location", "Crime Count"]
            )
            st.dataframe(df_tbl, use_container_width=True, hide_index=True)
        with col2:
            fig, ax = plt.subplots(figsize=(9, max(4, n_top_disp * 0.35)))
            colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, n_top_disp))
            bars = ax.barh([a for a,_ in sorted_areas], [c for _,c in sorted_areas], color=colors)
            ax.invert_yaxis()
            ax.set_xlabel("Crime Count")
            ax.set_title(f"Top {n_top_disp} Crime-Affected Areas", fontweight="bold", fontsize=13)
            for bar, (_,c) in zip(bars, sorted_areas):
                ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height()/2,
                        f"{c:,}", va="center", fontsize=7)
            ax.grid(axis="x", alpha=0.3); plt.tight_layout()
            st.pyplot(fig, use_container_width=True)


# ── Tab 2: Search Area ────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("Search Area Crime Count")
    st.markdown('<p class="section-caption">Binary search on alphabetically sorted location list</p>', unsafe_allow_html=True)
    all_areas = sorted(data["Location Description"].dropna().unique().tolist())
    with st.form("form_area"):
        area_sel  = st.selectbox("Select Area", all_areas)
        submit_area = st.form_submit_button("Search", type="primary")
    if submit_area:
        pb = st.progress(0, text="🔎 Step 1 / 3 — Building area index...")
        area_count = data["Location Description"].value_counts().to_dict()
        pb.progress(33, text="🔎 Step 2 / 3 — Running binary search...")
        result = binary_search(sorted(area_count.items()), area_sel)
        pb.progress(66, text="🔎 Step 3 / 3 — Aggregating yearly data...")
        if result:
            total  = sum(area_count.values())
            yearly = data[data["Location Description"] == area_sel].groupby("Year").size()
            st.session_state["res_area"] = {
                "area": area_sel, "count": result[1], "total": total, "yearly": yearly
            }
        else:
            st.session_state["res_area"] = {"error": True}
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_area"] is not None:
        r = st.session_state["res_area"]
        if r.get("error"):
            st.error("Area not found.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Area",            r["area"])
            c2.metric("Crime Count",     f"{r['count']:,}")
            c3.metric("% of All Crimes", f"{round(r['count']/r['total']*100, 3)}%")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(r["yearly"].index, r["yearly"].values, marker="o", color="steelblue", linewidth=2.2)
            ax.fill_between(r["yearly"].index, r["yearly"].values, alpha=0.15, color="steelblue")
            ax.set_title(f"Yearly Crime Trend — {r['area']}", fontweight="bold")
            ax.set_xlabel("Year"); ax.set_ylabel("Crime Count"); ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)


# ── Tab 3: Crime Type Search ──────────────────────────────────────────────────
with tabs[2]:
    st.subheader("Search Crime Type Frequency")
    all_crime_types = sorted(data["Primary Type"].dropna().unique().tolist())
    with st.form("form_ct"):
        ct_sel = st.selectbox("Select Crime Type", all_crime_types)
        submit_ct = st.form_submit_button("Search", type="primary")
    if submit_ct:
        pb = st.progress(0, text="🔎 Step 1 / 2 — Counting occurrences...")
        count  = int((data["Primary Type"] == ct_sel).sum())
        total  = len(data)
        pb.progress(60, text="🔎 Step 2 / 2 — Aggregating yearly data...")
        yearly = data[data["Primary Type"] == ct_sel].groupby("Year").size()
        st.session_state["res_ct"] = {
            "ct": ct_sel, "count": count, "total": total, "yearly": yearly
        }
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_ct"] is not None:
        r = st.session_state["res_ct"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Crime Type",        r["ct"])
        c2.metric("Total Occurrences", f"{r['count']:,}")
        c3.metric("% of All Crimes",   f"{round(r['count']/r['total']*100, 3)}%")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(r["yearly"].index, r["yearly"].values, color="tomato", alpha=0.85)
        ax.set_title(f"Yearly Trend — {r['ct']}", fontweight="bold")
        ax.set_xlabel("Year"); ax.set_ylabel("Occurrences"); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)


# ── Tab 4: Monthly Trend ──────────────────────────────────────────────────────
with tabs[3]:
    st.subheader("Monthly Crime Trend (2001–Present)")
    st.markdown('<p class="section-caption">3-month rolling average applied</p>', unsafe_allow_html=True)
    if st.button("Generate Chart", type="primary", key="btn_trend"):
        pb = st.progress(0, text="📈 Step 1 / 3 — Grouping data by month...")
        df = data.copy()
        df["YearMonth"] = df["Date"].dt.to_period("M")
        monthly = df.groupby("YearMonth").size().iloc[:-1]
        pb.progress(60, text="📈 Step 2 / 3 — Applying 3-month rolling average...")
        smooth  = monthly.rolling(window=3).mean()
        pb.progress(90, text="📈 Step 3 / 3 — Preparing chart...")
        st.session_state["res_trend"] = {"monthly": monthly, "smooth": smooth}
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_trend"] is not None:
        r = st.session_state["res_trend"]
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(r["monthly"].index.astype(str), r["monthly"].values,
                alpha=0.25, color="steelblue", label="Monthly Count")
        ax.plot(r["monthly"].index.astype(str), r["smooth"].values,
                linewidth=2.5, color="navy", label="3-Month Moving Avg")
        ax.set_title("Monthly Crime Trend (Smoothed)", fontsize=14, fontweight="bold")
        ax.set_xlabel("Year-Month"); ax.set_ylabel("Number of Crimes")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(15))
        plt.xticks(rotation=45); ax.grid(alpha=0.3); ax.legend()
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)


# ── Tab 5: Predict Arrest ─────────────────────────────────────────────────────
with tabs[4]:
    st.subheader("Arrest Prediction")
    m_arr = models["arrest"]
    st.markdown(f'<p class="section-caption">Random Forest · Accuracy: {m_arr["acc"]}% · Trained in {m_arr["time"]}s</p>', unsafe_allow_html=True)
    with st.form("form_arr"):
        c1, c2 = st.columns(2)
        with c1:
            arr_type = st.selectbox("Crime Type", sorted(m_arr["le_type"].classes_.tolist()), key="arr_type")
        with c2:
            arr_loc  = st.selectbox("Location",   sorted(m_arr["le_loc"].classes_.tolist()),  key="arr_loc")
        c3, c4 = st.columns(2)
        with c3:
            # No min/max bounds — user can enter any year
            arr_year = st.number_input("Year", value=2024, step=1, key="arr_year")
        with c4:
            arr_mon  = st.slider("Month", 1, 12, 6, key="arr_mon")
        submit_arr = st.form_submit_button("Predict Arrest", type="primary")
    if submit_arr:
        try:
            pb = st.progress(0, text="🤖 Step 1 / 3 — Encoding inputs...")
            te  = m_arr["le_type"].transform([arr_type])[0]
            le  = m_arr["le_loc"].transform([arr_loc])[0]
            inp = pd.DataFrame([[te, le, int(arr_year), arr_mon]],
                               columns=["Primary Type", "Location Description", "Year", "Month"])
            pb.progress(50, text="🤖 Step 2 / 3 — Running prediction...")
            res  = m_arr["model"].predict(inp)
            prob = m_arr["model"].predict_proba(inp)[0]
            pb.progress(85, text="🤖 Step 3 / 3 — Computing confidence...")
            label = str(m_arr["le_arr"].inverse_transform(res)[0])
            conf  = round(max(prob) * 100, 2)
            st.session_state["res_arrest"] = {
                "label": label, "conf": conf, "prob": prob,
                "classes": m_arr["le_arr"].classes_,
                "type": arr_type, "loc": arr_loc,
                "year": int(arr_year), "mon": arr_mon
            }
            pb.progress(100, text="✅ Done!")
            time.sleep(0.4)
            pb.empty()
        except Exception as e:
            st.session_state["res_arrest"] = {"error": str(e)}
    if st.session_state["res_arrest"] is not None:
        r = st.session_state["res_arrest"]
        if r.get("error"):
            st.error(f"Error: {r['error']}")
        else:
            rc1, rc2 = st.columns([1, 2])
            with rc1:
                icon = "🟢" if r["label"].upper() == "TRUE" else "🔴"
                import calendar
                mon_name = calendar.month_name[r["mon"]]
                st.markdown(f"""<div class="result-box">
                    <h3>{icon} Arrest: {r['label']}</h3>
                    <p>Crime: <b>{r['type']}</b></p>
                    <p>Location: <b>{r['loc']}</b></p>
                    <p>Period: <b>{mon_name} {r['year']}</b></p>
                    <p>Confidence: <b>{r['conf']}%</b></p>
                    <p>Model Accuracy: <b>{m_arr['acc']}%</b></p>
                    <p>Training Time: <b>{m_arr['time']}s</b></p>
                </div>""", unsafe_allow_html=True)
            with rc2:
                fig, ax = plt.subplots(figsize=(5, 3))
                bar_colors = ["#e74c3c" if str(c) == r["label"] else "#95a5a6" for c in r["classes"]]
                bars = ax.bar([str(c) for c in r["classes"]], [round(p*100, 2) for p in r["prob"]], color=bar_colors)
                ax.set_ylabel("Probability (%)"); ax.set_title("Arrest Probabilities"); ax.set_ylim(0, 110)
                for bar, p in zip(bars, r["prob"]):
                    ax.text(bar.get_x() + bar.get_width()/2, p*100 + 1,
                            f"{round(p*100,1)}%", ha="center", fontweight="bold")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)


# ── Tab 6: Predict Crime Type ─────────────────────────────────────────────────
with tabs[5]:
    st.subheader("Crime Type Prediction")
    m_ct = models["crime_type"]
    st.markdown(f'<p class="section-caption">Random Forest · Accuracy: {m_ct["acc"]}% · Trained in {m_ct["time"]}s</p>', unsafe_allow_html=True)
    with st.form("form_ctype"):
        c1, c2 = st.columns(2)
        with c1:
            ct_loc = st.selectbox("Location", sorted(m_ct["le_loc"].classes_.tolist()), key="ct_loc")
        with c2:
            # No min/max bounds — user can enter any year
            ct_year = st.number_input("Year", value=2024, step=1, key="ct_year")
        c3, c4 = st.columns(2)
        with c3:
            ct_mon = st.slider("Month", 1, 12, 6, key="ct_mon")
        submit_ctype = st.form_submit_button("Predict Crime Type", type="primary")
    if submit_ctype:
        try:
            pb = st.progress(0, text="🤖 Step 1 / 3 — Encoding inputs...")
            le  = m_ct["le_loc"].transform([ct_loc])[0]
            inp = pd.DataFrame([[le, int(ct_year), ct_mon]],
                               columns=["Location Description", "Year", "Month"])
            pb.progress(50, text="🤖 Step 2 / 3 — Running prediction...")
            prob = m_ct["model"].predict_proba(inp)[0]
            pb.progress(85, text="🤖 Step 3 / 3 — Ranking crime probabilities...")
            crime_probs = sorted(zip(m_ct["le_type"].classes_, prob), key=lambda x: x[1], reverse=True)
            top5  = crime_probs[:5]
            other = sum(p for _, p in crime_probs[5:])
            labels = [c for c, _ in top5] + ["OTHERS"]
            values = [round(p*100, 2) for _, p in top5] + [round(other*100, 2)]
            st.session_state["res_ctype"] = {
                "labels": labels, "values": values,
                "loc": ct_loc, "year": int(ct_year), "mon": ct_mon
            }
            pb.progress(100, text="✅ Done!")
            time.sleep(0.4)
            pb.empty()
        except Exception as e:
            st.session_state["res_ctype"] = {"error": str(e)}
    if st.session_state["res_ctype"] is not None:
        r = st.session_state["res_ctype"]
        if r.get("error"):
            st.error(f"Error: {r['error']}")
        else:
            import calendar
            mon_name = calendar.month_name[r["mon"]]
            st.caption(f"Prediction for: **{r['loc']}** · **{mon_name} {r['year']}**")
            rc1, rc2 = st.columns([1, 2])
            with rc1:
                st.dataframe(
                    pd.DataFrame({"Crime Type": r["labels"], "Probability (%)": r["values"]}),
                    hide_index=True, use_container_width=True
                )
            with rc2:
                fig, ax = plt.subplots(figsize=(7, 4))
                colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db", "#bdc3c7"]
                bars = ax.barh(r["labels"][::-1], r["values"][::-1], color=colors[::-1])
                ax.set_xlabel("Probability (%)")
                ax.set_title(f"Top Crime Types — {r['loc']} · {mon_name} {r['year']}", fontweight="bold")
                for bar, val in zip(bars, r["values"][::-1]):
                    ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                            f"{val}%", va="center", fontsize=9)
                ax.set_xlim(0, max(r["values"]) * 1.2); plt.tight_layout()
                st.pyplot(fig, use_container_width=True)


# ── Tab 7: Predict Crime Count ────────────────────────────────────────────────
with tabs[6]:
    st.subheader("Monthly Crime Count Prediction")
    m_co = models["count"]
    # st.markdown(f'<p class="section-caption">Linear Regression · MAE: {m_co["mae"]:,} · Trained in {m_co["time"]}s · Data range: {m_co["min_year"]}–{m_co["max_year"]}</p>', unsafe_allow_html=True)
    # st.markdown(f'<p class="section-caption">Linear Regression · Avg Error: ~{m_co["mape"]}% · Trained in {m_co["time"]}s · Data range: {m_co["min_year"]}–{m_co["max_year"]}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="section-caption">Linear Regression · Accuracy: {m_co["acc"]}% · Trained in {m_co["time"]}s · Data range: {m_co["min_year"]}–{m_co["max_year"]}</p>', unsafe_allow_html=True)
    with st.form("form_count"):
        c1, c2 = st.columns(2)
        with c1:
            # No min/max bounds — user can enter any year
            cc_year = st.number_input("Year", value=2025, step=1, key="cc_year")
        with c2:
            cc_mon  = st.slider("Month", 1, 12, 6, key="cc_mon")
        submit_count = st.form_submit_button("Predict Crime Count", type="primary")
    if submit_count:
        pb = st.progress(0, text="📉 Step 1 / 2 — Computing time index...")
        time_idx = (int(cc_year) - m_co["first_year"]) * 12 + (cc_mon - m_co["first_month"])
        pb.progress(50, text="📉 Step 2 / 2 — Running regression prediction...")
        pred = int(round(m_co["model"].predict([[time_idx]])[0]))
        mc   = m_co["monthly_counts"]
        hist = mc[mc["Year"] >= int(cc_year) - 4].copy()
        st.session_state["res_count"] = {
            "pred": pred, "year": int(cc_year), "mon": cc_mon,
            "time_idx": time_idx, "hist": hist
        }
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_count"] is not None:
        r = st.session_state["res_count"]
        st.metric(f"Predicted Crime Count — {r['year']}-{r['mon']:02d}", f"{r['pred']:,}")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(r["hist"]["TimeIndex"], r["hist"]["Crime Count"],
                color="steelblue", marker="o", ms=3, linewidth=1.5, label="Historical")
        ax.scatter([r["time_idx"]], [r["pred"]], color="red", zorder=5, s=140,
                   label=f"Prediction: {r['pred']:,}")
        ax.axvline(r["time_idx"], color="red", linestyle="--", alpha=0.4)
        ax.set_title(f"Crime Count — {r['year']}-{r['mon']:02d}", fontweight="bold")
        ax.set_xlabel("Time Index"); ax.set_ylabel("Crime Count")
        ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
        st.pyplot(fig, use_container_width=True)


# ── Tab 8: Hotspot Detection ──────────────────────────────────────────────────
with tabs[7]:
    st.subheader("Crime Hotspot Clustering")
    hs = models["hotspot"]
    st.markdown(f'<p class="section-caption">KMeans (k=3) — Low / Medium / High Risk · Trained in {hs["time"]}s</p>', unsafe_allow_html=True)
    if st.button("Detect Hotspots", type="primary", key="btn_hs"):
        pb = st.progress(0, text="🗺️ Step 1 / 3 — Loading cluster data...")
        lc = hs["loc_counts"]
        pb.progress(40, text="🗺️ Step 2 / 3 — Filtering top locations per cluster...")
        rows = []
        for cluster in sorted(lc["Cluster"].unique()):
            cd  = lc[lc["Cluster"] == cluster]
            top = cd.sort_values("Crime Count", ascending=False).head(5)
            for _, row in top.iterrows():
                rows.append({
                    "Risk Level":  hs["risk_labels"][cluster],
                    "Location":    row["Location Description"],
                    "Year-Month":  f"{int(row['Year'])}-{int(row['Month']):02d}",
                    "Crime Count": int(row["Crime Count"])
                })
        pb.progress(80, text="🗺️ Step 3 / 3 — Preparing scatter plot...")
        st.session_state["res_hs"] = {"lc": lc, "rows": rows}
        pb.progress(100, text="✅ Done!")
        time.sleep(0.4)
        pb.empty()
    if st.session_state["res_hs"] is not None:
        r  = st.session_state["res_hs"]
        lc = r["lc"]
        fig, ax = plt.subplots(figsize=(14, 6))
        for cluster in sorted(lc["Cluster"].unique()):
            cd = lc[lc["Cluster"] == cluster]
            ax.scatter(cd["YearMonth"], cd["Crime Count"],
                       color=hs["color_map"][cluster], label=hs["risk_labels"][cluster],
                       s=8, alpha=0.6)
        ax.set_title("Crime Hotspot Clusters Over Time", fontsize=14, fontweight="bold")
        ax.set_xlabel("Year-Month"); ax.set_ylabel("Crime Count")
        plt.xticks(rotation=45); ax.grid(alpha=0.3); ax.legend(title="Crime Risk Level")
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(r["rows"]), hide_index=True, use_container_width=True)


# ── Tab 9: About ──────────────────────────────────────────────────────────────
with tabs[8]:
    st.subheader("Project Information")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",     f"{len(data):,}")
    c2.metric("Arrest Model Acc",  f"{models['arrest']['acc']}%")
    c3.metric("Crime Type Acc",    f"{models['crime_type']['acc']}%")
    # c4.metric("Count Model MAE",   f"{models['count']['mae']:,}")
    # c4.metric("Count Model Avg Error", f"~{models['count']['mape']}%")
    c4.metric("Count Model Acc", f"{models['count']['acc']}%")
    st.markdown("""
    ---
    | # | Feature | Algorithm / Model |
    |---|---|---|
    | 1 | Top Crime Areas | Custom **MergeSort** |
    | 2 | Search Area | **Binary Search** on sorted list + yearly trend |
    | 3 | Search Crime Type | Frequency count + yearly bar chart |
    | 4 | Monthly Trend | Time series with **3-month rolling average** |
    | 5 | Arrest Prediction | **Random Forest Classifier** |
    | 6 | Crime Type Prediction | **Random Forest Classifier** |
    | 7 | Crime Count Prediction | **Linear Regression** |
    | 8 | Hotspot Detection | **KMeans Clustering (k=3)** |

    ---
    **Dataset:** Chicago Crime Dataset 2001–Present · Kaggle  
    **UI Framework:** Streamlit  
    **Key Optimisation:** All models are trained once and cached — no retraining on every interaction.
    """)