from __future__ import annotations

import io
import math
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="DataLens · CSV Explorer",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#182230; --muted:#738095; --line:#e8edf3; --panel:#ffffff; --accent:#6257e8; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: #f5f7fb; color:var(--ink); }
.block-container { padding-top:1.8rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); padding:18px 20px; border-radius:16px; box-shadow:0 4px 18px rgba(20,30,50,.035); }
[data-testid="stMetricLabel"] { color:#78869a; font-size:.82rem; }
[data-testid="stMetricValue"] { color:#182230; font-family:'Space Grotesk',sans-serif; }
div[data-testid="stTabs"] button { font-weight:600; }
div[data-testid="stFileUploader"] { background:#fff; border:1px dashed #b8c2d3; border-radius:16px; padding:10px; }
div[data-testid="stAlert"] { border-radius:12px; }
section[data-testid="stSidebar"] { background:#fff; border-right:1px solid var(--line); }
.small-muted { color:#78869a; font-size:.9rem; }
.hero { padding: 6px 0 18px 0; }
.hero-kicker { color:#6257e8; font-size:.78rem; letter-spacing:.14em; font-weight:700; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.45rem; font-weight:700; letter-spacing:-.06em; margin:4px 0; }
.hero-sub { color:#738095; font-size:1rem; }
.panel-title { font-family:'Space Grotesk',sans-serif; font-size:1.12rem; font-weight:600; margin-bottom:2px; }
.insight-card { background:#fff; border:1px solid #e8edf3; border-radius:14px; padding:16px 18px; min-height:118px; }
.insight-label { color:#6257e8; font-size:.72rem; font-weight:700; letter-spacing:.09em; text-transform:uppercase; }
.insight-text { color:#344054; font-size:.92rem; margin-top:7px; line-height:1.45; }
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=18, r=18, t=48, b=18),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#536174"),
    title_font=dict(family="Space Grotesk, sans-serif", size=17, color="#182230"),
    legend_title_text="",
)

def style(fig, height=360):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#edf1f6", zeroline=False)
    return fig

def load_csv(uploaded, encoding, delimiter):
    raw = uploaded.getvalue()
    if delimiter == "Auto-detect":
        return pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=None, engine="python")
    sep = {",": ",", "Semicolon (;)": ";", "Tab": "\t", "Pipe (|)": "|"}.get(delimiter, ",")
    return pd.read_csv(io.BytesIO(raw), encoding=encoding, sep=sep)

def infer_types(df):
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    dates = []
    for col in df.columns:
        if col in numeric:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            dates.append(col)
            continue
        if df[col].dtype == "object":
            converted = pd.to_datetime(df[col], errors="coerce")
            valid = converted.notna().mean()
            if valid >= .8 and df[col].notna().sum() > 0:
                dates.append(col)
    categorical = [c for c in df.columns if c not in numeric and c not in dates]
    return numeric, categorical, dates

def fmt_num(value):
    if pd.isna(value):
        return "—"
    if abs(value) >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value/1_000:.2f}K"
    return f"{value:,.2f}" if isinstance(value, (float, np.floating)) else f"{value:,}"

def chart_empty(message):
    st.info(message)

def build_insights(df, numeric_cols, categorical_cols, date_cols):
    insights = []
    if df.empty:
        return insights

    miss_col = df.isna().mean().idxmax()
    miss_pct = df.isna().mean().max() * 100
    insights.append(("Most missing", f"**{miss_col}** has the highest missingness at **{miss_pct:.1f}%**."))

    dup_count = int(df.duplicated().sum())
    insights.append(("Duplicates", f"**{dup_count:,}** duplicate row(s) were found in the dataset."))

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    insights.append(("Low variation", f"**{len(constant_cols)}** constant column(s)." + (f" Example: `{constant_cols[0]}`." if constant_cols else " No constant fields detected.")))

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(method="pearson").where(~np.eye(len(numeric_cols), dtype=bool))
        flat = corr.abs().unstack().dropna().sort_values(ascending=False)
        if len(flat):
            (left, right), strength = flat.index[0], flat.iloc[0]
            signed = corr.loc[left, right]
            direction = "positive" if signed >= 0 else "negative"
            insights.append(("Strongest relationship", f"**{left}** and **{right}** have a **{direction}** correlation of **{signed:.2f}**."))

    skewed = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) >= 3:
            skew = series.skew()
            if pd.notna(skew) and abs(skew) >= 1:
                skewed.append((col, skew))
    if skewed:
        col, skew = sorted(skewed, key=lambda item: abs(item[1]), reverse=True)[0]
        direction = "right" if skew > 0 else "left"
        insights.append(("Distribution", f"**{col}** is strongly {direction}-skewed (skew = **{skew:.2f}**)."))

    if categorical_cols:
        col = categorical_cols[0]
        top_count = df[col].value_counts(dropna=True).head(1)
        if len(top_count):
            value = top_count.index[0]
            pct = top_count.iloc[0] / max(df[col].notna().sum(), 1) * 100
            insights.append(("Dominant category", f"In `{col}`, `{value}` represents **{pct:.1f}%** of non-null values."))

    return insights

# ---------- Header ----------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">DATA WORKSPACE · CSV ANALYTICS</div>
  <div class="hero-title">DataLens <span style="color:#6257e8">↗</span></div>
  <div class="hero-sub">Explore your data. Find patterns. Turn raw rows into clear insights.</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ◈ DataLens")
    st.caption("CSV exploration studio")
    st.divider()
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"], help="Your file is processed locally by this Streamlit app.")
    st.markdown("**Import settings**")
    encoding = st.selectbox("Text encoding", ["utf-8", "utf-8-sig", "latin-1", "cp1252"], index=0)
    delimiter = st.selectbox("Delimiter", ["Auto-detect", ",", "Semicolon (;)", "Tab", "Pipe (|)"])
    st.divider()
    st.caption("Tip: Start with a CSV containing column headers. Use the filters in each tab to inspect specific variables.")

if uploaded is None:
    st.markdown("""
    <div style="background:white;border:1px solid #e8edf3;border-radius:20px;padding:34px 32px;margin-top:12px">
      <div style="font-size:2rem;color:#6257e8">◈</div>
      <h2 style="margin:8px 0 4px 0">Your data, made explorable.</h2>
      <p style="color:#738095;max-width:680px">Upload a CSV from the sidebar to generate an interactive EDA workspace with dataset profiling, distributions, correlations, categorical breakdowns, missing-value analysis and downloadable outputs.</p>
      <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:22px">
        <span style="background:#f1f0ff;color:#5549d8;padding:8px 12px;border-radius:30px;font-size:.85rem">01 · Profile</span>
        <span style="background:#eff7ff;color:#2874b9;padding:8px 12px;border-radius:30px;font-size:.85rem">02 · Visualize</span>
        <span style="background:#eef9f4;color:#20845b;padding:8px 12px;border-radius:30px;font-size:.85rem">03 · Discover</span>
        <span style="background:#fff5eb;color:#b36a22;padding:8px 12px;border-radius:30px;font-size:.85rem">04 · Export</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

try:
    df = load_csv(uploaded, encoding, delimiter)
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.info("Try a different encoding or delimiter in the sidebar.")
    st.stop()

if df.empty or len(df.columns) == 0:
    st.warning("The uploaded CSV has no usable rows or columns.")
    st.stop()

source_key = f"{uploaded.name}:{uploaded.size}"
if st.session_state.get("datalens_source_key") != source_key:
    st.session_state["datalens_source_key"] = source_key
    st.session_state["datalens_working_df"] = df.copy()

numeric_cols, categorical_cols, date_cols = infer_types(df)
rows, cols = df.shape
missing_total = int(df.isna().sum().sum())
missing_pct = (missing_total / max(rows * cols, 1)) * 100
duplicate_rows = int(df.duplicated().sum())
memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

st.caption(f"**{uploaded.name}**  ·  {rows:,} rows  ·  {cols:,} columns  ·  {memory_mb:.2f} MB in memory")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Rows", f"{rows:,}")
m2.metric("Columns", f"{cols:,}")
m3.metric("Missing cells", f"{missing_total:,}", f"{missing_pct:.1f}% of dataset")
m4.metric("Duplicate rows", f"{duplicate_rows:,}")
m5.metric("Numeric fields", f"{len(numeric_cols):,}")

tabs = st.tabs(["Overview", "Numerical analysis", "Categorical analysis", "Relationships", "Data quality", "Clean & transform", "Raw data"])

# ---------- Overview ----------
with tabs[0]:
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel-title">Dataset preview</div>', unsafe_allow_html=True)
        st.dataframe(df.head(12), use_container_width=True, height=370)
    with right:
        st.markdown('<div class="panel-title">Column type distribution</div>', unsafe_allow_html=True)
        type_counts = pd.DataFrame({"Type":["Numeric","Categorical","Date-like"], "Columns":[len(numeric_cols),len(categorical_cols),len(date_cols)]})
        fig = px.pie(type_counts, names="Type", values="Columns", hole=.66,
                     color_discrete_sequence=["#6257e8","#26a69a","#f0a44b"])
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style(fig, 330), use_container_width=True)
        st.markdown('<div class="panel-title">Column inventory</div>', unsafe_allow_html=True)
        inventory = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(df[c].dtype) for c in df.columns],
            "Non-null": [int(df[c].notna().sum()) for c in df.columns],
            "Missing %": [round(df[c].isna().mean()*100, 2) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        })
        st.dataframe(inventory, use_container_width=True, height=260, hide_index=True)

    st.markdown("### Quick statistical summary")
    if numeric_cols:
        st.dataframe(df[numeric_cols].describe().T.round(3), use_container_width=True)
    else:
        st.info("No numeric columns were detected.")

    st.markdown("### Automated insights")
    insights = build_insights(df, numeric_cols, categorical_cols, date_cols)
    insight_cols = st.columns(3)
    for index, (label, text) in enumerate(insights[:6]):
        with insight_cols[index % 3]:
            st.markdown(f'<div class="insight-card"><div class="insight-label">{label}</div><div class="insight-text">{text}</div></div>', unsafe_allow_html=True)

    report_lines = [
        f"# DataLens report: {uploaded.name}",
        "",
        f"- Rows: {rows:,}",
        f"- Columns: {cols:,}",
        f"- Missing cells: {missing_total:,} ({missing_pct:.1f}%)",
        f"- Duplicate rows: {duplicate_rows:,}",
        "",
        "## Automated insights",
        "",
    ]
    report_lines.extend([f"- **{label}:** {text}" for label, text in insights])
    st.download_button("Download analysis summary", "\n".join(report_lines), file_name="datalens_report.md", mime="text/markdown")

# ---------- Numerical ----------
with tabs[1]:
    if not numeric_cols:
        chart_empty("No numeric columns were detected in this dataset.")
    else:
        selected_num = st.selectbox("Choose a numerical variable", numeric_cols, key="num_select")
        c1, c2 = st.columns(2)
        series = df[selected_num].dropna()
        with c1:
            fig = px.histogram(df, x=selected_num, nbins=35, marginal="box",
                               color_discrete_sequence=["#6257e8"], title=f"Distribution · {selected_num}")
            st.plotly_chart(style(fig, 390), use_container_width=True)
        with c2:
            fig = px.box(df, y=selected_num, points="outliers",
                         color_discrete_sequence=["#26a69a"], title=f"Spread & outliers · {selected_num}")
            st.plotly_chart(style(fig, 390), use_container_width=True)
        if len(series):
            q1, med, q3 = series.quantile([.25,.5,.75])
            s1,s2,s3,s4 = st.columns(4)
            s1.metric("Mean", fmt_num(series.mean()))
            s2.metric("Median", fmt_num(med))
            s3.metric("Std. deviation", fmt_num(series.std()))
            s4.metric("IQR", fmt_num(q3-q1))
        st.markdown("### Compare numerical variables")
        if len(numeric_cols) >= 2:
            chosen = st.multiselect("Select fields for comparison", numeric_cols, default=numeric_cols[:min(4,len(numeric_cols))], key="num_compare")
            if chosen:
                melted = df[chosen].melt(var_name="Variable", value_name="Value")
                fig = px.box(melted, x="Variable", y="Value", color="Variable", points=False,
                             title="Numerical variable comparison")
                st.plotly_chart(style(fig, 400), use_container_width=True)
        else:
            st.caption("Add another numeric column to compare distributions.")

# ---------- Categorical ----------
with tabs[2]:
    if not categorical_cols:
        chart_empty("No categorical columns were detected.")
    else:
        cat_col = st.selectbox("Choose a categorical variable", categorical_cols, key="cat_select")
        top_n = st.slider("Number of categories to show", 5, 30, 12, key="cat_top")
        counts = df[cat_col].astype("string").fillna("(Missing)").value_counts().head(top_n).rename_axis("Category").reset_index(name="Count")
        c1,c2 = st.columns([1.2,1])
        with c1:
            fig = px.bar(counts.sort_values("Count"), x="Count", y="Category", orientation="h",
                         color="Count", color_continuous_scale=["#d9d6ff","#6257e8"],
                         title=f"Top {top_n} categories · {cat_col}")
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style(fig, 440), use_container_width=True)
        with c2:
            fig = px.pie(counts, names="Category", values="Count", hole=.58,
                         title=f"Category share · {cat_col}", color_discrete_sequence=px.colors.qualitative.Prism)
            st.plotly_chart(style(fig, 440), use_container_width=True)
        st.caption(f"{df[cat_col].nunique(dropna=True):,} distinct non-null values · {df[cat_col].isna().sum():,} missing values")
        st.dataframe(counts, use_container_width=True, hide_index=True)

# ---------- Relationships ----------
with tabs[3]:
    st.markdown("### Correlation explorer")
    if len(numeric_cols) >= 2:
        corr_method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"], index=0)
        corr = df[numeric_cols].corr(method=corr_method)
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title=f"{corr_method.title()} correlation matrix")
        st.plotly_chart(style(fig, max(420, 42*len(numeric_cols))), use_container_width=True)
        st.markdown("### Explore two variables")
        xcol, ycol = st.columns(2)
        with xcol:
            x_var = st.selectbox("X-axis", numeric_cols, index=0, key="scatter_x")
        with ycol:
            y_var = st.selectbox("Y-axis", numeric_cols, index=min(1,len(numeric_cols)-1), key="scatter_y")
        hue_options = ["None"] + categorical_cols
        hue = st.selectbox("Color by (optional)", hue_options)
        plot_df = df[[x_var,y_var] + ([hue] if hue != "None" else [])].dropna()
        if len(plot_df) > 12000:
            plot_df = plot_df.sample(12000, random_state=42)
            st.caption("Scatterplot sampled to 12,000 rows for responsiveness.")
        fig = px.scatter(plot_df, x=x_var, y=y_var, color=None if hue=="None" else hue,
                         opacity=.68, title=f"{y_var} vs {x_var}", trendline="ols" if len(plot_df)>2 else None)
        st.plotly_chart(style(fig, 440), use_container_width=True)
    else:
        chart_empty("At least two numeric columns are required for correlation and scatterplot analysis.")

    if date_cols and numeric_cols:
        st.markdown("### Time trend")
        dcol = st.selectbox("Date field", date_cols)
        vcol = st.selectbox("Measure", numeric_cols)
        temp = df[[dcol,vcol]].copy()
        temp[dcol] = pd.to_datetime(temp[dcol], errors="coerce")
        temp = temp.dropna().sort_values(dcol)
        if len(temp):
            freq = st.selectbox("Time aggregation", ["Daily","Weekly","Monthly","Quarterly","Yearly"])
            rule = {"Daily":"D","Weekly":"W","Monthly":"MS","Quarterly":"QS","Yearly":"YS"}[freq]
            trend = temp.set_index(dcol)[vcol].resample(rule).mean().reset_index()
            fig = px.line(trend, x=dcol, y=vcol, markers=True, title=f"Average {vcol} by {freq.lower()} period")
            st.plotly_chart(style(fig, 380), use_container_width=True)

# ---------- Data quality ----------
with tabs[4]:
    st.markdown("### Missing-value profile")
    miss = df.isna().sum().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss):
        miss_df = miss.rename_axis("Column").reset_index(name="Missing")
        miss_df["Missing %"] = (miss_df["Missing"] / rows * 100).round(2)
        fig = px.bar(miss_df.sort_values("Missing"), x="Missing", y="Column", orientation="h",
                     color="Missing %", color_continuous_scale=["#f9d9a8","#e07a43"],
                     title="Missing values by column")
        st.plotly_chart(style(fig, max(320, 35*len(miss_df))), use_container_width=True)
        st.dataframe(miss_df, use_container_width=True, hide_index=True)
    else:
        st.success("No missing values detected.")

    q1,q2,q3 = st.columns(3)
    q1.metric("Duplicate rows", f"{duplicate_rows:,}")
    q2.metric("Constant columns", f"{sum(df[c].nunique(dropna=False) <= 1 for c in df.columns):,}")
    q3.metric("Columns with missing data", f"{len(miss):,}")

    st.markdown("### Potential outliers (IQR rule)")
    out_rows = []
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        lo, hi = s.quantile(.25), s.quantile(.75)
        iqr = hi - lo
        lower, upper = lo - 1.5*iqr, hi + 1.5*iqr
        n_out = int(((s < lower) | (s > upper)).sum())
        out_rows.append({"Column":col,"Outlier count":n_out,"Outlier %":round(n_out/len(s)*100,2),"Lower fence":lower,"Upper fence":upper})
    if out_rows:
        out_df = pd.DataFrame(out_rows).sort_values("Outlier count", ascending=False)
        st.dataframe(out_df, use_container_width=True, hide_index=True)
        st.caption("IQR flags are screening indicators, not proof that a value is erroneous.")
    else:
        st.caption("Not enough numeric observations to calculate IQR outlier flags.")

# ---------- Clean & transform ----------
with tabs[5]:
    st.markdown("### Build a cleaned working dataset")
    st.caption("Transformations are non-destructive: the original uploaded data remains available for analysis and export.")

    working = st.session_state["datalens_working_df"]
    w_numeric, w_categorical, w_dates = infer_types(working)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Missing values")
        if len(working.columns):
            missing_col = st.selectbox("Column", working.columns, key="clean_missing_col")
            fill_mode = st.selectbox("Action", ["Leave as-is", "Fill with mean", "Fill with median", "Fill with 0", "Drop missing rows"], key="clean_missing_action")
            if st.button("Apply missing-value action", use_container_width=True):
                changed = working.copy()
                if fill_mode == "Drop missing rows":
                    changed = changed.dropna(subset=[missing_col])
                elif missing_col in changed.columns:
                    if fill_mode == "Fill with mean" and missing_col in w_numeric:
                        changed[missing_col] = changed[missing_col].fillna(changed[missing_col].mean())
                    elif fill_mode == "Fill with median" and missing_col in w_numeric:
                        changed[missing_col] = changed[missing_col].fillna(changed[missing_col].median())
                    elif fill_mode == "Fill with 0":
                        changed[missing_col] = changed[missing_col].fillna(0)
                    else:
                        st.warning("This action requires a numeric column.")
                        changed = working
                st.session_state["datalens_working_df"] = changed
                st.success("Working dataset updated.")
                st.rerun()

    with c2:
        st.markdown("#### Columns")
        drop_cols = st.multiselect("Columns to remove", working.columns, key="clean_drop_cols")
        if st.button("Drop selected columns", use_container_width=True) and drop_cols:
            st.session_state["datalens_working_df"] = working.drop(columns=drop_cols)
            st.success("Selected columns removed.")
            st.rerun()
        rename_from = st.selectbox("Rename column", ["None"] + working.columns.tolist(), key="clean_rename_from")
        rename_to = st.text_input("New column name", key="clean_rename_to")
        if st.button("Rename column", use_container_width=True) and rename_from != "None" and rename_to.strip():
            renamed = working.rename(columns={rename_from: rename_to.strip()})
            st.session_state["datalens_working_df"] = renamed
            st.success("Column renamed.")
            st.rerun()

    with c3:
        st.markdown("#### Rows & fields")
        if st.button("Remove duplicate rows", use_container_width=True):
            cleaned = working.drop_duplicates()
            st.session_state["datalens_working_df"] = cleaned
            st.success(f"Removed {len(working)-len(cleaned):,} duplicate row(s).")
            st.rerun()

        if len(w_numeric) >= 2:
            calc_name = st.text_input("Calculated field name", value="calculated_field", key="clean_calc_name")
            calc_a = st.selectbox("Field A", w_numeric, key="clean_calc_a")
            operator = st.selectbox("Operation", ["Add", "Subtract", "Multiply", "Divide"], key="clean_calc_op")
            calc_b = st.selectbox("Field B", w_numeric, index=min(1, len(w_numeric)-1), key="clean_calc_b")
            if st.button("Create calculated field", use_container_width=True) and calc_name.strip():
                calculated = working.copy()
                if operator == "Add":
                    calculated[calc_name.strip()] = calculated[calc_a] + calculated[calc_b]
                elif operator == "Subtract":
                    calculated[calc_name.strip()] = calculated[calc_a] - calculated[calc_b]
                elif operator == "Multiply":
                    calculated[calc_name.strip()] = calculated[calc_a] * calculated[calc_b]
                else:
                    calculated[calc_name.strip()] = calculated[calc_a].div(calculated[calc_b].replace(0, np.nan))
                st.session_state["datalens_working_df"] = calculated
                st.success("Calculated field created.")
                st.rerun()

    st.divider()
    working = st.session_state["datalens_working_df"]
    t1, t2, t3 = st.columns(3)
    t1.metric("Working rows", f"{len(working):,}")
    t2.metric("Working columns", f"{len(working.columns):,}")
    t3.metric("Missing cells", f"{int(working.isna().sum().sum()):,}")
    st.dataframe(working.head(100), use_container_width=True, height=420)
    if st.button("Reset working dataset", use_container_width=False):
        st.session_state["datalens_working_df"] = df.copy()
        st.success("Working dataset restored to the uploaded data.")
        st.rerun()

# ---------- Raw data ----------
with tabs[6]:
    st.markdown("### Inspect, filter, and export")
    working = st.session_state["datalens_working_df"]

    search_col, page_col = st.columns([2, 1])
    with search_col:
        search = st.text_input("Search across values", placeholder="Type a value to filter rows…")
    with page_col:
        page_size = st.selectbox("Rows per page", [25, 50, 100, 250], index=1)

    view = working.copy()
    if search:
        mask = view.astype("string").apply(
            lambda col: col.str.contains(search, case=False, na=False, regex=False)
        ).any(axis=1)
        view = view[mask]

    total_pages = max(1, math.ceil(len(view) / page_size))
    page_number = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    start = (int(page_number) - 1) * page_size
    end = min(start + page_size, len(view))

    st.caption(f"Showing {start + 1 if len(view) else 0:,}–{end:,} of {len(view):,} matching rows · Page {page_number} of {total_pages}")
    st.dataframe(view.iloc[start:end], use_container_width=True, height=500)

    export1, export2, export3 = st.columns(3)
    working_csv = working.to_csv(index=False).encode("utf-8-sig")
    original_csv = df.to_csv(index=False).encode("utf-8-sig")
    filtered_csv = view.to_csv(index=False).encode("utf-8-sig")
    with export1:
        st.download_button("Download working data", data=working_csv, file_name="datalens_cleaned.csv", mime="text/csv", use_container_width=True)
    with export2:
        st.download_button("Download filtered results", data=filtered_csv, file_name="datalens_filtered.csv", mime="text/csv", use_container_width=True)
    with export3:
        st.download_button("Download original data", data=uploaded.getvalue(), file_name=uploaded.name, mime="text/csv", use_container_width=True)
