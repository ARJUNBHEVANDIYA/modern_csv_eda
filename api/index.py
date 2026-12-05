from io import BytesIO

import pandas as pd
import plotly
import plotly.express as px
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse

app = FastAPI(title="DataLens")

CSS = """
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fb;color:#182230;font-family:Inter,Segoe UI,sans-serif}
.shell{max-width:1500px;margin:auto;padding:28px}.hero{background:linear-gradient(135deg,#fff,#f1efff);border:1px solid #e8edf3;border-radius:20px;padding:28px}
.hero h1{font-size:42px;margin:6px 0}.hero p{color:#738095}.accent{color:#6257e8}
.upload{display:flex;gap:12px;align-items:center;margin-top:18px}input,select{padding:11px 12px;border:1px solid #dce3ed;border-radius:10px;background:white}
button{padding:11px 16px;border:0;border-radius:10px;background:#6257e8;color:white;font-weight:700;cursor:pointer}
.metrics{display:grid;grid-template-columns:repeat(5,minmax(120px,1fr));gap:12px;margin:18px 0}.metric,.panel{background:white;border:1px solid #e8edf3;border-radius:14px;padding:16px}.metric b{display:block;font-size:24px;margin-top:5px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.panel{overflow:auto}.table{width:100%;border-collapse:collapse;font-size:13px}.table th,.table td{padding:8px;border-bottom:1px solid #edf1f6;text-align:left;white-space:nowrap}
.wide{grid-column:1/-1}.error{background:#fff1f0;border:1px solid #ffd4d0;color:#9f2d20;padding:14px;border-radius:12px;margin-top:16px}
@media(max-width:900px){.grid{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.upload{flex-direction:column;align-items:stretch}.wide{grid-column:auto}}
</style>
"""


def frame_table(df: pd.DataFrame, limit: int = 50) -> str:
    if df.empty:
        return '<p>No data</p>'
    return df.head(limit).to_html(index=False, classes="table", border=0, escape=True)


def plot_json(fig) -> str:
    return plotly.utils.PlotlyJSONEncoder().encode(fig)


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(
        f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DataLens</title>{CSS}</head>
        <body><main class="shell"><section class="hero"><div class="accent" style="font-weight:700;letter-spacing:.12em">DATA WORKSPACE · CSV ANALYTICS</div><h1>DataLens <span class="accent">↗</span></h1><p>Upload a CSV to profile your data and discover patterns.</p>
        <form class="upload" action="/analyze" method="post" enctype="multipart/form-data"><input type="file" name="file" accept=".csv,text/csv" required><select name="encoding"><option value="utf-8">UTF-8</option><option value="utf-8-sig">UTF-8 BOM</option><option value="latin-1">Latin-1</option><option value="cp1252">Windows-1252</option></select><select name="delimiter"><option value="auto">Auto-detect</option><option value=",">Comma</option><option value=";">Semicolon</option><option value="\t">Tab</option><option value="|">Pipe</option></select><button type="submit">Analyze CSV</button></form>
        </section></main></body></html>"""
    )


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    file: UploadFile = File(...),
    encoding: str = Form("utf-8"),
    delimiter: str = Form("auto"),
):
    try:
        raw = await file.read()
        sep = None if delimiter == "auto" else delimiter
        df = pd.read_csv(BytesIO(raw), encoding=encoding, sep=sep, engine="python")
    except Exception as exc:
        return HTMLResponse(
            f"""<!doctype html><html><head><meta charset="utf-8">{CSS}</head><body><main class="shell"><section class="hero"><h1>DataLens</h1><div class="error">Could not read this CSV: {str(exc).replace('<','&lt;')}</div><p><a href="/">Upload another file</a></p></section></main></body></html>""",
            status_code=400,
        )

    if df.empty or not len(df.columns):
        return HTMLResponse(f"<!doctype html><html><head>{CSS}</head><body><main class='shell'><section class='hero'><h1>No usable data</h1><p><a href='/'>Upload another CSV</a></p></section></main></body></html>", status_code=400)

    numeric = df.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in df.columns if c not in numeric]
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    missing_pct = missing / max(rows * cols, 1) * 100
    duplicates = int(df.duplicated().sum())
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)

    hist_html = ""
    if numeric:
        fig = px.histogram(df, x=numeric[0], nbins=35, marginal="box", color_discrete_sequence=["#6257e8"], title=f"Distribution · {numeric[0]}")
        fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=55, b=20), height=390)
        hist_html = f'<div class="panel"><div id="hist"></div></div><script>Plotly.newPlot("hist",{plot_json(fig)},"{{}}",{{responsive:true}})</script>'

    corr_html = ""
    if len(numeric) >= 2:
        corr = df[numeric].corr(method="pearson").round(2)
        fig = px.imshow(corr, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Pearson correlation")
        fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=55, b=20), height=420)
        corr_html = f'<div class="panel"><div id="corr"></div></div><script>Plotly.newPlot("corr",{plot_json(fig)},"{{}}",{{responsive:true}})</script>'

    cat_html = ""
    if categorical:
        col = categorical[0]
        counts = df[col].astype("string").fillna("(Missing)").value_counts().head(12)
        fig = px.bar(x=counts.values, y=counts.index, orientation="h", color=counts.values, color_continuous_scale=["#d9d6ff", "#6257e8"], title=f"Top categories · {col}")
        fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=55, b=20), height=390, coloraxis_showscale=False)
        cat_html = f'<div class="panel"><div id="cat"></div></div><script>Plotly.newPlot("cat",{plot_json(fig)},"{{}}",{{responsive:true}})</script>'

    inventory = pd.DataFrame({
        "Column": df.columns,
        "Type": [str(df[c].dtype) for c in df.columns],
        "Missing": [int(df[c].isna().sum()) for c in df.columns],
        "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })

    summary_html = ""
    if numeric:
        summary_html = f'<div class="panel wide"><h3>Numeric summary</h3>{frame_table(df[numeric].describe().T.reset_index().rename(columns={"index":"Column"}).round(3), 100)}</div>'

    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DataLens · {file.filename}</title>{CSS}<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script></head>
    <body><main class="shell"><section class="hero"><div class="accent" style="font-weight:700;letter-spacing:.12em">ANALYSIS COMPLETE</div><h1 style="font-size:30px">{file.filename}</h1><p>{rows:,} rows · {cols:,} columns · {memory_mb:.2f} MB</p></section>
    <div class="metrics"><div class="metric">Rows<b>{rows:,}</b></div><div class="metric">Columns<b>{cols:,}</b></div><div class="metric">Missing cells<b>{missing:,}</b><small>{missing_pct:.1f}% of dataset</small></div><div class="metric">Duplicate rows<b>{duplicates:,}</b></div><div class="metric">Numeric fields<b>{len(numeric):,}</b></div></div>
    <div class="grid">{hist_html}{corr_html}{cat_html}<div class="panel"><h3>Column inventory</h3>{frame_table(inventory, 200)}</div>{summary_html}<div class="panel wide"><h3>Data preview</h3>{frame_table(df, 100)}</div></div>
    <p><a href="/">Analyze another CSV</a></p></main></body></html>"""
    return HTMLResponse(html)
