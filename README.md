# DataLens — Modern CSV EDA app

A Streamlit app that turns an uploaded CSV into an interactive exploratory data analysis workspace.

## Features
- Dataset overview: dimensions, memory use, missing cells, duplicates and column inventory
- Numeric profiling: histograms, box plots, summary statistics and distribution comparisons
- Categorical profiling: category frequency and share charts
- Relationship analysis: Pearson/Spearman/Kendall correlation heatmaps and interactive scatterplots
- Optional time trends when date-like and numeric columns are available
- Data-quality checks: missingness, duplicates, constant columns and IQR-based outlier screening
- Searchable raw data and CSV exports
- Automated dataset insights and downloadable Markdown reports
- Data cleaning: missing-value handling, duplicate removal, renaming and dropping columns
- Calculated numeric fields and non-destructive working datasets
- Paginated, searchable raw data with cleaned and filtered CSV exports

## Run in VS Code

1. Extract this project folder.
2. Open the folder in VS Code.
3. Open the integrated terminal.
4. Create and activate a virtual environment:

   **Windows**
   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```

6. Start the app:
   ```bash
   streamlit run app.py
   ```

7. Streamlit will open the app in your browser (usually at `http://localhost:8501`).

## Notes
- Upload a `.csv` file using the sidebar.
- If the file does not parse correctly, change the encoding or delimiter in the sidebar.
- Large scatterplots are sampled to keep the interface responsive.
- The app does not upload your CSV to a separate analytics service; processing happens in the Streamlit app process.

## Deploy to Vercel

The original Streamlit interface is still available locally with `streamlit run app.py`.
The Vercel deployment uses the compatible FastAPI entry point at `api/index.py`.

1. Push this repository to GitHub.
2. Import the repository in Vercel.
3. Use the default project settings; `vercel.json` routes requests to the FastAPI app.
