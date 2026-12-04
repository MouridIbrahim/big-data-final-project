# Draft Streamlit App

Run this draft from the repository root:

Use the project’s Python 3.13 environment when possible:

```powershell
pip install -r app/requirements.txt
streamlit run app/app.py
```

Python 3.15 may cause older pinned pandas versions to build from source on Windows. The app requirements therefore allow a compatible newer pandas release.

The app reads exported CSV files and PNG figures from `results/`. The manual prediction tab also loads a saved Spark MLlib model from `models/` when one is available.
