# ScreenSleep

**How social media and AI use affect student health.** Data Science Engineering with Python, term project.

Dataset: 16,000 students (15,000 after cleaning) with daily social media, AI tool, sleep and physical activity hours, plus mental and physical health scores.

## Setup (do this once)

You need **Python 3.10 or newer** ([python.org](https://www.python.org/downloads/); on Windows tick **"Add Python to PATH"** during install) and **Git**.

```bash
git clone https://github.com/USERNAME/screensleep.git
cd screensleep
```

Then install all libraries with **one** of these:

| Your computer | Run this |
|---|---|
| Windows | double-click `setup_windows.bat` (or run it in the terminal) |
| Mac / Linux | `bash setup_mac_linux.sh` |
| Manual (any) | `python -m venv .venv`, activate it, then `pip install -r requirements.txt` |

This creates a private environment in `.venv/` so the project's libraries don't clash with anything else on your computer.

## Every time you work on the project

```bash
git pull                         # get your teammates' latest changes

# activate the environment
.venv\Scripts\activate           # Windows
source .venv/bin/activate        # Mac / Linux

jupyter lab                      # open the notebooks
```

In VS Code, pick the `.venv` interpreter instead (bottom-right corner, or Ctrl+Shift+P → "Python: Select Interpreter").

## Project structure

```
data/            raw and cleaned CSV
notebooks/       01 cleaning → 02 EDA & statistics → 03 modeling
app/             Streamlit dashboard
presentation/    slides
requirements.txt list of libraries
```

## Run order

1. `notebooks/term_project_part_1.ipynb`: cleaning, creates the clean CSV
2. `notebooks/02_eda_statistics.ipynb`: charts and statistical tests
3. `notebooks/03_modeling.ipynb`: regression, classification, clustering; saves the model
4. Dashboard: `streamlit run app/streamlit_app.py`

## Added a new library?

Add it to `requirements.txt`, commit, and push. Teammates then run `pip install -r requirements.txt` again.

## Team

| Person | Role |
|---|---|
| 1 | Data cleaning and preparation |
| 2 | EDA and statistics |
| 3 | Machine learning |
| 4 | Dashboard and presentation |
