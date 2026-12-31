# Task Enjoyment and AI Automation Preferences

An AI-assisted exploratory secondary analysis of WORKBank and O*NET 29.2 · December 2026

[Manuscript](report/5-research-report.pdf) · [Editable source](report/5-research-report.md) · [Inputs](data/README.md) · [Verification](report/5-reproduction-log.txt)

Workers reported less interest in complete automation for tasks rated 2 versus 1 on enjoyment. The adjusted difference was −0.507 points on a five-point desire scale. The comparison is observational.

## Reproduction

1. Follow the input instructions in data/README.md. Keep the source files local. The exact WORKBank download revision is unknown. Compare checksums before interpreting results from newer releases.
2. Create a Python 3.12 virtual environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in Windows PowerShell.
3. Run `python -m pip install -r requirements.txt` from this directory. The tested package versions are in report/environment.txt.
4. Run `python reproduce.py`. It verifies inputs, runs 20 analysis scripts, compares 24 CSVs and renders three figures from the reference tables. It leaves local intermediate data in analysis/. Do not distribute that working directory.
5. Run `python check_estimates.py` to verify the central estimates using a separate sparse least-squares calculation on the integrated data.

## Reading the results

- Steps 3–7 document sample construction, baseline models and expert agreement.
- Steps 8, 11, 15, 16 and 25 support the main contrasts, threshold models and sensitivity checks.
- Steps 9, 12–14 and 24 cover occupational predictors, interactions and reasons for automation.
- Steps 17–19, 21, 22 and 25 cover prediction. Use step 25 for held-out workers and occupations.
- The PDF renderer is optional. It uses ReportLab, Pillow and the DejaVu fonts under /usr/share/fonts/truetype/dejavu.

The package contains code and aggregate outputs. Source data are excluded. See RIGHTS.md for attribution.
