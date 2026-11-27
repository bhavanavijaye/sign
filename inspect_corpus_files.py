"""Show what is inside the ISL-CSLRT annotation files (csv / xlsx): glosses, word boundaries, signer details.

  pip install pandas openpyxl
  python inspect_corpus_files.py --dir "D:\\sign lang dataset\\archive\\ISL_CSLRT_Corpus\\ISL_CSLRT_Corpus\\corpus_csv_files"

Paste the whole output to Claude. It prints, for every file and sheet: size, column names and the first rows.
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--rows", type=int, default=8)
a = ap.parse_args()
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 45)
pd.set_option("display.max_columns", 30)


def show(name, df):
    print(f"\n=== {name}: {df.shape[0]} rows x {df.shape[1]} columns")
    print("columns:", [str(c) for c in df.columns])
    print(df.head(a.rows).to_string(index=False))


files = sorted(glob.glob(os.path.join(a.dir, "*")))
if not files:
    raise SystemExit(f"No files found in {a.dir}")
for f in files:
    base = os.path.basename(f)
    ext = os.path.splitext(f)[1].lower()
    try:
        if ext == ".csv":
            show(base, pd.read_csv(f, encoding_errors="replace"))
        elif ext in (".xlsx", ".xls"):
            xl = pd.ExcelFile(f)
            for sh in xl.sheet_names:
                show(f"{base} [sheet: {sh}]", xl.parse(sh))
        else:
            print(f"\n=== {base}: skipped (type {ext})")
    except Exception as e:
        print(f"\n=== {base}: could not read ({e})")