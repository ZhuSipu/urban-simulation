from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
FIRST_IMPORT = ARCHIVE / "2026-11-30"
RAW_SURVEY = FIRST_IMPORT / "data" / "Raw_Out.xlsx"
SURVEY_DIR = ROOT / "data" / "survey"
CITY_DIR = ROOT / "data" / "city"
CITY_TRAINING = CITY_DIR / "train_final.csv"
