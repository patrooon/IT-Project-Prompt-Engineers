"""
fitness.py - Modul von Person A: Datensatz, Fitness-Evaluierung, Cache, Baselines.
(angepasst auf Herzerkrankung + lokales Ollama)

Schnittstelle fuer den GA (Person B):
    evaluate(system_prompt: str, split="val") -> float   # Fitness 0..1

Benutzung:
    python fitness.py build-data      # data/val.jsonl und data/test.jsonl aus den CSVs bauen
    python fitness.py baselines       # Baseline-Prompts auf val + test bewerten
"""

import hashlib
import json
import os
import sqlite3
import sys
import threading
from collections import Counter
import re

import pandas as pd

from llm_utils import llm_call, MODEL   # Ollama, kein OpenAI

# ---------------------------------------------------------------- Konfiguration
LABELS = ["ja", "nein"]
DATA_DIR = "data"
CACHE_DB = "cache.sqlite"
FORMAT_WEIGHT = 0.1          # Anteil des Scores fuer korrektes Antwortformat

CSV_DIR = r"C:\Users\user\Desktop\logo projekt"
VAL_CSV = os.path.join(CSV_DIR, "val_raw.csv")
TEST_CSV = os.path.join(CSV_DIR, "test_raw.csv")
N_VAL = 40
N_TEST = 40

FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


# ---------------------------------------------------------------- Cache
_db = sqlite3.connect(CACHE_DB, check_same_thread=False)  # noetig bei ThreadPoolExecutor
_db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
_lock = threading.Lock()


def cached_call(system_prompt: str, user_input: str) -> str:
    key = hashlib.sha256(f"{MODEL}\n{system_prompt}\n{user_input}".encode()).hexdigest()
    with _lock:
        row = _db.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
    if row:
        return row[0]
    answer = llm_call(system_prompt, user_input)
    with _lock:
        _db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, answer))
        _db.commit()
    return answer


# ---------------------------------------------------------------- Daten
def load_split(split: str) -> list[dict]:
    with open(os.path.join(DATA_DIR, f"{split}.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- Bewertung
def parse_label(answer: str) -> tuple[str | None, bool]:
    """Gibt (erkanntes Label, Format korrekt?) zurueck.
    Format korrekt = Antwort besteht nur aus genau einem Label."""
    text = answer.strip().lower().strip(".!\"' ")
    if text in LABELS:
        return text, True
    found = [l for l in LABELS if re.search(r"\b" + re.escape(l) + r"\b", text)]
    return (found[0] if len(found) == 1 else None), False


def macro_f1(golds: list[str], preds: list[str | None]) -> float:
    f1s = []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(golds, preds))
        fp = sum(g != lab and p == lab for g, p in zip(golds, preds))
        fn = sum(g == lab and p != lab for g, p in zip(golds, preds))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def evaluate_detailed(system_prompt: str, split: str = "val") -> dict:
    data = load_split(split)
    golds, preds, fmt_ok = [], [], 0
    for ex in data:
        pred, ok = parse_label(cached_call(system_prompt, ex["input"]))
        golds.append(ex["label"])
        preds.append(pred)
        fmt_ok += ok
    acc = sum(g == p for g, p in zip(golds, preds)) / len(data)
    fmt = fmt_ok / len(data)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1(golds, preds),
        "format_rate": fmt,
        "fitness": (1 - FORMAT_WEIGHT) * acc + FORMAT_WEIGHT * fmt,
        "unparsable": sum(p is None for p in preds),
        "pred_ja_share": sum(p == "ja" for p in preds) / len(data),
    }


def evaluate(system_prompt: str, split: str = "val") -> float:
    """Schnittstelle fuer den GA."""
    return evaluate_detailed(system_prompt, split)["fitness"]


# ---------------------------------------------------------------- Baselines
BASELINES = {
    "zero_shot": "Hat der Patient eine Herzerkrankung? Antworte nur mit Ja oder Nein.",
    "manual": (
        "Du bist ein erfahrener Kardiologe. Du bekommst die 13 Messwerte eines Patienten "
        "(UCI Heart Disease). Hinweise auf eine Herzerkrankung sind: Brustschmerztyp cp=0 "
        "(asymptomatisch), belastungsinduzierte Angina (exang=1), hohe ST-Senkung (oldpeak), "
        "niedrige maximale Herzfrequenz (thalach), mehrere verengte Gefaesse (ca>=1) und "
        "auffaelliger Thalassaemie-Test (thal). Antworte ausschliesslich mit Ja oder Nein."
    ),
}


def run_baselines():
    for split in ("val", "test"):
        data = load_split(split)
        majority = Counter(ex["label"] for ex in data).most_common(1)[0]
        print(f"Mehrheitsklasse {split}: {majority[0]} = {majority[1] / len(data):.0%}")
    for name, prompt in BASELINES.items():
        for split in ("val", "test"):
            print(name, split, evaluate_detailed(prompt, split))


# ---------------------------------------------------------------- Datensatz bauen
def _row_to_input(row) -> str:
    parts = []
    for col in FEATURE_COLS:
        v = row[col]
        if pd.isna(v):
            parts.append(f"{col}=NA")
        elif float(v).is_integer():
            parts.append(f"{col}={int(float(v))}")
        else:
            parts.append(f"{col}={v}")
    return "Patientenmerkmale: " + ", ".join(parts)


def build_data(seed: int = 42):
    """Baut val.jsonl und test.jsonl aus den Roh-CSVs (target > 0 -> 'ja')."""
    os.makedirs(DATA_DIR, exist_ok=True)
    for split, path, n in (("val", VAL_CSV, N_VAL), ("test", TEST_CSV, N_TEST)):
        df = pd.read_csv(path)
        df = df.sample(n=min(n, len(df)), random_state=seed)
        rows = [{"input": _row_to_input(r), "label": "ja" if int(r["target"]) > 0 else "nein"}
                for _, r in df.iterrows()]
        with open(os.path.join(DATA_DIR, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows), Counter(r["label"] for r in rows))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    {"build-data": build_data, "baselines": run_baselines}[cmd]()
