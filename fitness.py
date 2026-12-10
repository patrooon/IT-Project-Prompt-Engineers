"""
fitness.py - Modul von Person A: Daten, Fitness-Evaluierung, Cache, Baselines.
Abgestimmt auf split_heart_disease.py (GA, Person B) und llm_utils.py (Ollama).

Schnittstelle fuer den GA:
    evaluate(system_prompt, split="val") -> float
        Fitness 0..1
    evaluate_prompt(system_prompt, split="val") -> (float, list[dict])
        Gleiche Rueckgabe wie evaluate_prompt() in split_heart_disease.py
        (Fitness, Fehlerliste mit features / pred_label / true_label).

Benutzung:
    python fitness.py check       # Datenaufteilung + Beispiel-Eingabe anzeigen
    python fitness.py baselines   # Baseline-Prompts auf val + test bewerten
"""

import hashlib
import os
import re
import sqlite3
import sys
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

from llm_utils import llm_call, MODEL, LABELS, FEATURE_INFO

# ---------------------------------------------------------------- Konfiguration
# Gleicher Ordner wie in split_heart_disease.py; per Umgebungsvariable HEART_DATA_DIR
# ueberschreibbar, sonst Fallback auf den Ordner dieser Datei.
_DEFAULT_DIR = Path(r"C:\Users\user\Desktop\logo projekt")
FOLDER = Path(os.environ.get("HEART_DATA_DIR", _DEFAULT_DIR))
if not FOLDER.exists():
    FOLDER = Path(__file__).resolve().parent

CSV_PATHS = {
    "train": FOLDER / "train_raw.csv",
    "val": FOLDER / "val_raw.csv",
    "test": FOLDER / "test_raw.csv",
}
SPLIT_SIZES = {"val": 10, "test": 10}   # wie N_EVAL_VAL / head(10) im GA; None = alle Zeilen
SEED = 42

FEATURE_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

QUESTION = "Hat der Patient eine Herzerkrankung? Antworte nur mit Ja oder Nein."
FORMAT_WEIGHT = 0.1        # Anteil des Scores fuer korrektes Antwortformat
MAX_TOKENS = 10            # Antwort ist nur ein Wort
CACHE_DB = str(Path(__file__).resolve().parent / "cache.sqlite")


# ---------------------------------------------------------------- Daten
def row_to_features_str(row) -> str:
    """Identisch zu split_heart_disease.py: nur Werte, in der Reihenfolge von FEATURE_COLS."""
    vals = []
    for col in FEATURE_COLS:
        v = row[col]
        if pd.isna(v):
            vals.append("NA")
        elif float(v).is_integer():
            vals.append(str(int(float(v))))
        else:
            vals.append(str(v))
    return ", ".join(vals)


def build_input(row) -> str:
    """Nutzer-Nachricht an das Modell (der Kandidaten-Prompt ist der System-Prompt)."""
    return f"Patientenmerkmale: {row_to_features_str(row)}\n{QUESTION}"


def gold_label(row) -> str:
    """target > 0 -> 'ja' (funktioniert fuer 0/1 und fuer die Original-Werte 0-4)."""
    return "ja" if int(row["target"]) > 0 else "nein"


@lru_cache(maxsize=None)
def load_split(split: str) -> tuple[dict, ...]:
    """Liest die CSV einmal ein und liefert feste Beispiele (gleiche Auswahl bei jedem Aufruf)."""
    df = pd.read_csv(CSV_PATHS[split])
    n = SPLIT_SIZES.get(split)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=SEED)
    return tuple(
        {"input": build_input(r), "features": row_to_features_str(r), "label": gold_label(r)}
        for _, r in df.iterrows()
    )


# ---------------------------------------------------------------- Cache
_db = sqlite3.connect(CACHE_DB, check_same_thread=False)   # GA nutzt ThreadPoolExecutor
_db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
_lock = threading.Lock()


def cached_call(system_prompt: str, user_input: str) -> str:
    key = hashlib.sha256(
        f"{MODEL}\n{MAX_TOKENS}\n{system_prompt}\n{user_input}".encode()).hexdigest()
    with _lock:
        row = _db.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
    if row:
        return row[0]
    answer = llm_call(system_prompt, user_input, temperature=0.0, max_tokens=MAX_TOKENS)
    with _lock:
        _db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (key, answer))
        _db.commit()
    return answer


# ---------------------------------------------------------------- Bewertung
def parse_label(answer: str) -> tuple[str | None, bool]:
    """(erkanntes Label, Format korrekt?).
    Format korrekt = Antwort ist genau 'Ja' oder 'Nein'.
    Anders als im GA wird eine unklare Antwort NICHT als 'Nein' gewertet, sondern als falsch."""
    text = answer.strip().lower().strip(".!\"'„“” ")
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


def _show(label: str | None) -> str:
    return label.capitalize() if label else "?"


def evaluate_detailed(system_prompt: str, split: str = "val") -> dict:
    data = load_split(split)
    golds, preds, fmt_ok, mistakes = [], [], 0, []
    for ex in data:
        pred, ok = parse_label(cached_call(system_prompt, ex["input"]))
        golds.append(ex["label"])
        preds.append(pred)
        fmt_ok += ok
        if pred != ex["label"]:
            mistakes.append({"features": ex["features"],
                             "pred_label": _show(pred),
                             "true_label": _show(ex["label"])})
    n = len(data)
    acc = sum(g == p for g, p in zip(golds, preds)) / n
    fmt = fmt_ok / n
    return {
        "accuracy": acc,
        "macro_f1": macro_f1(golds, preds),
        "format_rate": fmt,
        "fitness": (1 - FORMAT_WEIGHT) * acc + FORMAT_WEIGHT * fmt,
        "unparsable": sum(p is None for p in preds),
        "pred_ja_share": sum(p == "ja" for p in preds) / n,
        "mistakes": mistakes,
    }


def evaluate(system_prompt: str, split: str = "val") -> float:
    """Schnittstelle fuer den GA: nur die Fitness."""
    return evaluate_detailed(system_prompt, split)["fitness"]


def evaluate_prompt(system_prompt: str, split: str = "val") -> tuple[float, list[dict]]:
    """Drop-in-Ersatz fuer evaluate_prompt() im GA: (Fitness, Fehlerliste)."""
    res = evaluate_detailed(system_prompt, split)
    return res["fitness"], res["mistakes"]


# ---------------------------------------------------------------- Baselines
# Die Eingabe enthaelt nur Werte ohne Namen, deshalb nennen die Baselines die Reihenfolge
# (wie TASK in llm_utils.py fuer die GA-Prompts).
ORDER = f"Die Messwerte kommen in dieser Reihenfolge: {FEATURE_INFO}."
BASELINES = {
    "zero_shot": f"{ORDER} Antworte nur mit Ja oder Nein.",
    "manual": (
        "Du bist ein erfahrener Kardiologe. Du bekommst die 13 Messwerte eines Patienten "
        f"(UCI Heart Disease). {ORDER} Hinweise auf eine Herzerkrankung sind: "
        "asymptomatischer Brustschmerz (cp), belastungsinduzierte Angina (exang=1), "
        "hohe ST-Senkung (oldpeak), niedrige maximale Herzfrequenz (thalach), "
        "mehrere verengte Gefaesse (ca>=1) und auffaelliger Thalassaemie-Test (thal). "
        "Antworte ausschliesslich mit Ja oder Nein."
    ),
}


def run_baselines():
    for split in ("val", "test"):
        data = load_split(split)
        label, count = Counter(ex["label"] for ex in data).most_common(1)[0]
        print(f"Mehrheitsklasse {split}: {label} = {count / len(data):.0%}")
    for name, prompt in BASELINES.items():
        for split in ("val", "test"):
            res = evaluate_detailed(prompt, split)
            res.pop("mistakes")
            print(name, split, {k: round(v, 3) for k, v in res.items()})


def run_check():
    print("Datenordner:", FOLDER)
    for split in ("val", "test"):
        data = load_split(split)
        print(split, len(data), dict(Counter(ex["label"] for ex in data)))
    print("\nBeispiel-Eingabe:\n" + load_split("val")[0]["input"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    {"baselines": run_baselines, "check": run_check}[cmd]()
