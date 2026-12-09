"""
fitness.py – Modul von Person A: Datensatz, Fitness-Evaluierung, Cache, Baselines.

Schnittstelle fuer den GA (Person B):
    evaluate(system_prompt: str, split="val") -> float   # Fitness 0..1

Datensatz-Format (JSONL, eine Zeile pro Beispiel):
    {"input": "Text ...", "label": "termination"}

Benutzung:
    python fitness.py build-data      # LEDGAR-Teilmenge herunterladen -> data/*.jsonl
    python fitness.py baselines       # Baseline-Prompts auf val + test bewerten
"""

import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from collections import Counter

# ---------------------------------------------------------------- Konfiguration
LABELS = ["governing laws", "terminations", "confidentiality",
          "indemnifications", "warranties"]          # an eure Aufgabe anpassen
DATA_DIR = "data"
CACHE_DB = "cache.sqlite"
FORMAT_WEIGHT = 0.1          # Anteil des Scores fuer korrektes Antwortformat
MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------- LLM-Aufruf
# Wird spaeter durch llm_call von Person C ersetzt. Bis dahin: OpenAI-kompatible
# API (funktioniert auch mit Groq, Ollama usw. ueber LLM_BASE_URL).
def llm_call(system_prompt: str, user_input: str) -> str:
    from openai import OpenAI
    client = OpenAI(base_url=os.getenv("LLM_BASE_URL"))  # Key aus OPENAI_API_KEY
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,                     # 0 = reproduzierbare Bewertung
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_input}],
    )
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------- Cache
_db = sqlite3.connect(CACHE_DB)
_db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

def cached_call(system_prompt: str, user_input: str) -> str:
    key = hashlib.sha256(f"{MODEL}\n{system_prompt}\n{user_input}".encode()).hexdigest()
    row = _db.execute("SELECT v FROM c WHERE k=?", (key,)).fetchone()
    if row:
        return row[0]
    answer = llm_call(system_prompt, user_input)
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
    text = answer.strip().lower().strip(".\"' ")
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
    }


def evaluate(system_prompt: str, split: str = "val") -> float:
    """Schnittstelle fuer den GA."""
    return evaluate_detailed(system_prompt, split)["fitness"]


# ---------------------------------------------------------------- Baselines
BASELINES = {
    "zero_shot": "Classify the contract clause.",
    "manual": (
        "You are a legal expert. Classify the given contract clause into exactly one "
        "of these categories: " + ", ".join(LABELS) + ". "
        "Answer with the category name only, in lowercase, without explanation."
    ),
}


def run_baselines():
    for name, prompt in BASELINES.items():
        for split in ("val", "test"):
            print(name, split, evaluate_detailed(prompt, split))


# ---------------------------------------------------------------- Datensatz bauen
def build_data(n_val_per_label=8, n_test_per_label=8, seed=42):
    """LEDGAR (LexGLUE) herunterladen, auf LABELS beschraenken, balanciert samplen."""
    from datasets import load_dataset
    ds = load_dataset("coastalcph/lex_glue", "ledgar", split="test")
    names = ds.features["label"].names
    by_label = {l: [] for l in LABELS}
    for row in ds:
        lab = names[row["label"]].lower()
        if lab in by_label:
            by_label[lab].append(row["text"][:1500])      # lange Klauseln kuerzen
    rng = random.Random(seed)
    val, test = [], []
    for lab, texts in by_label.items():
        rng.shuffle(texts)
        val += [{"input": t, "label": lab} for t in texts[:n_val_per_label]]
        test += [{"input": t, "label": lab}
                 for t in texts[n_val_per_label:n_val_per_label + n_test_per_label]]
    os.makedirs(DATA_DIR, exist_ok=True)
    for split, rows in (("val", val), ("test", test)):
        rng.shuffle(rows)
        with open(os.path.join(DATA_DIR, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(split, len(rows), Counter(r["label"] for r in rows))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    {"build-data": build_data, "baselines": run_baselines}[cmd]()
