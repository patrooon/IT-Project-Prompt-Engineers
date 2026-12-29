import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from llm_utils import initialize_population, mutate_prompt, crossover_prompts, truncate_prompt, call_llm

folder = Path(r"C:\Users\user\Desktop\logo projekt")
# Datenpfade (13 Rohmerkmale + target)
TRAIN_DATA_PATH = folder / "train_raw.csv"
VAL_DATA_PATH = folder / "val_raw.csv" 
TEST_DATA_PATH = folder / "test_raw.csv"

POPULATION_SIZE = 4
GENERATIONS = 2
TOURNAMENT_SIZE = 3
CROSSOVER_PROB = 0.5
MUTATION_PROB = 0.5
MAX_LENGTH = 500
N_EVAL_VAL = 10
MAX_WORKERS = 4

FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"  
]

def row_to_features_str(row) -> str:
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

def predict_with_prompt(candidate_prompt: str, row) -> tuple[int, str]:
    feat_str = row_to_features_str(row)
    full_query = (
        f"{candidate_prompt.strip()}\n\n"
        f"Patientenmerkmale: {feat_str}\n"
        f"Hat der Patient eine Herzerkrankung? Antworte nur mit Ja oder Nein."
    )
    ans = call_llm(full_query, temperature=0.0, max_tokens=5).lower()
    if re.search(r"\bja\b", ans):
        return 1, "Ja"
    return 0, "Nein"

def evaluate_prompt(candidate_prompt: str, eval_df: pd.DataFrame) -> tuple[float, list[dict]]:
    correct = 0
    mistakes = []
    for _, row in eval_df.iterrows():
        y_true = int(row["target"])
        y_pred, pred_label = predict_with_prompt(candidate_prompt, row)
        if y_pred == y_true:
            correct += 1
        else:
            mistakes.append({
                "features": row_to_features_str(row),
                "pred_label": pred_label,
                "true_label": "Ja" if y_true == 1 else "Nein",
            })
    acc = correct / max(len(eval_df), 1)
    return acc, mistakes

def tournament_select(pop_scored: list[tuple[str, float, list[dict]]], k: int = TOURNAMENT_SIZE):
    contenders = random.sample(pop_scored, min(k, len(pop_scored)))
    return max(contenders, key=lambda item: item[1])

def run_evolution():
    random.seed(42)
    val_df = pd.read_csv(VAL_DATA_PATH).sample(n=min(N_EVAL_VAL, 45), random_state=42)
    test_df = pd.read_csv(TEST_DATA_PATH)

    # Startpopulation erzeugen 
    population = [truncate_prompt(p, MAX_LENGTH) for p in initialize_population(POPULATION_SIZE)]

    best_overall = ("", -1.0)

    for gen in range(1, GENERATIONS + 1):
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(evaluate_prompt, p, val_df) for p in population]
            results = [f.result() for f in futures]

        pop_scored = [
            (p, acc, mistakes) for p, (acc, mistakes) in zip(population, results)
        ]
        pop_scored.sort(key=lambda x: x[1], reverse=True)

        gen_best_prompt, gen_best_acc, _ = pop_scored[0]
        if gen_best_acc > best_overall[1]:
            best_overall = (gen_best_prompt, gen_best_acc)

        print(f"Generation {gen}/{GENERATIONS} | Beste Val-Accuracy: {gen_best_acc:.2%}")

        # Neue Population bilden (Elitismus: bester Prompt bleibt erhalten)
        next_pop = [gen_best_prompt]
        while len(next_pop) < POPULATION_SIZE:
            p1, s1, m1 = tournament_select(pop_scored)
            if random.random() < CROSSOVER_PROB and len(pop_scored) > 1:
                p2, s2, _ = tournament_select(pop_scored) 
                child = crossover_prompts(p1, p2, s1, s2)
            else:
                child = p1

            if random.random() < MUTATION_PROB:
                child = mutate_prompt(child)

            next_pop.append(truncate_prompt(child, MAX_LENGTH))

        population = next_pop

    best_prompt, best_val_acc = best_overall

    print(f"Generation {gen}/{GENERATIONS} | Beste Val-Accuracy: {gen_best_acc:.2%}", flush=True)

    test_df = pd.read_csv(TEST_DATA_PATH).head(10)
    test_acc, _ = evaluate_prompt(best_prompt, test_df)
    print("\n--- Fertig ---")
    print(f"Beste Val-Accuracy:  {best_val_acc:.2%}")
    print(f"Finale Test-Accuracy: {test_acc:.2%}")
    (folder / "best_prompt.txt").write_text(best_prompt, encoding="utf-8")
    print("Bester Prompt gespeichert unter:", folder / "best_prompt.txt")

if __name__ == "__main__":
    run_evolution()
