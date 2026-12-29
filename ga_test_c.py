"""Mini-GA (Person C) v3: wechselnde Train-Stichprobe, Start mit bekannten guten Prompts, Schwellenwert-Mutation."""
import csv, os, random, statistics
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from llm_utils import (initialize_population, mutate_prompt, mutate_with_feedback, mutate_threshold,
                       crossover_prompts, truncate_prompt, is_duplicate)
import fitness
from fitness import evaluate_detailed, cached_call, parse_label, macro_f1, FORMAT_WEIGHT

# ---------------- Parameter
POP_SIZE = 8
GENERATIONS = 8
TOURNAMENT_K = 3
P_CROSSOVER = 0.5
P_MUTATION = 0.9
P_FEEDBACK = 0.6          # Mutation mit Fehlerbeispielen
P_THRESHOLD = 0.25        # Schwellenwert-Mutation; Rest = blinde Mutation
ELITE = 1
N_GEN_SAMPLE = 60         # Train-Patienten pro Generation (wechselt jede Generation)
CHECK_SPLIT, N_CHECK = "val", 45
MAX_WORKERS = 2
MAX_LENGTH = 700
START_PROMPT_FILE = "start_prompt.txt"   # bester Prompt aus dem letzten Lauf
SEED_WITH_BASELINE = True
RUN_TEST = False
SEED = 42

fitness.SPLIT_SIZES.update({"train": None, CHECK_SPLIT: N_CHECK, "test": 46})   # None = alle Zeilen


def evaluate_on(prompt, examples):
    """Wie evaluate_detailed, aber auf einer vorgegebenen Beispielliste."""
    golds, preds, fmt_ok, mistakes = [], [], 0, []
    for ex in examples:
        pred, ok = parse_label(cached_call(prompt, ex["input"]))
        golds.append(ex["label"]); preds.append(pred); fmt_ok += ok
        if pred != ex["label"]:
            mistakes.append({"features": ex["features"],
                             "pred_label": pred.capitalize() if pred else "?",
                             "true_label": ex["label"].capitalize()})
    n = len(examples)
    acc = sum(g == p for g, p in zip(golds, preds)) / n
    fmt = fmt_ok / n
    return {"fitness": (1 - FORMAT_WEIGHT) * acc + FORMAT_WEIGHT * fmt,
            "accuracy": acc, "macro_f1": macro_f1(golds, preds),
            "pred_ja_share": sum(p == "ja" for p in preds) / n, "mistakes": mistakes}


def tournament(scored, k=TOURNAMENT_K):
    return max(random.sample(scored, min(k, len(scored))), key=lambda x: x[1])


def plot_history(history, path="konvergenz.png"):
    g = [h["gen"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(g, [h["best"] for h in history], marker="o", label="best (train-Stichprobe)")
    plt.plot(g, [h["mean"] for h in history], marker="o", label="mean (train-Stichprobe)")
    plt.plot(g, [h["worst"] for h in history], marker="o", label="worst (train-Stichprobe)")
    plt.plot(g, [h["val_best"] for h in history], marker="s", linestyle="--", label="bester Prompt auf val")
    plt.axhline(0.55, color="gray", linestyle=":", label="Raten (50 % Acc.)")
    plt.xlabel("Generation"); plt.ylabel("Fitness")
    plt.title("Konvergenz des Mini-GA v3")
    plt.legend(loc="lower right", fontsize=8); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def make_child(scored):
    p1, s1, i1 = tournament(scored)
    child = p1
    if random.random() < P_CROSSOVER and len(scored) > 1:
        for _ in range(5):                       # zwei verschiedene Eltern erzwingen
            p2, s2, _ = tournament(scored)
            if p2 != p1:
                child = crossover_prompts(p1, p2, s1, s2)
                break
    if random.random() < P_MUTATION or child == p1:
        r = random.random()
        if r < P_FEEDBACK:
            child = mutate_with_feedback(child, i1["mistakes"], i1["pred_ja_share"])
        elif r < P_FEEDBACK + P_THRESHOLD:
            child = mutate_threshold(child)
        else:
            child = mutate_prompt(child)
    return truncate_prompt(child, MAX_LENGTH)


def main():
    random.seed(SEED)
    train_all = list(fitness.load_split("train"))
    print(f"Train: {len(train_all)} Patienten, pro Generation {N_GEN_SAMPLE} zufällige", flush=True)

    seeds = []
    if SEED_WITH_BASELINE:
        seeds.append(fitness.BASELINES["manual"])
    if os.path.exists(START_PROMPT_FILE):
        seeds.append(open(START_PROMPT_FILE, encoding="utf-8").read().strip())
    population = seeds + [truncate_prompt(p, MAX_LENGTH)
                          for p in initialize_population(POP_SIZE - len(seeds))]

    log = open("ga_log.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log, delimiter=";")
    writer.writerow(["generation", "rank", "score", "ja_share", "prompt"])

    best_overall = ("", -1.0, -1.0)
    first_best, history = None, []

    for gen in range(1, GENERATIONS + 1):
        sample = random.Random(1000 + gen).sample(train_all, min(N_GEN_SAMPLE, len(train_all)))
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            infos = list(ex.map(lambda p: evaluate_on(p, sample), population))
        scored = sorted([(p, i["fitness"], i) for p, i in zip(population, infos)],
                        key=lambda x: x[1], reverse=True)
        scores = [s for _, s, _ in scored]

        for rank, (p, s, i) in enumerate(scored, 1):
            writer.writerow([gen, rank, f"{s:.3f}", f"{i['pred_ja_share']:.2f}", p.replace("\n", " / ")])
        log.flush()

        top_p, top_s, _ = scored[0]
        val_best = evaluate_detailed(top_p, CHECK_SPLIT)["fitness"]
        if gen == 1:
            first_best = (top_p, top_s, val_best)
        if val_best > best_overall[1]:
            best_overall = (top_p, val_best, top_s)

        history.append({"gen": gen, "best": top_s, "mean": statistics.mean(scores),
                        "worst": min(scores), "val_best": val_best})
        print(f"Gen {gen}/{GENERATIONS} | train best {top_s:.3f} mean {history[-1]['mean']:.3f} "
              f"worst {min(scores):.3f} | val(best) {val_best:.3f}", flush=True)
        plot_history(history)

        next_pop = [p for p, _, _ in scored[:ELITE]]
        attempts = 0
        while len(next_pop) < POP_SIZE and attempts < POP_SIZE * 6:
            attempts += 1
            child = make_child(scored)
            if not is_duplicate(child, next_pop):
                next_pop.append(child)
        while len(next_pop) < POP_SIZE:
            next_pop.append(mutate_prompt(next_pop[0]))
        population = next_pop

    log.close()
    open("best_prompt.txt", "w", encoding="utf-8").write(best_overall[0])
    open("best_prompt_gen1.txt", "w", encoding="utf-8").write(first_best[0])
    print(f"\nGen 1 bester:   train {first_best[1]:.3f} | val {first_best[2]:.3f}")
    print(f"Bester gesamt:  train {best_overall[2]:.3f} | val {best_overall[1]:.3f}")
    print("Gespeichert: best_prompt.txt, best_prompt_gen1.txt, ga_log.csv, konvergenz.png")
    if RUN_TEST:
        res = evaluate_detailed(best_overall[0], "test"); res.pop("mistakes", None)
        print("Test:", res)


if __name__ == "__main__":
    main()