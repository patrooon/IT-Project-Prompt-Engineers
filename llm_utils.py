import re
import time
import random
import ollama


MODEL = "llama3.1:8b"   # exakt wie in "ollama list"

# ============================================================== AUFGABE (Herzerkrankung)
LABELS = ["ja", "nein"]

FEATURE_INFO = (
    "age (Alter), sex (1=männlich, 0=weiblich), cp (Brustschmerztyp 1-4, 4=asymptomatisch), "
    "trestbps (Ruheblutdruck), chol (Cholesterin), fbs (Nüchternblutzucker >120: 1/0), "
    "restecg (Ruhe-EKG 0-2), thalach (maximale Herzfrequenz), exang (belastungsinduzierte Angina 1/0), "
    "oldpeak (ST-Senkung), slope (ST-Steigung 1-3), ca (Anzahl verengter Hauptgefäße 0-3), "
    "thal (Thalassämie-Test: 3=normal, 6=fester Defekt, 7=reversibler Defekt)"
)

TASK = ("Das Sprachmodell bekommt die 13 Messwerte eines Patienten (UCI Heart Disease) "
        f"in dieser Reihenfolge: {FEATURE_INFO}. Es soll entscheiden, ob eine Herzerkrankung vorliegt.")

FORMAT_SUFFIX = " Antworte ausschließlich mit Ja oder Nein, ohne Erklärung."

OUTPUT_RULE = ("Schreibe die Anweisung auf Deutsch. Sie muss dem Modell helfen, anhand der Messwerte "
               "selbst zu entscheiden (keine Liste von Prüfaufgaben). Sie muss verlangen, dass NUR mit "
               "'Ja' oder 'Nein' geantwortet wird. Binäre Merkmale (sex, fbs, exang) haben nur die Werte 0 oder 1. "
               "Die Messwerte kommen ohne Namen in genau dieser Reihenfolge: age, sex, cp, trestbps, chol, "
               "fbs, restecg, thalach, exang, oldpeak, slope, ca, thal. Die Anweisung soll diese Reihenfolge nennen. "
               "Nenne keine konkreten Patientenwerte als Platzhalter. "
               "Gib NUR den Text der Anweisung aus, ohne Einleitung, ohne Erklärung und ohne "
               "Anführungszeichen. Maximal 80 Wörter.")

PERSONAS = ["Kardiologe", "Notarzt", "erfahrene Krankenschwester", "Medizinstatistiker",
            "Hausarzt", "Medizinstudent im Examen"]
STYLES = ["sachlich und knapp", "persönlich angesprochen (Du-Form)",
          "als nummerierte Checkliste", "mit einer kurzen Beispielüberlegung",
          "streng regelbasiert"]
LENGTHS = ["sehr kurz (ca. 30 Wörter)", "mittel (ca. 60 Wörter)", "ausführlich (ca. 80 Wörter)"]

MUTATIONS = {
    "rephrase":       "Formuliere diese Anweisung um, ohne den Inhalt zu verändern.",
    "add_rule":       "Füge genau eine zusätzliche medizinische Entscheidungsregel hinzu (z. B. zu cp, thalach, oldpeak, ca oder thal).",
    "add_example":    "Ergänze ein kurzes Beispiel mit Beispielwerten und der richtigen Antwort (Ja oder Nein).",
    "shorten":        "Kürze die Anweisung um etwa die Hälfte, ohne wichtige Informationen zu verlieren.",
    "sharpen_format": "Schärfe die Format-Anweisung: Das Modell soll ausschließlich mit 'Ja' oder 'Nein' antworten.",
}

# ============================================================== API-Wrapper
def call_llm(prompt: str, temperature: float = 0.2, max_tokens: int = 400, retries: int = 3) -> str:
    """Freie Textgenerierung (Initialisierung, Mutation, Crossover, Vorhersage im alten Skript)."""
    for attempt in range(retries):
        try:
            resp = ollama.generate(
                model=MODEL,
                prompt=prompt,
                options={"temperature": temperature, "num_predict": max_tokens},
            )
            return resp["response"].strip()
        except Exception as exc:
            print(f"LLM-Fehler (Versuch {attempt + 1}/{retries}): {exc}")
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return ""


def llm_call(system_prompt: str, user_input: str, temperature: float = 0.0,
             max_tokens: int = 30, retries: int = 3) -> str:
    """Schnittstelle für fitness.py (Person A): System-Prompt + Eingabe -> Antwort."""
    for attempt in range(retries):
        try:
            resp = ollama.chat(
                model=MODEL,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_input}],
                options={"temperature": temperature, "num_predict": max_tokens},
            )
            return resp["message"]["content"].strip()
        except Exception as exc:
            print(f"LLM-Fehler (Versuch {attempt + 1}/{retries}): {exc}")
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return ""

# ============================================================== Qualitätskontrollen
def _norm(p: str) -> str:
    return " ".join(p.lower().split())


def is_duplicate(prompt, population) -> bool:
    return _norm(prompt) in {_norm(p) for p in population}


def clean_prompt(text: str, max_length: int = 500) -> str:
    """Entfernt Einleitungen und Anführungszeichen, kürzt am Satzende."""
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if lines and re.match(r"^(hier ist|hier sind|here is|here's|sicher|gerne|natürlich|sure)",
                          lines[0].strip().lower()):
        lines = lines[1:]
    out = "\n".join(lines).strip().strip('"„“”\'`').strip()
    if len(out) > max_length:
        cut = out[:max_length]
        end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
        out = cut[:end + 1] if end > max_length * 0.5 else cut
    return out


def enforce_format(prompt: str) -> str:
    """Stellt sicher, dass der Prompt ausdrücklich die Ja/Nein-Antwort verlangt."""
    low = prompt.lower()
    if re.search(r"(nur|ausschließlich|ausschliesslich)[^.\n]{0,40}\bja\b[^.\n]{0,20}\bnein\b", low):
        return prompt
    return prompt.rstrip() + FORMAT_SUFFIX


def finalize(text: str, max_length: int = 500) -> str:
    """Säubern, kürzen (mit Platz für den Suffix), Format sicherstellen."""
    cleaned = clean_prompt(text, max_length - len(FORMAT_SUFFIX))
    return enforce_format(cleaned)


def truncate_prompt(prompt: str, max_length: int = 500) -> str:
    return finalize(prompt, max_length)


def extract_prompt(text: str) -> str:
    """Schneidet alles bis einschließlich 'Prompt:' ab, falls vorhanden."""
    idx = text.find("Prompt:")
    return text[idx + len("Prompt:"):].strip() if idx != -1 else text.strip()

# ============================================================== Operatoren
def initialize_population(n: int) -> list[str]:
    prompts, seen = [], []
    for i in range(n):
        persona = PERSONAS[i % len(PERSONAS)]
        style = STYLES[(i * 2) % len(STYLES)]
        length = LENGTHS[i % len(LENGTHS)]
        p = ""
        for _ in range(3):  # bis zu 3 Versuche gegen Duplikate
            p = finalize(call_llm(
                f"Schreibe eine Anweisung (System-Prompt) für ein Sprachmodell in der Rolle eines {persona}. "
                f"{TASK} Stil: {style}. Länge: {length}. {OUTPUT_RULE}", temperature=1.0))
            if p and not is_duplicate(p, seen):
                break
        seen.append(p)
        prompts.append(p)
    return prompts


def mutate_prompt(prompt: str) -> str:
    kind = random.choice(list(MUTATIONS))
    return finalize(call_llm(
        f"{MUTATIONS[kind]}\n\nAnweisung:\n{prompt}\n\n{OUTPUT_RULE}", temperature=0.7))


def crossover_prompts(prompt1: str, prompt2: str, score1: float, score2: float) -> str:
    return finalize(call_llm(
        "Hier sind zwei erfolgreiche Anweisungen [A] und [B]. "
        "Kombiniere ihre Stärken zu einer neuen Anweisung [C].\n\n"
        f"[A] (Score {score1:.0%}):\n{prompt1}\n\n[B] (Score {score2:.0%}):\n{prompt2}\n\n{OUTPUT_RULE}",
        temperature=0.7))


def mutate_with_feedback(prompt: str, mistakes: list, ja_share: float, n_each: int = 2) -> str:
    """Gezielte Mutation: Fehlerbeispiele aus beiden Richtungen plus Ja-Quote."""
    fp = [m for m in mistakes if m["pred_label"] == "Ja"]     # zu Unrecht Ja
    fn = [m for m in mistakes if m["pred_label"] == "Nein"]   # zu Unrecht Nein
    shown_fp = random.sample(fp, min(n_each, len(fp)))
    shown_fn = random.sample(fn, min(n_each, len(fn)))
    lines = [f"- Werte: {m['features']} | Modell sagte: Ja | richtig: Nein" for m in shown_fp]
    lines += [f"- Werte: {m['features']} | Modell sagte: Nein | richtig: Ja" for m in shown_fn]
    hint = ""
    if ja_share > 0.65:
        hint = (f"Das Modell antwortet bei {ja_share:.0%} der Patienten mit 'Ja', richtig wäre etwa die Hälfte. "
                "Die Anweisung muss klarer sagen, wann 'Nein' richtig ist. ")
    elif ja_share < 0.35:
        hint = (f"Das Modell antwortet nur bei {ja_share:.0%} der Patienten mit 'Ja', richtig wäre etwa die Hälfte. "
                "Die Anweisung muss klarer sagen, wann 'Ja' richtig ist. ")
    examples = "\n".join(lines) if lines else "(keine)"
    return finalize(call_llm(
        "Du verbesserst eine Anweisung für ein Sprachmodell, das Herzerkrankungen vorhersagt.\n"
        f"{TASK}\n\nAktuelle Anweisung:\n{prompt}\n\n"
        f"{hint}Bei diesen Patienten lag das Modell falsch:\n{examples}\n\n"
        "Verbessere die Anweisung so, dass beide Fehlerarten seltener werden, zum Beispiel durch "
        "konkrete Entscheidungsregeln mit Schwellenwerten (Brustschmerztyp, maximale Herzfrequenz, "
        "ST-Senkung, Gefäße, Thalassämie). Behalte die Messwert-Reihenfolge bei. "
        f"{OUTPUT_RULE}", temperature=0.7), max_length=700)


def mutate_threshold(prompt: str) -> str:
    """Feinjustierung: genau einen Schwellenwert bzw. eine Bedingung leicht ändern."""
    return finalize(call_llm(
        "Hier ist eine Anweisung mit Entscheidungsregeln für ein Sprachmodell.\n\n"
        f"{prompt}\n\n"
        "Ändere genau einen Zahlenwert oder genau eine Bedingung leicht (zum Beispiel 150 auf 140, "
        "'über 2' auf 'mindestens 1', oder 'oder' auf 'und'). Lass alles andere unverändert. "
        f"{OUTPUT_RULE}", temperature=0.7), max_length=700)

# ============================================================== Selbsttest
if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    print(f"=== Initialisierung ({n} Prompts) ===")
    pop = initialize_population(n)
    for i, p in enumerate(pop):
        print(f"\n[{i}] ({len(p)} Zeichen)\n{p}")

    print("\n=== Mutation (Prompt 0) ===")
    print(mutate_prompt(pop[0]))

    if len(pop) > 1:
        print("\n=== Crossover (Prompt 0 x 1) ===")
        print(crossover_prompts(pop[0], pop[1], 0.5, 0.6))

    print("\n=== Checks ===")
    print("Duplikate in Population:", len({_norm(p) for p in pop}) < len(pop))
    print("Alle <= 500 Zeichen:", all(len(p) <= 500 for p in pop))
    print("Alle verlangen Ja/Nein:", all(re.search(r"(nur|ausschließlich|ausschliesslich)", p.lower()) for p in pop))
