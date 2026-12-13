"""Підсумок розміщення: усереднення трьох проходів, довірчі інтервали, Парето-домінування.

Запуск з кореня репозиторію:  python ai/summary.py
Вхід:   results/inference.csv, results/accuracy.csv
Вихід:  results/placement.csv і таблиця Markdown у консолі.
"""
import csv
import math
import statistics
from pathlib import Path

INF = Path("results/inference.csv")
ACC = Path("results/accuracy.csv")
OUT = Path("results/placement.csv")
BUDGET_MS = 500                  # бюджет кадру при частоті аналізу 2 кадр/с
RTT_MS = 20                      # має збігатися з bench.py
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
        7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}   # t-квантилі для 95 % ДІ


def mean_ci(values):
    """Середнє і напівширина 95 % довірчого інтервалу x̄ ± t·s/√n."""
    n = len(values)
    half = T975[n] * statistics.stdev(values) / math.sqrt(n) if n > 1 else 0.0
    return statistics.mean(values), half


def dominated(a, others):
    """a домінується, якщо є варіант не гірший за всіма критеріями і кращий хоча б за одним."""
    return any(all(x <= y for x, y in zip(o, a)) and any(x < y for x, y in zip(o, a))
               for o in others)


def main():
    runs = {}
    with INF.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            runs.setdefault((r["place"], r["model"]), []).append(r)
    with ACC.open(encoding="utf-8") as f:
        acc = {r["model"]: float(r["acc"]) for r in csv.DictReader(f)}

    rows, calc = [], {}
    for (place, model), rs in runs.items():
        med, med_ci = mean_ci([float(r["med_ms"]) for r in rs])
        p95, p95_ci = mean_ci([float(r["p95_ms"]) for r in rs])
        calc[(place, model)] = statistics.mean(
            float(r["pre_ms"]) + float(r["model_ms"]) + float(r["post_ms"]) for r in rs)
        rows.append({
            "place": place, "model": model, "runs": len(rs), "acc": acc[model],
            "med_ms": round(med, 1), "med_ci": round(med_ci, 1),
            "p95_ms": round(p95, 1), "p95_ci": round(p95_ci, 1),
            "mem_mb": round(statistics.mean(float(r["mem_mb"]) for r in rs), 1),
            "cpu": round(statistics.mean(float(r["cpu"]) for r in rs), 2),
            "frame_kb": round(statistics.mean(float(r["frame_kb"]) for r in rs), 1)})

    vec = {(r["place"], r["model"]): (-r["acc"], r["p95_ms"], r["mem_mb"], r["cpu"])
           for r in rows}
    for r in rows:
        key = (r["place"], r["model"])
        r["fits_budget"] = "так" if r["p95_ms"] <= BUDGET_MS else "ні"
        r["pareto"] = "ні" if dominated(vec[key], [v for k, v in vec.items() if k != key]) else "так"

    order = {"edge": 0, "server": 1}
    rows.sort(key=lambda r: (order[r["place"]], r["model"]))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("| Розміщення | Модель | acc | медіана, мс (±ДІ) | p95, мс (±ДІ) | пам'ять, МіБ | CPU, ядер | кадр, кБ | у бюджет | Парето |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['place']} | {r['model']} | {r['acc']} | {r['med_ms']} ± {r['med_ci']} | "
              f"{r['p95_ms']} ± {r['p95_ci']} | {r['mem_mb']} | {r['cpu']} | {r['frame_kb']} | "
              f"{r['fits_budget']} | {r['pareto']} |")

    print("\nМінімальна швидкість каналу C*, за якої сервер швидший за периферію (формула 3):")
    for model in ("float32", "int8"):
        t_loc = next(r["med_ms"] for r in rows if r["place"] == "edge" and r["model"] == model)
        t_ser = calc[("server", model)]
        kb = next(r["frame_kb"] for r in rows if r["place"] == "server" and r["model"] == model)
        denom = t_loc - t_ser - RTT_MS
        if denom > 0:
            print(f"  {model}: C* = {8000 * kb / denom:.0f} кбіт/с (t_лок={t_loc}, t_сер={t_ser:.1f}, RTT={RTT_MS})")
        else:
            print(f"  {model}: C* не існує (t_лок={t_loc} ≤ t_сер+RTT={t_ser + RTT_MS:.1f} мс)")


if __name__ == "__main__":
    main()