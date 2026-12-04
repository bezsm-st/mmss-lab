"""Графік залежності затримки й втрат від навантаження.

Запуск з кореня репозиторію:  python smart/plot.py
Вхід: results/load.csv; вихід: results/latency.png
"""
import csv

import matplotlib
matplotlib.use("Agg")              # без вікна — одразу у файл
import matplotlib.pyplot as plt  # noqa: E402

STEP = 30      # тривалість ступеня, с (як у loadtest.sh)
THETA = 340    # пропускна здатність шлюзу, повідомлень/с (розділ «Навантаження»)

with open("results/load.csv", encoding="utf-8") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: float(r["rate"]))
rate = [round(float(r["rate"]), -1) for r in rows]      # номінальне λ
received = [float(r["received"]) for r in rows]
# ε*: частка втрат від номінального N_над = λ · T (враховує втрату хвоста)
loss_nom = [100 * (1 - n / (lam * STEP)) for n, lam in zip(received, rate)]

fig, ax = plt.subplots(figsize=(7.5, 4.2))
h1, = ax.plot(rate, [float(r["lat_mean_ms"]) for r in rows], "o-",
              label="середня затримка")
h2, = ax.plot(rate, [float(r["lat_p95_ms"]) for r in rows], "s--",
              label="95-й процентиль")
ax.axvline(THETA, color="gray", linestyle="--", linewidth=1)
ax.text(THETA + 15, 0.04, f"Θ ≈ {THETA}", color="gray",
        transform=ax.get_xaxis_transform())
ax.set_xlabel("Навантаження λ, повідомлень/с")
ax.set_ylabel("Затримка доставки, мс")
ax.set_yscale("log")
ax.grid(True, which="both", alpha=0.3)
loss = ax.twinx()                  # друга вісь — частка втрат
h3, = loss.plot(rate, [100 * float(r["loss"]) for r in rows], "^:",
                color="lightcoral", label="ε за номерами (занижена)")
h4, = loss.plot(rate, loss_nom, "v-", color="tab:red",
                label="ε* від номінального N_над")
loss.set_ylabel("Частка втрат, %")
ax.legend(handles=[h1, h2, h3, h4], loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig("results/latency.png", dpi=150)
print("Графік: results/latency.png")