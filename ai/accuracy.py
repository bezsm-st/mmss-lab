"""Точність підрахунку людей: float32 проти int8 на 30 розмічених кадрах.

Запуск з кореня репозиторію:  python ai/accuracy.py
1-й запуск: зберігає 30 кадрів у data/eval/ і створює results/labels.csv
            (колонка people порожня — її заповнюють вручну до перегляду відповідей моделі).
2-й запуск (після розмітки): рахує results/accuracy.csv.
Метрики: acc — частка кадрів із |відповідь − розмітка| ≤ 1; mae — середня абсолютна
похибка; agree — частка кадрів, де кількість людей збігається з float32.
"""
import csv
from pathlib import Path

import cv2

from detect import Detector, sample

EVAL = Path("data/eval")
LABELS = Path("results/labels.csv")
OUT = Path("results/accuracy.csv")
FRAMES = 30
TOLERANCE = 1                      # допустима похибка, осіб


def prepare():
    """Зберігає кадри для розмітки і створює порожній шаблон розмітки."""
    EVAL.mkdir(parents=True, exist_ok=True)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, frame in enumerate(sample(FRAMES, shift=0.0), start=1):
        name = f"eval_{i:02d}.jpg"
        cv2.imwrite(str(EVAL / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"frame": name, "people": ""})
    with LABELS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "people"])
        w.writeheader()
        w.writerows(rows)
    print(f"Збережено {len(rows)} кадрів у {EVAL}. Заповніть колонку people у {LABELS}.")


def main():
    if not LABELS.exists():
        prepare()
        return
    with LABELS.open(encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    if any(not r["people"].strip() for r in labels):
        print(f"У {LABELS} є порожні значення people — розмітьте всі кадри.")
        return
    truth = [int(r["people"]) for r in labels]
    frames = [cv2.imread(str(EVAL / r["frame"])) for r in labels]
    counts = {}
    for variant in ("float32", "int8"):
        det = Detector(variant, 1)
        counts[variant] = [len(det(f)) for f in frames]
    rows = []
    for variant, c in counts.items():
        errs = [abs(a - b) for a, b in zip(c, truth)]
        rows.append({
            "model": variant, "frames": len(truth),
            "acc": round(sum(e <= TOLERANCE for e in errs) / len(errs), 3),
            "mae": round(sum(errs) / len(errs), 2),
            "agree": round(sum(a == b for a, b in zip(c, counts["float32"])) / len(c), 3)})
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "frames", "acc", "mae", "agree"])
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(row)
    print("\nкадр: розмітка / float32 / int8 (лише кадри з помилкою >1 або розбіжністю моделей)")
    for r, t, a, b in zip(labels, truth, counts["float32"], counts["int8"]):
        if abs(a - t) > TOLERANCE or abs(b - t) > TOLERANCE or a != b:
            print(f"  {r['frame']}: {t} / {a} / {b}")


if __name__ == "__main__":
    main()