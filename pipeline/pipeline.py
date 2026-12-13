"""Конвеєр «декодування — перетворення — кодування» і вимірювання якості.

Запуск з кореня репозиторію:  python pipeline/pipeline.py
Вхід:   data/room.mp4 (ЛР 4) або data/source.mp4 (ЛР 2) — змінна середовища SRC
Вихід:  data/reference.mkv, data/out/*.mp4, results/encoding_room.csv (або encoding.csv),
        results/people.csv (лише для відео з людьми)

У ЛР 4 в перетворення додано модель виявлення людей (ONNX Runtime):
кожен кадр отримує накладки ЛР 2 (мітка часу, смуга показників датчиків),
а на кадрах аналізу — ще й рамки людей та лічильник «people: n».
"""
import csv
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, "ai")          # щоб імпортувати ai/detect.py
from detect import Detector      # noqa: E402

SRC = Path(os.environ.get("SRC", "data/room.mp4"))
REF = Path("data/reference.mkv")   # еталон: перетворені кадри без втрат
OUT = Path("data/out")
# результати ЛР 2 (джерело-дашборд) не перезаписуємо
CSV_FILE = Path("results/encoding.csv" if SRC.name == "source.mp4"
                else "results/encoding_room.csv")
PEOPLE_CSV = Path("results/people.csv")

# Параметри перетворення — оберіть під свою предметну область
WIDTH, HEIGHT, FPS = 1280, 720, 10
SECONDS = 20                       # тривалість фрагмента для порівняння, с
DEPTH = 24                         # біт на піксель нестисненого кадру (BGR)
os.environ.setdefault("SVT_LOG", "1")   # без службових повідомлень SVT-AV1

# Параметри моделі (ЛР 4)
MODEL, THREADS = "float32", 1      # варіант моделі і кількість потоків (периферія)
ANALYSIS_FPS = 2                   # частота аналізу, кадр/с (бюджет 500 мс)
DETECTOR = Detector(MODEL, THREADS)
state = {"boxes": [], "rows": []}  # останні рамки і журнал підрахунку людей

# Алгоритмічні варіанти: назва, кодек, цільовий бітрейт
VARIANTS = [
    ("h264_100k", "h264", "100k"),
    ("h264_300k", "h264", "300k"),
    ("av1_100k", "av1", "100k"),
    ("av1_300k", "av1", "300k"),
]


def sensors(t):
    """Імітація показань датчика в коридорі в момент t, с."""
    temp = 20.5 + 1.0 * math.sin(t / 7)
    rh = 38 + 4 * math.sin(t / 5 + 1)
    co2 = 650 + 250 * math.sin(t / 6)
    return temp, rh, co2


def process(frame, t):
    """Перетворення одного кадру: виявлення людей, мітка часу, смуга датчиків."""
    # --- ЛР 4: аналіз моделлю на кожному (FPS // ANALYSIS_FPS)-му кадрі ---
    if round(t * FPS) % (FPS // ANALYSIS_FPS) == 0:
        start = time.perf_counter()
        state["boxes"] = DETECTOR(frame)            # кадр ще без накладок
        frame_ms = (time.perf_counter() - start) * 1000
        state["rows"].append({"t_s": round(t, 2), "people": len(state["boxes"]),
                              "frame_ms": round(frame_ms, 1)})
    for ymin, xmin, ymax, xmax in state["boxes"]:   # рамки нормовані: [0, 1]
        cv2.rectangle(frame, (int(xmin * WIDTH), int(ymin * HEIGHT)),
                      (int(xmax * WIDTH), int(ymax * HEIGHT)), (0, 255, 0), 2)
    cv2.putText(frame, f"people: {len(state['boxes'])}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)

    # --- ЛР 2: мітка часу і смуга з показниками датчиків ---
    temp, rh, co2 = sensors(t)
    cv2.putText(frame, f"{t:6.2f} s", (WIDTH - 230, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (255, 255, 255), 2, cv2.LINE_AA)
    bar = frame.copy()
    cv2.rectangle(bar, (0, HEIGHT - 60), (WIDTH, HEIGHT), (0, 0, 0), -1)
    frame = cv2.addWeighted(bar, 0.6, frame, 0.4, 0)
    # колір CO2 за порогами FR-02: до 800 зелений, 800-1000 жовтий, понад 1000 червоний (BGR)
    co2_color = (0, 200, 0) if co2 < 800 else (0, 200, 255) if co2 <= 1000 else (0, 0, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"Corridor 2F   T {temp:.1f} C   RH {rh:.0f} %", (20, HEIGHT - 20),
                font, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"CO2 {co2:.0f} ppm", (WIDTH - 330, HEIGHT - 20),
                font, 0.9, co2_color, 2, cv2.LINE_AA)
    return frame


def transform():
    """Декодування (OpenCV) → перетворення → еталон без втрат (FFmpeg)."""
    cap = cv2.VideoCapture(str(SRC))
    if not cap.isOpened():
        raise SystemExit(f"Не вдалося відкрити {SRC}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps < FPS:
        raise SystemExit(f"FPS = {FPS} більша за частоту джерела {src_fps}")
    step = src_fps / FPS           # скільки вхідних кадрів на один вихідний
    writer = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", str(REF)],
        stdin=subprocess.PIPE)
    index, frames, next_index = 0, 0, 0.0
    while frames < SECONDS * FPS:
        ok, frame = cap.read()                  # декодування
        if not ok:
            break
        index += 1
        if index - 1 < next_index:              # зменшення частоти кадрів
            continue
        next_index += step
        frame = cv2.resize(frame, (WIDTH, HEIGHT),
                           interpolation=cv2.INTER_AREA)
        writer.stdin.write(process(frame, frames / FPS).tobytes())
        frames += 1
    cap.release()
    writer.stdin.close()
    writer.wait()
    return frames


def av1_encoder():
    """Обирає наявний кодер AV1: SVT-AV1, а якщо його немає — libaom."""
    names = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                           capture_output=True, text=True).stdout
    if "libsvtav1" in names:
        return ["-c:v", "libsvtav1", "-preset", "8"]
    if "libaom-av1" in names:
        return ["-c:v", "libaom-av1", "-cpu-used", "6", "-row-mt", "1"]
    raise SystemExit("У збірці FFmpeg немає кодера AV1")


def encode(codec, bitrate, out):
    """Кодування еталона одним варіантом; повертає час кодування, с."""
    args = (["-c:v", "libx264", "-preset", "medium"] if codec == "h264"
            else av1_encoder())
    start = time.perf_counter()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(REF),
                    *args, "-b:v", bitrate, "-an", str(out)], check=True)
    return time.perf_counter() - start


def quality(out):
    """PSNR (дБ) і SSIM закодованого файлу відносно еталона засобами FFmpeg."""
    result = {}
    for name, pattern in (("psnr", r"average:(\S+)"), ("ssim", r"All:(\S+)")):
        cmd = ["ffmpeg", "-hide_banner", "-i", str(out), "-i", str(REF),
               "-lavfi", name, "-f", "null", "-"]
        log = subprocess.run(cmd, capture_output=True, text=True).stderr
        result[name] = float(re.findall(pattern, log)[-1])
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)
    frames = transform()
    # журнал підрахунку людей (ЛР 4)
    with PEOPLE_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["t_s", "people", "frame_ms"])
        w.writeheader()
        w.writerows(state["rows"])
    print(f"Підрахунок людей: {len(state['rows'])} кадрів аналізу -> {PEOPLE_CSV}")
    duration = frames / FPS
    raw_kbps = WIDTH * HEIGHT * FPS * DEPTH / 1000
    print(f"Еталон: {frames} кадрів, {duration:.1f} с, "
          f"{WIDTH}x{HEIGHT}, {FPS} кадр/с")
    rows = []
    for name, codec, bitrate in VARIANTS:
        out = OUT / f"{name}.mp4"
        seconds = encode(codec, bitrate, out)
        size = out.stat().st_size
        kbps = size * 8 / duration / 1000
        q = quality(out)
        rows.append({
            "variant": name, "codec": codec,
            "target_kbps": int(bitrate[:-1]), "size_kb": round(size / 1024),
            "actual_kbps": round(kbps), "compression": round(raw_kbps / kbps),
            "encode_s": round(seconds, 1),
            "psnr_db": round(q["psnr"], 2),
            "ssim": round(q["ssim"], 4)})
        print(rows[-1])
    with CSV_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Результати: {CSV_FILE}")


if __name__ == "__main__":
    main()