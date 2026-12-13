"""Вимірювання: периферія (локально) проти сервера (окремий процес, HTTP).

Запуск з кореня репозиторію:
    python ai/bench.py edge   float32|int8     # виконання на пристрої
    python ai/bench.py server float32|int8     # сервер: окремий процес + HTTP
Кожен запуск дописує один рядок у results/inference.csv.
Канал сервера моделюється: net_ms = 8·S/UPLINK + RTT (формула 2 методички).
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np
import psutil

from detect import Detector, sample

N, WARMUP = 200, 20                       # вимірювані кадри і прогрів (відкидається)
EDGE_THREADS = int(os.environ.get("EDGE_THREADS", "1"))   # периферія: 1 потік
SERVER_THREADS = os.cpu_count()           # сервер: усі ядра
PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
UPLINK_KBPS = 1000                        # вихідна швидкість каналу, кбіт/с
RTT_MS = 20                               # час проходження сигналу туди й назад, мс
JPEG_QUALITY = 85
SIZE = (1280, 720)                        # розмір кадру, як у конвеєрі
OUT = Path("results/inference.csv")
COLS = ["place", "model", "threads", "n", "pre_ms", "model_ms", "post_ms",
        "net_ms", "med_ms", "p95_ms", "mem_mb", "cpu", "frame_kb"]


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def cpu_s():
    t = psutil.Process().cpu_times()
    return t.user + t.system


def step(det, frame):
    """Один кадр: час підготовки, моделі й постобробки, мс."""
    t0 = time.perf_counter()
    x = det.pre(frame)
    t1 = time.perf_counter()
    out = det.infer(x)
    t2 = time.perf_counter()
    det.post(out)
    t3 = time.perf_counter()
    return (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3


def serve(model):
    """Сервер виводу: приймає JPEG, повертає час етапів, пам'ять і CPU процесу."""
    base = rss_mb()
    det = Detector(model, SERVER_THREADS)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"ok": True})

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/quit":
                self.reply({})
                threading.Thread(target=self.server.shutdown).start()
                return
            t0 = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            decode = (time.perf_counter() - t0) * 1e3
            pre, mod, post = step(det, frame)
            self.reply({"pre_ms": decode + pre, "model_ms": mod, "post_ms": post,
                        "rss_mb": rss_mb() - base, "cpu_s": cpu_s()})

    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


def load_frames():
    frames = []
    for f in sample(N + WARMUP):
        if (f.shape[1], f.shape[0]) != SIZE:
            f = cv2.resize(f, SIZE, interpolation=cv2.INTER_AREA)
        frames.append(f)
    return frames


def measure_edge(model):
    frames = load_frames()
    base = rss_mb()                       # ріст пам'яті рахуємо від цього рівня
    det = Detector(model, EDGE_THREADS)
    for f in frames[:WARMUP]:
        step(det, f)
    c0, w0 = cpu_s(), time.perf_counter()
    rows = [step(det, f) for f in frames[WARMUP:]]
    cpu = (cpu_s() - c0) / (time.perf_counter() - w0)
    mem = rss_mb() - base
    pre, mod, post = zip(*rows)
    return dict(threads=EDGE_THREADS, pre=pre, mod=mod, post=post,
                net=[0.0] * N, total=[sum(r) for r in rows],
                mem=mem, cpu=cpu, kb=0.0)


def call(frame):
    """Клієнт: стиснення JPEG, запит до сервера; повертає розмір, час, відповідь."""
    t0 = time.perf_counter()
    data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes()
    enc = (time.perf_counter() - t0) * 1e3
    req = urllib.request.Request(URL + "/detect", data=data, method="POST")
    with urllib.request.urlopen(req) as r:
        reply = json.load(r)
    return len(data), enc, reply, time.perf_counter()


def measure_server(model):
    frames = load_frames()
    proc = subprocess.Popen([sys.executable, __file__, "serve", model])
    try:
        for _ in range(60):               # очікуємо готовності сервера
            try:
                urllib.request.urlopen(URL, timeout=1).read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("Сервер не запустився")
        for f in frames[:WARMUP]:
            _, _, reply, w0 = call(f)
        c0 = reply["cpu_s"]
        res = [call(f) for f in frames[WARMUP:]]
        w1, c1 = res[-1][3], res[-1][2]["cpu_s"]
        cpu = (c1 - c0) / (w1 - w0)
        mem = res[-1][2]["rss_mb"]
        urllib.request.urlopen(urllib.request.Request(URL + "/quit", data=b"", method="POST"))
    finally:
        proc.wait(timeout=15)
    sizes = [r[0] for r in res]
    pre = [r[1] + r[2]["pre_ms"] for r in res]          # JPEG на клієнті + декодування й підготовка
    mod = [r[2]["model_ms"] for r in res]
    post = [r[2]["post_ms"] for r in res]
    net = [8 * s / UPLINK_KBPS + RTT_MS for s in sizes]  # 8·S/C + RTT, мс
    total = [a + b + c + d for a, b, c, d in zip(pre, mod, post, net)]
    return dict(threads=SERVER_THREADS, pre=pre, mod=mod, post=post, net=net,
                total=total, mem=mem, cpu=cpu, kb=float(np.mean(sizes)) / 1000)


def main():
    if sys.argv[1] == "serve":
        return serve(sys.argv[2])
    place, model = sys.argv[1], sys.argv[2]
    r = measure_edge(model) if place == "edge" else measure_server(model)
    row = {"place": place, "model": model, "threads": r["threads"], "n": N,
           "pre_ms": round(float(np.median(r["pre"])), 1),
           "model_ms": round(float(np.median(r["mod"])), 1),
           "post_ms": round(float(np.median(r["post"])), 1),
           "net_ms": round(float(np.median(r["net"])), 1),
           "med_ms": round(float(np.median(r["total"])), 1),
           "p95_ms": round(float(np.percentile(r["total"], 95)), 1),
           "mem_mb": round(r["mem"], 1), "cpu": round(r["cpu"], 2),
           "frame_kb": round(r["kb"], 1)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with OUT.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()