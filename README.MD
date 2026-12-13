# Моніторинг мікроклімату будівлі з візуалізацією

Навчальний проєкт з дисципліни «Архітектури мультимедійних та смартсистем» (КПІ ім. Ігоря Сікорського). Лабораторні роботи 1–4 виконано для однієї предметної області (№ 4 із табл. 1 завдання).

## Система

Система збирає температуру, вологість та CO₂ з вузлів датчиків у приміщеннях будівлі, зберігає їх як часові ряди, показує поточний стан і графіки на веб-панелі та надсилає сповіщення, коли показник виходить за допустимі межі. Системою керує людина, а сама вона обладнанням не керує. На периферії модель ONNX рахує людей у кадрі камери, що дає оцінку зайнятості приміщення. Підсумковий архітектурний опис — у `docs/architecture.md`.

## Склад документації

| Файл | Зміст |
|---|---|
| `docs/architecture.md` | підсумковий опис: межі, подання, реєстр рішень, показники якості, компроміси, напрями досліджень, сценарій демонстрації (ЛР 4) |
| `docs/requirements.md` | призначення, класифікація, зацікавлені сторони, реєстр даних, FR, NFR, бюджет затримки (ЛР 1) |
| `docs/quality-scenarios.md` | два сценарії атрибутів якості з перевіркою (ЛР 1) |
| `docs/diagrams/` | три архітектурні подання: контекстне, компонентне, розгортання (`.mmd` та `.svg`) |
| `docs/adr/` | сім записів архітектурних рішень (0001–0007) |
| `docs/pipeline.md`, `docs/qoe.md` | конвеєр медіа, кодування, драбина HLS, QoE (ЛР 2) |
| `docs/telemetry.md`, `docs/deployment.md` | канал телеметрії MQTT, edge–cloud, розрив зв’язку, навантаження (ЛР 3) |
| `docs/inference.md` | модель ONNX на периферії, вимірювання, точність, компроміс (ЛР 4) |

## Склад коду і результатів

| Каталог | Зміст |
|---|---|
| `pipeline/` | конвеєр медіа: декодування, перетворення з моделлю, кодування, якість (ЛР 2, ЛР 4) |
| `stream/` | плеєр HLS (ЛР 2) |
| `smart/` | емулятор сенсорів, шлюз, підписник, `docker-compose.yml`, навантаження (ЛР 3) |
| `ai/` | модель, виведення, квантування, вимірювання, точність, підсумок (ЛР 4) |
| `results/` | таблиці вимірювань (`encoding*.csv`, `qoe.csv`, `load.csv`, `inference.csv`, `accuracy.csv`, `placement.csv`, `people.csv`) |

Відео, кадри й моделі в репозиторії не зберігаються (`data/`, `ai/models/*.onnx` у `.gitignore`).

## Запуск середовища

З кореня репозиторію (Windows, Git Bash):

```bash
source .venv/Scripts/activate
pip install -r ai/requirements.txt
```

Потрібен Python 3.12 або новіший. Для ЛР 3 також потрібен Docker.

## ЛР 4: модель на периферії

1. Завантажити модель і перевірити контрольну суму за `ai/models/README.md`.
2. Підготувати відео `data/room.mp4` (див. `docs/inference.md`, розділ «Модель»).
3. Запуск:

```bash
python ai/quantize.py                 # створює int8-модель
python pipeline/pipeline.py           # конвеєр із моделлю, results/people.csv
python ai/accuracy.py                 # потрібна розмітка results/labels.csv
python ai/summary.py                  # results/placement.csv і таблиця порівняння
```

Вимірювання розміщення (12 запусків із чергуванням):

```bash
rm -f results/inference.csv
for i in 1 2 3; do for place in edge server; do for model in float32 int8; do python ai/bench.py $place $model; done; done; done
```

## ЛР 3: канал телеметрії

```bash
COMPOSE_FILE=smart/docker-compose.yml docker compose up -d --build
```

Докладніше — `docs/deployment.md`.

## ЛР 2: конвеєр і HLS

Конвеєр бере відео з `data/source.mp4` (змінна `SRC` змінює вхід) і пише `results/encoding.csv` (для відео з людьми — `results/encoding_room.csv`). Плеєр — `stream/player.html`. Докладніше — `docs/pipeline.md`, `docs/qoe.md`.

## Як переглянути діаграми

1. Відкрити файли `docs/diagrams/*.svg` у браузері.
2. Або вставити вміст `.mmd` на [mermaid.live](https://mermaid.live).
3. Щоб перегенерувати SVG з джерела (потрібен Node.js 18+):

```bash
cd docs/diagrams
npx -y @mermaid-js/mermaid-cli -i context.mmd -o context.svg
npx -y @mermaid-js/mermaid-cli -i components.mmd -o components.svg
npx -y @mermaid-js/mermaid-cli -i deployment.mmd -o deployment.svg
```