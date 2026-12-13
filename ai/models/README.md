# Модель виявлення людей

Використано готову модель SSD-MobileNet v1 з репозиторію ONNX Model Zoo; навчання не виконувалось.

| Параметр | Значення |
|---|---|
| Модель | SSD-MobileNet v1 (виявлення об’єктів, набір COCO) |
| Файл | `ai/models/ssd_mobilenet_v1_12.onnx` (у Git не додається) |
| Джерело | https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model |
| Адреса завантаження | https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/ssd-mobilenetv1/model/ssd_mobilenet_v1_12.onnx |
| Ліцензія | MIT (за переліком перевірених моделей у методичній вказівці; текст ліцензії — у каталозі моделі на GitHub) |
| SHA-256 | `b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058` |
| Розмір | 29,5 МБ |
| Набір операторів (opset) | 12 |
| Вхід | тензор uint8 розміру 1 × H × W × 3, колір RGB; подаємо 1 × 300 × 300 × 3 |
| Виходи | рамки виявлених об’єктів, класи, упевненість, кількість виявлень |
| Класи, які використовуємо | лише клас 1 — «людина» (person) набору COCO |
| Поріг упевненості | 0,3; підібрано на кадрах власного відео |

Рамки подано в частках кадру в порядку (y0, x0, y1, x1). Точні імена й форми входу та виходів виводить `python ai/detect.py`.

Варіант int8 (`ai/models/ssd_mobilenet_v1_12_int8.onnx`) створює `ai/quantize.py` статичним квантуванням згорток після навчання, калібрування — на 100 кадрах власного відео; у Git цей файл також не додається.