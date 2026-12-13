"""Статичне квантування int8 (формат QDQ) для моделі SSD-MobileNet v1.

Запуск з кореня репозиторію:  python ai/quantize.py
Вхід:   ai/models/ssd_mobilenet_v1_12.onnx
Вихід:  ai/models/ssd_mobilenet_v1_12_int8.onnx (у Git не потрапляє)
Калібрування: 100 кадрів відео зі зсувом 0.5 (інші кадри, ніж у вимірюваннях).
"""
import os

import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat,
                                      QuantType, quantize_static)

from detect import MODELS, Detector, sample

CALIB_FRAMES = 100


class Reader(CalibrationDataReader):
    """Віддає калібрувальні кадри в тому самому вигляді, що й під час роботи."""

    def __init__(self):
        det = Detector("float32", 1)
        name = ort.InferenceSession(MODELS["float32"]).get_inputs()[0].name
        self.batches = iter([{name: det.pre(frame)}
                             for frame in sample(CALIB_FRAMES, shift=0.5)])

    def get_next(self):
        return next(self.batches, None)


def main():
    src, dst = MODELS["float32"], MODELS["int8"]
    quantize_static(src, dst, Reader(),
                    quant_format=QuantFormat.QDQ,
                    op_types_to_quantize=["Conv"],
                    per_channel=False,
                    weight_type=QuantType.QInt8,
                    activation_type=QuantType.QUInt8)
    a, b = os.path.getsize(src) / 2**20, os.path.getsize(dst) / 2**20
    print(f"float32: {a:.1f} МіБ, int8: {b:.1f} МіБ, стиснення ×{a / b:.2f}")


if __name__ == "__main__":
    main()