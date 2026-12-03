import onnx
import onnxruntime as ort
import numpy as np
from onnx import shape_inference

source = r"D:\RAVEN\voice-lab\models\raven.onnx"
temporary = r"D:\RAVEN\voice-lab\models\raven_debug.onnx"

model = onnx.load(source)
model = shape_inference.infer_shapes(model)

targets = [
    "/layer1/Gemm_output_0",
    "/layer_norm1/LayerNormalization_output_0",
    "/relu1/Relu_output_0",
    "/blocks.0/relu/Relu_output_0",
    "/blocks.1/layer_norm/LayerNormalization_output_0",
    "/blocks.1/relu/Relu_output_0",
    "/last_layer/Gemm_output_0",
    "output",
]

available = {}
for item in list(model.graph.value_info) + list(model.graph.output):
    available[item.name] = item

for name in targets:
    if name not in available:
        print("TIDAK DITEMUKAN:", name)
        continue
    model.graph.output.append(available[name])

onnx.save(model, temporary)

session = ort.InferenceSession(
    temporary,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

tests = {
    "FITUR NOL": np.zeros((1, 16, 96), dtype=np.float32),
    "FITUR KECIL": np.full((1, 16, 96), 0.01, dtype=np.float32),
    "FITUR ACAK": np.random.default_rng(42).normal(
        0, 0.1, (1, 16, 96)
    ).astype(np.float32),
}

print("\n========== AKTIVASI SETIAP LAYER ==========")

for test_name, features in tests.items():
    print(f"\n--- {test_name} ---")
    results = session.run(targets, {input_name: features})

    for name, values in zip(targets, results):
        values = np.asarray(values)
        print(
            f"{name}: "
            f"min={values.min():.6f}, "
            f"max={values.max():.6f}, "
            f"mean={values.mean():.6f}, "
            f"std={values.std():.6f}"
        )

print("\nPemeriksaan selesai. Model asli tidak diubah.")
