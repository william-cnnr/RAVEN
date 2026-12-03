import onnx
import onnxruntime as ort
import numpy as np
from onnx import numpy_helper

path = r"D:\RAVEN\voice-lab\models\raven_debug.onnx"
model = onnx.load(path)

weights = {}
for item in model.graph.initializer:
    weights[item.name] = numpy_helper.to_array(item)

session = ort.InferenceSession(
    path,
    providers=["CPUExecutionProvider"]
)

features = np.zeros((1, 16, 96), dtype=np.float32)
input_name = session.get_inputs()[0].name

hidden_name = "/blocks.1/relu/Relu_output_0"
hidden = session.run(
    [hidden_name],
    {input_name: features}
)[0].flatten()

weight = weights["last_layer.weight"].flatten()
bias = float(weights["last_layer.bias"].flatten()[0])

contributions = hidden * weight

print("========== KONTRIBUSI LAYER TERAKHIR ==========")
print("Bias terakhir:", bias)
print("Jumlah kontribusi:", contributions.sum())
print("Total sebelum sigmoid:", contributions.sum() + bias)

print("\n10 KONTRIBUSI POSITIF TERBESAR:")
for i in np.argsort(contributions)[-10:][::-1]:
    print(
        f"Neuron {i:02d} | "
        f"Aktivasi={hidden[i]:.6f} | "
        f"Bobot={weight[i]:.6f} | "
        f"Kontribusi={contributions[i]:.6f}"
    )

print("\n10 KONTRIBUSI NEGATIF TERBESAR:")
for i in np.argsort(contributions)[:10]:
    print(
        f"Neuron {i:02d} | "
        f"Aktivasi={hidden[i]:.6f} | "
        f"Bobot={weight[i]:.6f} | "
        f"Kontribusi={contributions[i]:.6f}"
    )

print("\n========== ATRIBUT GEMM TERAKHIR ==========")
for node in model.graph.node:
    if node.name == "/last_layer/Gemm":
        for attr in node.attribute:
            print(attr.name, onnx.helper.get_attribute_value(attr))
