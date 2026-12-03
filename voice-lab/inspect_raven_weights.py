import onnx
import numpy as np
from onnx import numpy_helper

path = r"D:\RAVEN\voice-lab\models\raven.onnx"
model = onnx.load(path)

print("========== STATISTIK BOBOT RAVEN ==========")

for item in model.graph.initializer:
    arr = numpy_helper.to_array(item).astype(np.float64)

    print(f"\n{item.name}")
    print("Shape :", arr.shape)
    print("Min   :", np.min(arr))
    print("Max   :", np.max(arr))
    print("Mean  :", np.mean(arr))
    print("Std   :", np.std(arr))

    if item.name in ["last_layer.bias", "last_layer.weight"]:
        print("Values:", arr.flatten().tolist())
