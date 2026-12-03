import onnx

path = "D:/RAVEN/voice-lab/models/raven.onnx"
model = onnx.load(path)

print("=== INITIALIZER ONNX ===")
for item in model.graph.initializer:
    print(item.name, list(item.dims))
