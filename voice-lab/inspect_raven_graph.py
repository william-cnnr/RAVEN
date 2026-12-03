import onnx

path = r"D:\RAVEN\voice-lab\models\raven.onnx"
model = onnx.load(path)

print("========== 15 NODE TERAKHIR ==========")
for node in model.graph.node[-15:]:
    print(
        f"OP: {node.op_type} | "
        f"NAME: {node.name} | "
        f"INPUT: {list(node.input)} | "
        f"OUTPUT: {list(node.output)}"
    )

print("\n========== BOBOT MODEL ==========")
for initializer in model.graph.initializer:
    print(
        f"Name: {initializer.name} | "
        f"Shape: {list(initializer.dims)}"
    )
