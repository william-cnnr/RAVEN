import torch
import onnx
import numpy as np
from onnx import numpy_helper

base = "D:/RAVEN/voice-lab/models/"

onnx_model = onnx.load(base + "raven.onnx")

onnx_weights = {
    item.name: numpy_helper.to_array(item)
    for item in onnx_model.graph.initializer
}

checkpoints = {
    "wakeword.pt": torch.load(
        base + "wakeword.pt",
        map_location="cpu",
        weights_only=False
    )["model"],
    "last.pt": torch.load(
        base + "last.pt",
        map_location="cpu",
        weights_only=False
    )["model"]
}

for checkpoint_name, state in checkpoints.items():
    print(f"\n========== ONNX vs {checkpoint_name} ==========")

    total_diff = 0
    compared = 0

    for name, tensor in state.items():
        if name not in onnx_weights:
            print("TIDAK DITEMUKAN:", name)
            continue

        torch_array = tensor.detach().cpu().numpy()
        onnx_array = onnx_weights[name]

        if torch_array.shape != onnx_array.shape:
            print("BENTUK BERBEDA:", name,
                  torch_array.shape, onnx_array.shape)
            continue

        diff = np.abs(torch_array - onnx_array)

        mean_diff = float(diff.mean())
        max_diff = float(diff.max())

        total_diff += mean_diff
        compared += 1

        print(
            f"{name}: mean={mean_diff:.10f}, "
            f"max={max_diff:.10f}"
        )

    if compared:
        print("RATA-RATA SELISIH:", total_diff / compared)
