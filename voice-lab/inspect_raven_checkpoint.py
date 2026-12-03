import torch

for filename in ["wakeword.pt", "last.pt"]:
    path = f"D:/RAVEN/voice-lab/models/{filename}"

    print(f"\n========== {filename} ==========")

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print("Tipe:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Key:", list(checkpoint.keys()))

        for key, value in checkpoint.items():
            if isinstance(value, dict):
                print(f"\n{key}:")
                for name, tensor in list(value.items())[:5]:
                    if isinstance(tensor, torch.Tensor):
                        print(name, tuple(tensor.shape))
                    else:
                        print(name, type(tensor))
            elif isinstance(value, torch.Tensor):
                print(key, tuple(value.shape))
            else:
                print(key, type(value))
