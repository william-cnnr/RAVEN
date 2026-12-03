import torch

base = "D:/RAVEN/voice-lab/models/"

a = torch.load(base + "wakeword.pt", map_location="cpu", weights_only=False)
b = torch.load(base + "last.pt", map_location="cpu", weights_only=False)

print("=== INFORMASI CHECKPOINT ===")
for name, ckpt in [("wakeword.pt", a), ("last.pt", b)]:
    print(f"\n{name}")
    print("Step:", ckpt.get("step"))
    print("Frames:", ckpt.get("frames"))
    print("Version:", ckpt.get("version"))
    print("Word:", ckpt.get("config", {}).get("word"))
    print("Language:", ckpt.get("config", {}).get("language"))
    print("Best metrics:", ckpt.get("history", {}).get("best_metrics"))

print("\n=== PERBANDINGAN BOBOT ===")
for key in a["model"]:
    if key not in b["model"]:
        print("Tidak ditemukan di last.pt:", key)
        continue

    x = a["model"][key].float()
    y = b["model"][key].float()

    print(
        f"{key}:",
        "sama =", torch.equal(x, y),
        "selisih rata-rata =", round((x - y).abs().mean().item(), 8),
        "maksimum =", round((x - y).abs().max().item(), 8)
    )
