import sounddevice as sd

devices = [1, 5, 9, 22]

for device in devices:
    info = sd.query_devices(device)
    print("\nDEVICE:", device, "-", info["name"])

    for rate in [16000, 22050, 44100, 48000]:
        try:
            sd.check_input_settings(
                device=device,
                channels=1,
                dtype="float32",
                samplerate=rate
            )
            print(" ", rate, "Hz: SUPPORTED")
        except Exception:
            print(" ", rate, "Hz: NOT SUPPORTED")
