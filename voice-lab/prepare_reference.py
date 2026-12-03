import librosa
import soundfile as sf

source = r"D:\RAVEN\voice-lab\references\ultron_voice.mp3"
target = r"D:\RAVEN\voice-lab\references\ultron_reference.wav"

audio, sr = librosa.load(source, sr=24000, mono=True)
sf.write(target, audio, 24000)

print("Konversi berhasil")
print("File:", target)
print("Durasi:", round(len(audio) / 24000, 2), "detik")
