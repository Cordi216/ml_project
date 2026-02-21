import soundfile as sf
import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration

audio_file = "marina (online-audio-converter.com).wav"
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")

waveform, sr = sf.read(audio_file)
if waveform.ndim > 1: waveform = waveform[:,0]
if sr != 16000: waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)

inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
with torch.no_grad(): preds = model.generate(inputs["input_features"])
text = processor.batch_decode(preds, skip_special_tokens=True)[0]

print(text)