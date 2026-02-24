import soundfile as sf
from datasets import load_dataset
import sys

def main():
    print("Loading VIVOS dataset sample (streaming)...", file=sys.stderr)
    try:
        ds = load_dataset("mozilla-foundation/common_voice_13_0", "vi", split="test", streaming=True)
        sample = next(iter(ds))
        audio = sample["audio"]
        
        sr = audio["sampling_rate"]
        audio_array = audio["array"]
        
        transcription = sample["sentence"]
        
        print(f"\nOriginal Ground Truth Text: {transcription}", file=sys.stderr)
        
        sf.write("sample_cv.wav", audio_array, sr)
        print("Saved sample to sample_cv.wav", file=sys.stderr)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
