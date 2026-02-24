import argparse
import sys
import time
import torch
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wavfile
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

def main():
    parser = argparse.ArgumentParser(description="Vietnamese ASR with Moonshine (HuggingFace Unquantized)")
    parser.add_argument("--wav-file", type=str, help="Path to a .wav file to transcribe.")
    parser.add_argument("--record-seconds", type=int, default=10, help="Seconds to record if using microphone.")
    args = parser.parse_args()

    model_id = "UsefulSensors/moonshine-base-vi"
    print(f"Loading {model_id} via HuggingFace transformers...", file=sys.stderr)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", file=sys.stderr)
    
    # Load processor and model
    # We load it with torch.float32 for best accuracy, unquantized
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, 
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    sample_rate = 16000

    if args.wav_file:
        print(f"Reading file {args.wav_file}...", file=sys.stderr)
        sr, audio = wavfile.read(args.wav_file)
        
        # simple check for mono
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1) # mix to mono
            
        print(f"File loaded. Audio shape: {audio.shape}, Sample rate: {sr}", file=sys.stderr)
        audio = audio.astype(np.float32)

        # Basic normalizing bounds if the wav is 16bit PCM int
        if audio.max() > 1.0:
            audio = audio / 32768.0

        if sr != sample_rate:
            print("Warning: Moonshine expects 16000 Hz sample rate. Output could be malformed if the file is not 16KHz.", file=sys.stderr)
            
    else:
        print(f"Recording {args.record_seconds} seconds of audio...", file=sys.stderr)
        print("Please START SPEAKING NOW.", file=sys.stderr)
        audio = sd.rec(int(args.record_seconds * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()
        audio = audio.flatten()
        print("Recording complete! Starting transcription...", file=sys.stderr)
        
        # Save the audio file
        wavfile.write("recorded_audio.wav", sample_rate, audio)
        print(f"Saved recorded audio to recorded_audio.wav", file=sys.stderr)

    # Note down generation time start
    start_time = time.time()

    # Pre-process the audio using the processor
    inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Generate text
    print("Generating text with Unquantized Model...", file=sys.stderr)
    
    # Calculate a safe max_length based on Vietnamese token generation heuristics
    # The authors recommend about 13 tokens per second for non-Latin / Vietnamese
    max_len = int(args.record_seconds * 13) if not args.wav_file else int((len(audio)/sample_rate) * 13)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_len,  # limit generation to prevent infinite loops (hallucination)
            do_sample=False,         # greedy decoding works best for general ASR
            num_beams=3,             # Beam search can be increased to 3 or 5 if you want higher accuracy at the cost of speed
            repetition_penalty=1.1   # slightly penalize repetitive loops which Moonshine can be prone to
        )

    # Decode predictions
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    duration = time.time() - start_time
    print(f"=====" * 10, file=sys.stderr)
    print(f"[Transcription Result (Time taken: {duration:.2f}s)]\n", file=sys.stderr)
    print(text)
    print(f"=====" * 10, file=sys.stderr)

if __name__ == "__main__":
    main()
