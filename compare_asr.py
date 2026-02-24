import argparse
import sys
import time
import torch
import resource
import sounddevice as sd
import numpy as np
import soundfile as sf
import requests
import json
import subprocess
import threading
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

class ServerVRAMMonitor:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.keep_running = False
        self.max_vram_mb = 0
        self.base_vram_mb = 0
        self.thread = None

    def _get_current_total_vram(self):
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, check=True
            )
            vrams = [int(v.strip()) for v in result.stdout.strip().split('\n') if v.strip().isdigit()]
            return sum(vrams) if vrams else 0
        except Exception:
            return 0

    def _monitor_loop(self):
        while self.keep_running:
            total_vram = self._get_current_total_vram()
            if total_vram > self.max_vram_mb:
                self.max_vram_mb = total_vram
            time.sleep(self.interval)

    def start(self):
        self.base_vram_mb = self._get_current_total_vram()
        self.max_vram_mb = self.base_vram_mb
        self.keep_running = True
        self.thread = threading.Thread(target=self._monitor_loop)
        self.thread.start()

    def stop(self):
        self.keep_running = False
        if self.thread:
            self.thread.join()
        
        # Vì Parakeet chạy dưới dạng server liên tục và PyTorch có cơ chế Caching Allocator,
        # nó sẽ "ngậm" sẵn VRAM trước đó và không xin cấp phát thêm lượng VRAM vật lý mới từ GPU khi chạy một file ngắn.
        # Do đó, ta trả về mức đóng băng tổng thể lớn nhất thay vì lấy phép trừ.
        return self.max_vram_mb

def transcribe_with_moonshine(audio_path, model_id="UsefulSensors/moonshine-base-vi"):
    print("\n[1/3] Running Moonshine (Local HuggingFace model)...", file=sys.stderr)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, 
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    # Start measuring time AFTER the model has been loaded into memory
    start_time = time.time()

    sample_rate = 16000
    audio, sr = sf.read(audio_path, dtype='float32')
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
        
    # [FIX] Cập nhật resample tự động về 16000Hz cho Moonshine
    if sr != sample_rate:
        try:
            import torchaudio.functional as F
            audio_tensor = torch.from_numpy(audio)
            audio = F.resample(audio_tensor, orig_freq=sr, new_freq=sample_rate).numpy()
        except ImportError:
            print("\nCảnh báo: Không tìm thấy 'torchaudio'. Hãy pip install torchaudio để đảm bảo Moonshine không bị ảo giác lệch Sample Rate.", file=sys.stderr)

    inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    max_len = int((len(audio)/sample_rate) * 13)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_len,
            do_sample=False,
            num_beams=3,
            repetition_penalty=1.1
        )

    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    duration = time.time() - start_time
    
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device == "cuda" else 0
    
    # Dọn dẹp GPU sau khi chạy Moonshine để chừa chỗ và tránh lẫn lộn
    if device == "cuda":
        del model
        del processor
        torch.cuda.empty_cache()
    
    return text, duration, vram_mb

def transcribe_with_parakeet(audio_path):
    print("\n[2/3] Calling Parakeet API (http://localhost:8000/transcribe)...", file=sys.stderr)
    
    # Start the background VRAM monitor
    monitor = ServerVRAMMonitor(interval=0.1)
    monitor.start()
    
    start_time = time.time()
    try:
        with open(audio_path, 'rb') as f:
            response = requests.post('http://localhost:8000/transcribe', files={'file': f})
        response.raise_for_status()
        data = response.json()
        duration = time.time() - start_time
        
        # Stop monitor and get peak
        peak_vram = monitor.stop()
        
        return data.get("text", ""), duration, peak_vram
    except Exception as e:
        monitor.stop()
        print(f"Error calling Parakeet API: {e}", file=sys.stderr)
        return f"ERROR: {e}", 0, 0

def transcribe_with_zipformer(audio_path):
    print("\n[3/3] Calling Zipformer API (netmind.viettel.vn)...", file=sys.stderr)
    start_time = time.time()
    try:
        with open(audio_path, 'rb') as f:
            response = requests.post(
                'https://netmind.viettel.vn/zipformer_stt_hainh67/v1/audio/transcriptions',
                files={'file': f},
                data={'diarization': 'false', 'response_format': 'verbose_json'}
            )
        response.raise_for_status()
        data = response.json()
        duration = time.time() - start_time
        return data.get("text", ""), duration, 0
    except Exception as e:
        print(f"Error calling Zipformer API: {e}", file=sys.stderr)
        return f"ERROR: {e}", 0, 0


def main():
    parser = argparse.ArgumentParser(description="Compare 3 ASR models: Moonshine, Parakeet, Zipformer")
    parser.add_argument("--wav-file", type=str, help="Path to a .wav file to transcribe.")
    parser.add_argument("--record-seconds", type=int, default=10, help="Seconds to record if using microphone.")
    args = parser.parse_args()

    audio_path = "compare_audio.wav"
    sample_rate = 16000

    if args.wav_file:
        audio_path = args.wav_file
        print(f"Using provided audio file: {audio_path}", file=sys.stderr)
    else:
        print(f"Recording {args.record_seconds} seconds of audio...", file=sys.stderr)
        print("Please START SPEAKING NOW.", file=sys.stderr)
        audio = sd.rec(int(args.record_seconds * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()
        audio = audio.flatten()
        print("Recording complete! Saving to compare_audio.wav...", file=sys.stderr)
        sf.write(audio_path, audio, sample_rate)

    print("\n--- Starting Evaluation ---", file=sys.stderr)
    
    # Calculate audio duration for RTF
    try:
        audio_data, current_sr = sf.read(audio_path)
        audio_duration = len(audio_data) / current_sr if len(audio_data.shape) == 1 else len(audio_data) / current_sr
    except Exception as e:
        audio_duration = 1.0 # fallback
        print(f"Failed to read audio duration: {e}")

    moonshine_text, moonshine_time, moonshine_vram = transcribe_with_moonshine(audio_path)
    parakeet_text, parakeet_time, parakeet_vram = transcribe_with_parakeet(audio_path)
    zipformer_text, zipformer_time, _ = transcribe_with_zipformer(audio_path)

    # Calculate Peak Central memory
    peak_ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    result_str = f"""
============================================================
                 COMPARISON RESULTS                 
============================================================
Time taken: {time.strftime('%Y-%m-%d %H:%M:%S')}
Original Audio File: {audio_path}
Audio Duration     : {audio_duration:.2f}s
Peak Script RAM    : {peak_ram_mb:.2f} MB

[1] Moonshine (Local HF base-vi) | Processing time: {moonshine_time:.2f}s | RTF: {(moonshine_time/audio_duration):.2f} | Peak VRAM: {moonshine_vram:.2f} MB
    Text: {moonshine_text}
------------------------------------------------------------

[2] Parakeet (localhost:8000)    | Request time: {parakeet_time:.2f}s | RTF: {(parakeet_time/audio_duration):.2f} | Peak System VRAM: {parakeet_vram:.2f} MB
    Text: {parakeet_text}
------------------------------------------------------------

[3] Zipformer (Viettel API)      | Request time: {zipformer_time:.2f}s | RTF: {(zipformer_time/audio_duration):.2f} | (API Server)
    Text: {zipformer_text}
============================================================
"""

    print(result_str, file=sys.stderr)

    # Save to a .txt file
    output_filename = "comparison_result.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(result_str)
        
    print(f"✅ Results have been saved to: {output_filename}", file=sys.stderr)

if __name__ == "__main__":
    main()
