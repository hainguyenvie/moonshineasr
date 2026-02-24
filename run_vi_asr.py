import os
import sys
import time
import argparse
import numpy as np

from moonshine_voice.transcriber import Transcriber, TranscriptEventListener, TranscriptLine
from moonshine_voice.download import get_model_for_language
from moonshine_voice.utils import load_wav_file

class TerminalListener(TranscriptEventListener):
    def __init__(self):
        self.last_line_text_length = 0

    def update_last_terminal_line(self, line: TranscriptLine):
        speaker_prefix = f"Speaker #{line.speaker_index}: " if line.has_speaker_id else ""
        new_text = f"{speaker_prefix}{line.text}"
        print(f"\r{new_text}", end="", flush=True)
        if len(new_text) < self.last_line_text_length:
            diff = self.last_line_text_length - len(new_text)
            print(f"{' ' * diff}", end="", flush=True)
        self.last_line_text_length = len(new_text)

    def on_line_started(self, event):
        self.last_line_text_length = 0

    def on_line_text_changed(self, event):
        self.update_last_terminal_line(event.line)

    def on_line_completed(self, event):
        self.update_last_terminal_line(event.line)
        print()

def main():
    parser = argparse.ArgumentParser(description="Vietnamese ASR with Moonshine")
    parser.add_argument("--wav-file", type=str, help="Path to a .wav file to transcribe. If not provided, uses microphone.")
    args = parser.parse_args()

    print("Downloading/Loading Vietnamese model...", file=sys.stderr)
    model_path, model_arch = get_model_for_language("vi")
    
    print(f"Model Path: {model_path}", file=sys.stderr)

    # IMPORTANT: max_tokens_per_second is set to 13.0 for non-Latin languages like Vietnamese!
    # identify_speakers is set to "true" to enable diarization
    transcriber = Transcriber(
        model_path=model_path, 
        model_arch=model_arch, 
        options={
            "max_tokens_per_second": "13.0",
            "identify_speakers": "true",
            "vad_threshold": "0.6",
            "vad_max_segment_duration": "10.0",
        }
    )
    transcriber.add_listener(TerminalListener())

    if args.wav_file:
        print(f"Transcribing file: {args.wav_file}", file=sys.stderr)
        audio_data, sample_rate = load_wav_file(args.wav_file)
        
        transcriber.transcribe_without_streaming(audio_data, sample_rate)
    else:
        import sounddevice as sd
        print("Listening to the microphone... Press Ctrl+C to stop.", file=sys.stderr)
        
        transcriber.start()

        def audio_callback(in_data, frames, time_info, status):
            if status:
                print(f"Status: {status}", file=sys.stderr)
            if in_data is not None:
                audio_data_flat = in_data.astype(np.float32).flatten()
                transcriber.add_audio(audio_data_flat, 16000)

        with sd.InputStream(samplerate=16000, blocksize=4096, channels=1, dtype="float32", callback=audio_callback):
            try:
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
            finally:
                transcriber.stop()
                print("\nStopped.", file=sys.stderr)

if __name__ == "__main__":
    main()
