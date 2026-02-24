# Moonshine ASR Vietnamese 🌙

Repository này chứa các đoạn mã nguồn và script hỗ trợ chạy nhận dạng giọng nói (ASR) tiếng Việt bằng mô hình **Moonshine**, cũng như so sánh hiệu năng với các mô hình khác (Parakeet, Zipformer).

🔗 **Link tải Model Weights / Xem chi tiết thuật toán tại Hugging Face:**
[UsefulSensors/moonshine-base-vi](https://huggingface.co/UsefulSensors/moonshine-base-vi)

## 🚀 Tính năng

- Nhận dạng giọng nói tiếng Việt theo thời gian thực (Real-time).
- Cung cấp tính năng phân tách người nói (Speaker Diarization).
- Chấm điểm số liệu và so sánh Moonshine local với các mô hình API / Microservices khác (như Parakeet, Zipformer).
- Hỗ trợ cả 2 thư viện là `moonshine-voice` (native) và `transformers` (HuggingFace).

## 📝 Cài đặt môi trường

Bạn nên tạo một môi trường ảo (virtual environment) để tránh xung đột thư viện. Các script setup dưới đây sẽ tự động tạo thư mục `vi_asr_venv` và cài đặt các thư viện cần thiết.

**Trường hợp 1: Chạy Moonshine Native (thư viện moonshine-voice)**

Dành cho phiên bản chạy qua thư viện Moonshine gốc (nhẹ hơn, thiết kế tối ưu cho ASR). Các thư viện được cài đặt gồm: `moonshine-voice`, `sounddevice`, `numpy`.
*(Lưu ý: Nếu gặp lỗi thiếu thư viện portaudio cho sounddevice, hãy chạy lệnh `sudo apt-get install libportaudio2` trước).*

```bash
./setup_vi_asr.sh
source vi_asr_venv/bin/activate
```

**Trường hợp 2: Chạy Moonshine sử dụng HuggingFace Transformers**

Dành cho việc chạy qua hệ sinh thái HuggingFace. Các thư viện được cài đặt gồm: `torch`, `transformers`, `scipy`, `sounddevice`, `numpy`.

```bash
./setup_vi_asr_hf.sh
source vi_asr_venv/bin/activate
```

> **Ghi chú cực kỳ quan trọng cho hệ điều hành Linux:** 
> Do sự xung đột file thư viện C++ giữa hệ thống và Python (điển hình khi dùng các model âm thanh, Torch), hãy đảm bảo chèn biến môi trường `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6` ngay trước lệnh `python` khi gặp lỗi văng (Segmentation fault hoặc GLIBCXX not found).

## 💡 Hướng dẫn sử dụng

### 1. Chạy Nhận dạng Giọng nói Real-time (Sử dụng Mic)
Chạy Moonshine nhận dạng liên tục và hiển thị ra màn hình Terminal bằng mic của bạn.
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python run_vi_asr.py
```
*(Bấm Ctrl+C để dừng).*

### 2. Nhận dạng Giọng nói từ Audio File
Dịch audio từ một file wav cụ thể:
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python run_vi_asr.py --wav-file duong_dan_file.wav
```

### 3. So Sánh và Benchmark 3 Mô hình ASR (Moonshine, Parakeet, Zipformer)
Script benchmark sẽ đánh giá tốc độ xử lý (RTF) và lượng VRAM hệ thống tiêu thụ cho cả 3 engine. 

**So sánh từ một đoạn ghi âm live (ví dụ 5 giây):**
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python compare_asr.py --record-seconds 5
```

**So sánh từ file wav có sẵn:**
```bash
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 python compare_asr.py --wav-file file_kiem_thu.wav
```
*(Kết quả benchmark sẽ được tự động xuất ra file `comparison_result.txt` sau khi chạy xong).*
