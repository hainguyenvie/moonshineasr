from gtts import gTTS
import os

text = "Sáng nay mình thử ghi âm một đoạn speech ngắn để test model ASR, ban đầu thì everything seems fine nhưng khi nói nhanh một chút thì kết quả bắt đầu bị lệch, ví dụ như câu “Mình đang đi ăn phở ở Hà Nội” đôi khi lại bị nhận thành những từ khá random, so I guess tốc độ nói và cách phát âm ảnh hưởng khá nhiều, ngoài ra mình cũng thử chèn một vài từ tiếng Anh như “machine learning”, “deep learning” xem model có recognize đúng không, kết quả là có lúc đúng lúc sai, khá interesting, mình cũng muốn kiểm tra thêm với các câu dài hơn, có nhiều dấu và nhiều ngữ cảnh khác nhau để evaluate kỹ hơn, hopefully model này sẽ đủ robust để dùng trong các ứng dụng thực tế như transcription hoặc voice command trong tương lai gần."
tts = gTTS(text, lang='vi')
tts.save("news_sample.mp3")

# Convert to 16kHz mono WAV using ffmpeg 
os.system("ffmpeg -y -i news_sample.mp3 -ar 16000 -ac 1 news_sample.wav")
print("Generated Vietnamese news sample audio: news_sample.wav")

