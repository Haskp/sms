import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.io import wavfile

# Настройки
plt.rcParams['figure.figsize'] = [10, 6]

print("=== ЛАБОРАТОРНАЯ РАБОТА ===\n")

# 1. Генерация сигнала (вариант 8)
f = 10
def signal(t):
    return np.sin(2*np.pi*f*t) + np.sin(8*np.pi*f*t)

# Непрерывный сигнал
t_cont = np.linspace(0, 1, 1000)
y_cont = signal(t_cont)

plt.plot(t_cont, y_cont)
plt.title('Сигнал')
plt.grid(True)
plt.show()

# 2. Дискретизация
f_max = 80
fs = 160  # 2 * f_max
t_disc = np.arange(0, 1, 1/fs)
samples = signal(t_disc)

print(f"Отсчетов: {len(samples)}")

# 3. Преобразование Фурье
fft_result = fft(samples)
freqs = freqs = fftfreq(len(samples), 1/fs)
amp_spec = np.abs(fft_result) / len(samples)

plt.plot(freqs[freqs>=0], amp_spec[freqs>=0])
plt.title('Спектр')
plt.grid(True)
plt.show()

# 4. ОБРАБОТКА АУДИО
try:
    # Чтение аудиофайла
    fs_audio, audio_data = wavfile.read('audio.wav')
    
    # Если стерео - берем один канал
    if len(audio_data.shape) > 1:
        audio_data = audio_data[:, 0]
    
    duration = len(audio_data) / fs_audio
    
    print(f"\nАудио файл:")
    print(f"Частота дискретизации: {fs_audio} Гц")
    print(f"Длительность: {duration:.2f} сек")
    print(f"Отсчетов: {len(audio_data)}")
    
    # Спектр аудио
    fft_audio = fft(audio_data)
    freqs_audio = fftfreq(len(audio_data), 1/fs_audio)
    amp_audio = np.abs(fft_audio) / len(audio_data)
    
    # Максимальная частота
    positive_freqs = freqs_audio >= 0
    max_freq = freqs_audio[positive_freqs][np.argmax(amp_audio[positive_freqs])]
    print(f"Максимальная частота: {max_freq:.1f} Гц")
    
    # Графики аудио
    plt.figure(figsize=(12, 8))
    
    # Оригинальный сигнал
    plt.subplot(2, 2, 1)
    t_audio = np.linspace(0, duration, len(audio_data))
    plt.plot(t_audio[:1000], audio_data[:1000])
    plt.title('Аудио сигнал')
    plt.xlabel('Время (с)')
    plt.grid(True)
    
    # Спектр оригинала
    plt.subplot(2, 2, 2)
    plt.plot(freqs_audio[positive_freqs], amp_audio[positive_freqs])
    plt.title('Спектр аудио')
    plt.xlabel('Частота (Гц)')
    plt.grid(True)
    
    # Прореживание (уменьшение частоты дискретизации)
    audio_down = audio_data[::4]  # каждый 4-й отсчет
    fs_down = fs_audio // 4
    
    # Прореженный сигнал
    plt.subplot(2, 2, 3)
    t_down = np.linspace(0, duration, len(audio_down))
    plt.plot(t_down[:250], audio_down[:250])
    plt.title(f'Прореженный (fs={fs_down} Гц)')
    plt.xlabel('Время (с)')
    plt.grid(True)
    
    # Спектр прореженного
    plt.subplot(2, 2, 4)
    fft_down = fft(audio_down)
    freqs_down = fftfreq(len(audio_down), 1/fs_down)
    positive_down = freqs_down >= 0
    plt.plot(freqs_down[positive_down], np.abs(fft_down[positive_down])/len(audio_down))
    plt.title('Спектр прореженного')
    plt.xlabel('Частота (Гц)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
except:
    print("Файл audio.wav не найден")

# 5. Анализ квантования
def quantize(signal, bits):
    levels = 2**bits
    signal_norm = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
    quantized = np.round(signal_norm * (levels-1)) / (levels-1)
    return quantized * (np.max(signal) - np.min(signal)) + np.min(signal)

print("\nОшибки квантования:")
for bits in [3,4,5,6]:
    y_quant = quantize(samples, bits)
    error = np.mean(np.abs(samples - y_quant))
    print(f"{bits} бит: {error:.6f}")

print("\nРАБОТА ЗАВЕРШЕНА")