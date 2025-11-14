import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

plt.rcParams['figure.figsize'] = [10, 6]

print("=== ЛАБОРАТОРНАЯ РАБОТА №1 ===\n")

f = 10  

def generate_signal(t):
    """Генерация сигнала: sin(20πt) + sin(80πt)"""
    return np.sin(2 * np.pi * f * t) + np.sin(8 * np.pi * f * t)

print("Сигнал: y(t) = sin(20πt) + sin(80πt)")

f1 = 10  
f2 = 40   
f_max = max(f1, f2)
fs_min = 2 * f_max

print(f"\nКомпоненты сигнала: {f1} Гц и {f2} Гц")
print(f"Максимальная частота: {f_max} Гц")
print(f"Минимальная частота дискретизации: {fs_min} Гц")

t_cont = np.linspace(0, 0.2, 1000)
y_cont = generate_signal(t_cont)

plt.figure()
plt.plot(t_cont, y_cont, 'b-', linewidth=2)
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title('Непрерывный сигнал')
plt.grid(True)
plt.show()

# Дискретизация сигнала
t_disc = np.arange(0, 0.2, 1/fs_min)
samples = generate_signal(t_disc)

plt.figure()
plt.plot(t_cont, y_cont, 'b-', alpha=0.5, label='Непрерывный')
plt.stem(t_disc[:15], samples[:15], 'r-', markerfmt='ro', basefmt=' ')
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title(f'Дискретизация (f_s = {fs_min} Гц)')
plt.legend()
plt.grid(True)
plt.show()

# Анализ спектра
N = len(samples)
fft_result = fft(samples)
f_axis = fftfreq(N, 1/fs_min)[:N//2]
amplitude_spectrum = 2.0/N * np.abs(fft_result[:N//2])

# Ширина спектра
significant = f_axis[amplitude_spectrum > 0.01]
if len(significant) > 0:
    width = significant[-1] - significant[0]
    print(f"Ширина спектра: {width:.1f} Гц")
else:
    width = 0

print(f"Объем памяти: {samples.nbytes} байт")

plt.figure()
plt.stem(f_axis, amplitude_spectrum, linefmt='b-', markerfmt='bo', basefmt=' ')
plt.xlabel('Частота, Гц')
plt.ylabel('Амплитуда')
plt.title('Спектр сигнала')
plt.grid(True)
plt.show()

# Восстановление сигнала
plt.figure()
plt.plot(t_cont, y_cont, 'b-', linewidth=2, label='Оригинал')
plt.plot(t_disc, samples, 'ro-', markersize=4, label='Восстановленный')
plt.xlabel('Время, с')
plt.ylabel('Амплитуда')
plt.title('Сравнение сигналов')
plt.legend()
plt.grid(True)
plt.show()

# Увеличение частоты дискретизации в 4 раза
fs_4x = fs_min * 4
t_4x = np.arange(0, 0.2, 1/fs_4x)
samples_4x = generate_signal(t_4x)

print(f"\nПри частоте {fs_4x} Гц:")
print(f"Объем памяти: {samples_4x.nbytes} байт")

# Сравнение дискретизаций
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(t_cont, y_cont, 'b-', alpha=0.5)
plt.stem(t_disc[:15], samples[:15], 'r-', markerfmt='ro', basefmt=' ')
plt.title(f'Дискретизация (f_s = {fs_min} Гц)')
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(t_cont, y_cont, 'b-', alpha=0.5)
plt.stem(t_4x[:60], samples_4x[:60], 'g-', markerfmt='go', basefmt=' ')
plt.title(f'Дискретизация (f_s = {fs_4x} Гц)')
plt.grid(True)

plt.tight_layout()
plt.show()

# Анализ аудио 
try:
    from scipy.io import wavfile
    Fs_audio, y_audio = wavfile.read('audio.wav')
    
    if len(y_audio.shape) > 1:
        y_audio = y_audio[:, 0]
    
    duration = len(y_audio) / Fs_audio
    print(f"\nАудиофайл:")
    print(f"Частота дискретизации: {Fs_audio} Гц")
    print(f"Длительность: {duration:.2f} сек")
    print(f"Отсчетов: {len(y_audio)}")
    
    # Прореживание
    y_down = y_audio[::4]
    Fs_down = Fs_audio // 4
    
    # Спектры
    fft_audio = fft(y_audio)
    fft_down = fft(y_down)
    
    f_audio = fftfreq(len(y_audio), 1/Fs_audio)[:len(y_audio)//2]
    f_down = fftfreq(len(y_down), 1/Fs_down)[:len(y_down)//2]
    
    amp_audio = 2.0/len(y_audio) * np.abs(fft_audio[:len(y_audio)//2])
    amp_down = 2.0/len(y_down) * np.abs(fft_down[:len(y_down)//2])
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(f_audio, amp_audio, 'b-')
    plt.title('Оригинальное аудио')
    plt.xlabel('Частота, Гц')
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(f_down, amp_down, 'r-')
    plt.title('Прореженное аудио')
    plt.xlabel('Частота, Гц')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()
    
except:
    print("\nАудиофайл не найден, пропускаем этот шаг")

print("\nВлияние разрядности АЦП:")

def quantize_signal(signal, bits):
    """Квантование сигнала"""
    levels = 2 ** bits
    signal_norm = (signal - np.min(signal)) / (np.max(signal) - np.min(signal))
    quantized = np.round(signal_norm * (levels - 1)) / (levels - 1)
    return quantized * (np.max(signal) - np.min(signal)) + np.min(signal)

t_test = np.arange(0, 0.1, 1/fs_4x)
original = generate_signal(t_test)

for bits in [3, 4, 5, 6]:
    quantized = quantize_signal(original, bits)
    error = np.mean(np.abs(original - quantized))
    print(f"{bits} бит: ошибка {error:.4f}")

