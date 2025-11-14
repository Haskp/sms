import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import sounddevice as sd
import soundfile as sf
from scipy import signal


plt.rcParams['figure.size']= [12,8]
plt.rcParams['font.size']= 12

print ("labs1")


def analyze_signal(y_func, fs, duration=1, title="Сигнал"):
    """
    Анализ сигнала: временная область, спектр, восстановление
    """
    # Временная ось
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    
    # Исходный сигнал (для сравнения)
    t_high_res = np.linspace(0, duration, 10000)
    y_original = y_func(t_high_res)
    
    # Дискретизированный сигнал
    y_sampled = y_func(t)
    
    # Построение графиков
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(title, fontsize=16)
    
    # 1. Исходный vs дискретизированный сигнал
    axes[0, 0].plot(t_high_res, y_original, 'b-', alpha=0.7, label='Исходный')
    axes[0, 0].stem(t, y_sampled, linefmt='r-', markerfmt='ro', basefmt=' ', label='Отсчеты')
    axes[0, 0].set_xlabel('Время (с)')
    axes[0, 0].set_ylabel('Амплитуда')
    axes[0, 0].set_title('Временная область')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # 2. Спектр
    Y = fft(y_sampled)
    freqs = fftfreq(len(y_sampled), 1/fs)
    
    # Только положительные частоты
    positive_freq_idx = freqs >= 0
    axes[0, 1].plot(freqs[positive_freq_idx], np.abs(Y[positive_freq_idx]))
    axes[0, 1].set_xlabel('Частота (Гц)')
    axes[0, 1].set_ylabel('Амплитуда')
    axes[0, 1].set_title('Амплитудный спектр')
    axes[0, 1].grid(True)
    
    # 3. Восстановленный сигнал
    axes[1, 0].plot(t_high_res, y_original, 'b-', label='Исходный', linewidth=2)
    axes[1, 0].plot(t, y_sampled, 'r--', label='Восстановленный', linewidth=1.5)
    axes[1, 0].set_xlabel('Время (с)')
    axes[1, 0].set_ylabel('Амплитуда')
    axes[1, 0].set_title('Сравнение исходного и восстановленного')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # 4. Фазовый спектр
    axes[1, 1].plot(freqs[positive_freq_idx], np.angle(Y[positive_freq_idx]))
    axes[1, 1].set_xlabel('Частота (Гц)')
    axes[1, 1].set_ylabel('Фаза (рад)')
    axes[1, 1].set_title('Фазовый спектр')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    return y_sampled, t, np.max(np.abs(Y[positive_freq_idx]))

# Пример для варианта 1: y(t) = 2*sin(2π*5*t + π)
def signal_variant1(t):
    return 2 * np.sin(2 * np.pi * 5 * t + np.pi)

# Анализ с нормальной частотой дискретизации
f_max = 5  # Максимальная частота в сигнале
fs_normal = 2.5 * f_max  # Частота Найквиста с запасом

print(f"Максимальная частота: {f_max} Гц")
print(f"Минимальная частота дискретизации: {2 * f_max} Гц")
print(f"Выбранная частота дискретизации: {fs_normal} Гц")

y_normal, t_normal, amp_max = analyze_signal(signal_variant1, fs_normal, 
                                           title=f"Сигнал (fs = {fs_normal} Гц)")

# Анализ с увеличенной частотой дискретизации (в 4 раза)
fs_high = 4 * fs_normal
print(f"\nУвеличенная частота дискретизации: {fs_high} Гц")

y_high, t_high, amp_max_high = analyze_signal(signal_variant1, fs_high,
                                            title=f"Сигнал (fs = {fs_high} Гц)")

def record_voice(filename='voice.wav', duration=5, fs=44100):
    """
    Запись голоса с микрофона
    """
    print(f"Запись голоса в течение {duration} секунд...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()  # Ждем окончания записи
    
    # Сохраняем файл
    sf.write(filename, recording, fs)
    print(f"Запись сохранена как {filename}")
    return recording.flatten(), fs

def analyze_audio(filename='voice.wav'):
    """
    Анализ аудиофайла
    """
    # Чтение файла
    y, fs = sf.read(filename)
    if len(y.shape) > 1:  # Если стерео, берем один канал
        y = y[:, 0]
    
    duration = len(y) / fs
    print(f"Длительность: {duration:.2f} секунд")
    print(f"Частота дискретизации: {fs} Гц")
    print(f"Количество отсчетов: {len(y)}")
    
    # Спектр оригинального сигнала
    Y = fft(y)
    freqs = fftfreq(len(y), 1/fs)
    
    # Находим максимальную частоту в спектре
    positive_idx = freqs >= 0
    max_freq_idx = np.argmax(np.abs(Y[positive_idx]))
    max_freq = freqs[positive_idx][max_freq_idx]
    print(f"Максимальная частота в спектре: {max_freq:.2f} Гц")
    
    # Прореживание (уменьшение частоты дискретизации)
    downsample_factor = 10
    y_downsampled = y[::downsample_factor]
    fs_down = fs // downsample_factor
    
    # Спектр прореженного сигнала
    Y_down = fft(y_downsampled)
    freqs_down = fftfreq(len(y_downsampled), 1/fs_down)
    
    # Графики
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Оригинальный сигнал
    t_orig = np.linspace(0, duration, len(y))
    axes[0, 0].plot(t_orig, y)
    axes[0, 0].set_title('Оригинальный сигнал')
    axes[0, 0].set_xlabel('Время (с)')
    axes[0, 0].set_ylabel('Амплитуда')
    axes[0, 0].grid(True)
    
    # Спектр оригинала
    positive_idx = freqs >= 0
    axes[0, 1].plot(freqs[positive_idx], np.abs(Y[positive_idx]))
    axes[0, 1].set_title('Спектр оригинала')
    axes[0, 1].set_xlabel('Частота (Гц)')
    axes[0, 1].set_ylabel('Амплитуда')
    axes[0, 1].grid(True)
    
    # Прореженный сигнал
    t_down = np.linspace(0, duration, len(y_downsampled))
    axes[1, 0].plot(t_down, y_downsampled)
    axes[1, 0].set_title(f'Прореженный сигнал (fs = {fs_down} Гц)')
    axes[1, 0].set_xlabel('Время (с)')
    axes[1, 0].set_ylabel('Амплитуда')
    axes[1, 0].grid(True)
    
    # Спектр прореженного
    positive_idx_down = freqs_down >= 0
    axes[1, 1].plot(freqs_down[positive_idx_down], np.abs(Y_down[positive_idx_down]))
    axes[1, 1].set_title('Спектр прореженного сигнала')
    axes[1, 1].set_xlabel('Частота (Гц)')
    axes[1, 1].set_ylabel('Амплитуда')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()
    
    # Воспроизведение
    print("Воспроизведение оригинального звука...")
    sd.play(y, fs)
    sd.wait()
    
    print("Воспроизведение прореженного звука...")
    sd.play(y_downsampled, fs_down)
    sd.wait()
    
    return y, fs, y_downsampled, fs_down

# Запись голоса (раскомментируйте для записи)
# voice, fs_voice = record_voice()

# Или используйте существующий файл
voice, fs_voice, voice_down, fs_down = analyze_audio('audio.wav')


def analyze_adc_resolution(y_original, bits_range=[3, 4, 5, 6, 8, 16]):
    """
    Анализ влияния разрядности АЦП на сигнал
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    quantization_errors = []
    
    for i, bits in enumerate(bits_range):
        if i >= len(axes):
            break
            
        # Количество уровней квантования
        levels = 2 ** bits
        print(f"Разрядность АЦП: {bits} бит, Уровней: {levels}")
        
        # Нормировка сигнала к диапазону [0, 1]
        y_norm = (y_original - np.min(y_original)) / (np.max(y_original) - np.min(y_original))
        
        # Квантование
        y_quantized = np.round(y_norm * (levels - 1)) / (levels - 1)
        
        # Обратное преобразование к исходному диапазону
        y_quantized = y_quantized * (np.max(y_original) - np.min(y_original)) + np.min(y_original)
        
        # Ошибка квантования
        error = np.mean(np.abs(y_original - y_quantized))
        quantization_errors.append(error)
        print(f"Средняя ошибка квантования: {error:.6f}")
        
        # Спектр квантованного сигнала
        Y_quant = fft(y_quantized)
        freqs = fftfreq(len(y_quantized))
        
        # Графики
        axes[i].plot(freqs[freqs >= 0], np.abs(Y_quant[freqs >= 0]))
        axes[i].set_title(f'Спектр ({bits} бит)\nОшибка: {error:.6f}')
        axes[i].set_xlabel('Нормированная частота')
        axes[i].set_ylabel('Амплитуда')
        axes[i].grid(True)
        axes[i].set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.show()
    
    # График зависимости ошибки от разрядности
    plt.figure(figsize=(10, 6))
    plt.plot(bits_range[:len(quantization_errors)], quantization_errors, 'bo-', linewidth=2)
    plt.xlabel('Разрядность АЦП (бит)')
    plt.ylabel('Средняя ошибка квантования')
    plt.title('Зависимость ошибки квантования от разрядности АЦП')
    plt.grid(True)
    plt.yscale('log')
    plt.show()
    
    return quantization_errors

# Пример анализа для синусоидального сигнала
t_test = np.linspace(0, 1, 1000)
y_test = np.sin(2 * np.pi * 5 * t_test)
errors = analyze_adc_resolution(y_test)


def main():
    """
    Основная функция выполнения лабораторной работы
    """
    print("=== ЛАБОРАТОРНАЯ РАБОТА: АНАЛИЗ СИГНАЛОВ И ДИСКРЕТИЗАЦИЯ ===\n")
    
    # Ваш вариант (замените на свой)
    variant = 1
    
    # Определение функции сигнала по варианту
    if variant == 1:
        def signal_func(t):
            return 2 * np.sin(2 * np.pi * 5 * t + np.pi)
        f_max = 5
    # Добавьте другие варианты по необходимости...
    
    print("1. АНАЛИЗ СИНУСОИДАЛЬНОГО СИГНАЛА")
    print("=" * 50)
    
    # Нормальная частота дискретизации
    fs_normal = 2.5 * f_max
    y_normal, t_normal, _ = analyze_signal(signal_func, fs_normal)
    
    # Увеличенная частота дискретизации
    fs_high = 4 * fs_normal
    y_high, t_high, _ = analyze_signal(signal_func, fs_high)
    
    print("\n2. АНАЛИЗ ВЛИЯНИЯ РАЗРЯДНОСТИ АЦП")
    print("=" * 50)
    analyze_adc_resolution(signal_func(t_normal))
    
    print("\n3. РАБОТА С ГОЛОСОМ")
    print("=" * 50)
    print("Для записи голоса раскомментируйте соответствующие строки в коде")
    
    print("\nЛАБОРАТОРНАЯ РАБОТА ВЫПОЛНЕНА!")

# Запуск программы
if __name__ == "__main__":
    main()