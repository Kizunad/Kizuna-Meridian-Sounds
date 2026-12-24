"""合成用的基本件：时频整形噪声、模态（敲击共振）、颗粒、拨弦、响度规整。只依赖 numpy / scipy。"""
import numpy as np
from scipy import signal

FS = 44100
TARGET_LUFS = -18.0   # 400 ms 窗最大瞬时响度
PEAK_DB = -2.0        # 峰值上限


def tt(dur):
    return np.arange(int(dur * FS)) / FS


def tfnoise(rng, dur, gain, n=512, hop=128):
    """白噪声在时频平面上乘 gain(t, f)；t 秒、f 赫兹，向量化。"""
    x = rng.standard_normal(int(dur * FS))
    f, t, z = signal.stft(x, FS, nperseg=n, noverlap=n - hop)
    z *= gain(t[None, :], np.maximum(f[:, None], 20.0))
    _, y = signal.istft(z, FS, nperseg=n, noverlap=n - hop)
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


def band(f, fc, octs):
    """以 fc 为中心、octs 倍频程为标准差的对数高斯通带。"""
    return np.exp(-0.5 * (np.log2(f / fc) / octs) ** 2)


def bell(t, peak, rise, fall):
    """不对称的钟形包络。"""
    return np.where(t < peak, np.exp(-0.5 * ((t - peak) / rise) ** 2), np.exp(-0.5 * ((t - peak) / fall) ** 2))


def slow(rng, dur, rate, depth):
    """缓慢起伏的随机调制，均值约 1。"""
    n = max(4, int(dur * rate) + 3)
    pts = 1 + depth * rng.uniform(-1, 1, n)
    return np.interp(tt(dur), np.linspace(0, dur, n), pts)


def tail(y, n=0.012):
    """件尾淡出，免得衰减没走完就被截出咔声。"""
    k = min(len(y) // 3, int(n * FS))
    if k:
        y[-k:] *= np.linspace(1, 0, k)
    return y


def rustle(rng, x, rate=220, depth=0.9):
    """布料、药膏的粗糙摩擦：包络按重尾随机起伏，不是平滑的嘶声。"""
    m = lpf(rng.standard_normal(len(x)), rate)
    return x * np.exp(depth * m / (np.std(m) + 1e-9) - depth ** 2 / 2)


def modes(rng, dur, freqs, decays, amps, attack=0.0004, beat=0.0):
    """一组衰减正弦。decays 是衰到 1/e 的秒数；beat 让每个模态分裂成一对，出拍音。"""
    t = tt(dur)
    y = np.zeros_like(t)
    for f, d, a in zip(freqs, decays, amps):
        if f > FS * 0.45:
            continue
        ph = rng.uniform(0, 2 * np.pi)
        env = a * np.exp(-t / d)
        y += env * np.sin(2 * np.pi * f * t + ph)
        if beat:
            y += 0.7 * env * np.sin(2 * np.pi * f * (1 + beat * rng.uniform(.4, 1)) * t + ph + 1)
    return tail(y * (1 - np.exp(-t / attack)))


def tick(rng, dur, decay, fc, octs=0.8, attack=0.0003):
    """短促的噪声敲击。"""
    t = tt(dur)
    n = len(t)
    y = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * band(np.maximum(np.fft.rfftfreq(n, 1 / FS), 20), fc, octs), n)
    y /= np.std(y) + 1e-9
    return tail(y * np.exp(-t / decay) * (1 - np.exp(-t / attack)) * 0.3)


def thump(rng, dur, f0, f1, decay, glide=0.03):
    """下滑的低频闷响：肉、皮、土。"""
    t = tt(dur)
    f = f1 + (f0 - f1) * np.exp(-t / glide)
    return tail(np.sin(2 * np.pi * np.cumsum(f) / FS) * np.exp(-t / decay) * (1 - np.exp(-t / 0.0015)))


def put(buf, x, at, gain=1.0):
    i = int(at * FS)
    n = min(len(x), len(buf) - i)
    if n > 0:
        buf[i:i + n] += gain * x[:n]
    return buf


def silence(dur):
    return np.zeros(int(dur * FS))


def pluck(rng, dur, f0, damp, bright=0.5):
    """Karplus-Strong 拨弦：弓弦。damp 为每圈衰减。"""
    p = int(FS / f0)
    line = rng.uniform(-1, 1, p)
    k = max(1, int((1 - bright) * 24))
    line = np.convolve(np.tile(line, 3), np.ones(k) / k, 'same')[p:2 * p]
    out = []
    for _ in range(int(dur * f0) + 2):
        out.append(line)
        line = damp * 0.5 * (line + np.roll(line, 1))
    y = np.concatenate(out)[:int(dur * FS)]
    return tail(y - np.mean(y), .08)


def bpf(x, lo, hi, order=2):
    return signal.sosfilt(signal.butter(order, [lo, hi], 'bandpass', fs=FS, output='sos'), x)


def lpf(x, hi, order=2):
    return signal.sosfilt(signal.butter(order, hi, 'lowpass', fs=FS, output='sos'), x)


def hpf(x, lo, order=2):
    return signal.sosfilt(signal.butter(order, lo, 'highpass', fs=FS, output='sos'), x)


def room(rng, x, size=0.09, wet=0.12):
    """极短的指数噪声混响，去掉「真空里」的感觉。"""
    t = tt(size * 4)
    ir = rng.standard_normal(len(t)) * np.exp(-t / size)
    ir = bpf(ir, 250, 5000)
    ir /= np.sqrt(np.sum(ir ** 2))
    return np.pad(x, (0, len(ir) - 1)) + wet * signal.fftconvolve(x, ir)


# ---- 响度 ----
def k_weight(x):
    # BS.1770 的两级滤波（按 44.1 kHz 重算系数）
    def shelf(f0, g, q):
        a = 10 ** (g / 40); w = 2 * np.pi * f0 / FS; al = np.sin(w) / (2 * q); c = np.cos(w); s = 2 * np.sqrt(a) * al
        b = [a * ((a + 1) + (a - 1) * c + s), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - s)]
        d = [(a + 1) - (a - 1) * c + s, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - s]
        return np.array(b) / d[0], np.array(d) / d[0]
    b, a = shelf(1681.97, 4.0, 0.7072)
    x = signal.lfilter(b, a, x)
    b, a = signal.butter(2, 38.1, 'highpass', fs=FS)
    return signal.lfilter(b, a, x)


def loudness(x):
    """最大瞬时响度（400 ms 窗，10 ms 步；短于窗长的补零），LUFS。"""
    n = int(.4 * FS)
    p = np.concatenate([np.zeros(n), k_weight(x) ** 2, np.zeros(n)])
    c = np.cumsum(p)
    m = (c[n:] - c[:-n])[::441].max() / n
    return -0.691 + 10 * np.log10(m + 1e-12)


def finish(x, target=TARGET_LUFS, fade_in=0.002, fade_out=0.03, keep_head=False):
    """去直流、裁尾、淡入淡出、规整响度；冲得太高的峰用软限幅收住。"""
    x = hpf(np.asarray(x, float), 35)
    env = np.abs(x)
    keep = np.nonzero(env > env.max() * 0.002)[0]
    x = x[0 if keep_head else max(0, keep[0] - 40):keep[-1] + int(fade_out * FS)].copy()
    i, o = int(fade_in * FS), min(len(x) // 3, int(fade_out * FS))
    x[:i] *= np.linspace(0, 1, i)
    x[-o:] *= np.cos(np.linspace(0, np.pi / 2, o)) ** 2
    x = np.pad(x, (90, 90))                       # 2 ms 静音，编码的预回声落在里面
    top = 10 ** (PEAK_DB / 20)
    for _ in range(4):
        x *= 10 ** ((target - loudness(x)) / 20)
        pk = np.abs(x).max()
        if pk <= top:
            break
        x = x * min(1.0, 2.0 * top / pk)          # 最多压 6 dB，再高就让响度低一点
        knee = 0.6 * top
        a = np.abs(x)
        x = np.where(a > knee, np.sign(x) * (knee + (top - knee) * np.tanh((a - knee) / (top - knee))), x)
    return x
