#!/usr/bin/env python3
"""验收：解码成品 ogg，量响度、峰值、首尾、时长、大小、声道和采样率；--sheet 出频谱图。
用法：python3 tools/check.py [--sheet 目录] [ogg 根目录]"""
import os, subprocess, sys, tempfile
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from pathlib import Path
import numpy as np
from scipy import signal
from dsp import FS, TARGET_LUFS, loudness

def head(p):
    """直接读 Vorbis 识别头：声道数、采样率。"""
    h = p.read_bytes()[:200]
    k = h.find(b'\x01vorbis')
    return f'vorbis,{int.from_bytes(h[k + 12:k + 16], "little")},{h[k + 11]}' if k > 0 else '不是 vorbis'


def load(ps):
    """一个 ffmpeg 进程解码一批，省去逐个起进程。"""
    with tempfile.TemporaryDirectory() as d:
        cmd = ['ffmpeg', '-v', 'error', '-y']
        for p in ps:
            cmd += ['-i', str(p)]
        for i in range(len(ps)):
            cmd += ['-map', f'{i}:a', '-ac', '1', '-ar', str(FS), '-f', 'f32le', f'{d}/{i}']
        subprocess.run(cmd, check=True)
        return [(p, head(p), np.fromfile(f'{d}/{i}', '<f4').astype(float)) for i, p in enumerate(ps)]


def feats(x):
    e = np.convolve(x ** 2, np.ones(441) / 441, 'same')
    pk = e.argmax()
    after = np.nonzero(e[pk:] < e[pk] * .01)[0]
    s = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(len(x), 1 / FS)
    c = np.cumsum(s) / s.sum()
    return pk / FS, (after[0] if len(after) else len(x) - pk) / FS, *(f[np.searchsorted(c, q)] for q in (.1, .5, .9))


def main():
    args = sys.argv[1:]
    sheet = None
    if '--sheet' in args:
        i = args.index('--sheet'); sheet = Path(args[i + 1]); del args[i:i + 2]
    root = Path(args[0]) if args else Path(__file__).resolve().parent.parent / 'src/main/resources/assets/meridian_sounds/sounds'
    ps = sorted(root.rglob('*.ogg'))
    data = [r for k in range(0, len(ps), 40) for r in load(ps[k:k + 40])]
    bad = []
    print(f'{"文件":<34}{"秒":>5}{"LUFS":>7}{"峰dB":>6}{"KB":>4} 峰时 -20dB 谱10/50/90%')
    for p, fmt, x in data:
        n = str(p.relative_to(root))[:-4]
        l, pk = loudness(x), 20 * np.log10(np.abs(x).max())
        ed = max(np.abs(x[:2]).max(), np.abs(x[-20:]).max())   # 敲击类起音本来就快，头上只看是否从零起
        a, d, *q = feats(x)
        kb = p.stat().st_size / 1024
        print(f'{n:<34}{len(x)/FS:5.2f}{l:7.1f}{pk:6.1f}{kb:4.0f} {a:.2f} {d:.2f} ' + '/'.join(f'{v:.0f}' for v in q))
        loop = n.startswith('ambience/')
        if loop:                                      # 循环件看接缝，不看首尾归零
            ed = abs(x[0] - x[-1]) / 4; l += 8
        for ok, why in ((fmt == 'vorbis,44100,1', f'格式 {fmt}'), (TARGET_LUFS - 7 <= l <= TARGET_LUFS + 1, f'响度 {l:.1f}'),
                        (pk <= -0.5, f'峰值 {pk:.1f}'), (ed < .02, f'首尾 {ed:.3f}'), (kb < 200, f'{kb:.0f} KB')):
            if not ok:
                bad.append(f'{n}: {why}')
    print(len(data), '个文件，共', round(sum(p.stat().st_size for p in ps) / 1024), 'KB；问题', len(bad)); print(*bad, sep='\n')

    if sheet:
        from PIL import Image, ImageDraw
        sheet.mkdir(parents=True, exist_ok=True)
        W, H, C = 230, 150, 7
        for k in range(0, len(data), C * 6):
            im = Image.new('RGB', (W * C, (H + 16) * 6))
            dr = ImageDraw.Draw(im)
            for j, (p, _, x) in enumerate(data[k:k + C * 6]):
                x = np.pad(x, (0, max(0, int(1.2 * FS) - len(x))))
                f, t, z = signal.stft(x, FS, nperseg=1024, noverlap=768)
                db = 20 * np.log10(np.abs(z) + 1e-7); db -= db.max()
                yy = np.geomspace(60, 18000, H)[::-1]; xx = np.linspace(0, len(t) - 1, W - 4).astype(int)
                g = np.clip((db[np.searchsorted(f, yy).clip(0, len(f) - 1)][:, xx] + 70) / 70, 0, 1)
                rgb = np.stack([g ** .8, g ** 2, np.sin(g * 3.1) * .5], -1)
                ox, oy = j % C * W, j // C * (H + 16)
                im.paste(Image.fromarray((rgb * 255).clip(0, 255).astype('uint8')), (ox, oy + 16))
                dr.text((ox + 3, oy + 2), str(p.relative_to(root))[:-4] + f' {len(data[k+j][2])/FS:.2f}s', fill='white')
            im.save(sheet / f'sheet{k // (C * 6)}.png')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
