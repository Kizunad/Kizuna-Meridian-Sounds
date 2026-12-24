#!/usr/bin/env python3
"""试听片：每类一条 mp4，画面报幕（中文名、事件名、何时播、第几个变体），下方走波形。
用法：kz-render -- python3 tools/demo.py <输出目录> [类别…]"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from dsp import FS
from synth import EVENTS as SYN, path
from cc0 import EVENTS as CC0
from voice import ready

EVENTS = {**SYN, **CC0, **ready()}

CLASSES = {'weapon': ('兵器', '1-兵器挥空、出鞘、弓'), 'hit': ('命中', '2-命中和格挡'), 'body': ('身体和治疗', '3-身体和治疗'),
           'voice': ('人声', '4-人声'), 'ui.town': ('界面和城镇', '5-界面和城镇'), 'qi': ('真炁内功', '7-真炁内功'), 'restraint.status': ('束缚和状态', '9-束缚和状态'), 'thrown': ('暗器', '10-暗器'), 'move.wild.ambience': ('野外和氛围', '6-移动、野外和氛围')}
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)


def ts(s):
    return f'{int(s // 3600)}:{int(s // 60) % 60:02d}:{s % 60:05.2f}'


for key in sys.argv[2:] or CLASSES:
    title, name = CLASSES[key]
    audio, lines, now = [np.zeros(FS)], [], 1.0
    ev = [(n, e) for n, e in EVENTS.items() if n.split('.')[0] in key.split('.')]
    for k, (n, e) in enumerate(ev):
        start = now
        for i in range(e['n']):
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path(n, i)), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
            x = np.concatenate([np.zeros(int(.25 * FS)), np.frombuffer(raw, '<f4')[:int(6 * FS)], np.zeros(int(.45 * FS))])
            lines.append((now, now + len(x) / FS, 'V', f'变体 {i + 1} / {e["n"]}'))
            audio.append(x); now += len(x) / FS
        audio.append(np.zeros(int(.5 * FS))); now += int(.5 * FS) / FS
        lines += [(start, now, 'T', e['zh']), (start, now, 'S', f'{n}\\N{e["when"]}'), (start, now, 'H', f'{title}　{k + 1} / {len(ev)}')]
    style = lambda s, size, al, mv, col: f'Style: {s},Noto Serif CJK SC,{size},{col},&H00101010,&H00101010,0,0,0,0,100,100,0,0,1,2,0,{al},40,40,{mv},1'
    ass = '\n'.join(['[Script Info]', 'ScriptType: v4.00+', 'PlayResX: 960', 'PlayResY: 540', '[V4+ Styles]',
                     'Format: Name,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding'
                     .replace('Name,Fontsize', 'Name,Fontname,Fontsize'),
                     style('H', 26, 7, 28, '&H00A0B4C8'), style('T', 64, 8, 110, '&H00F0F0F0'), style('S', 26, 8, 215, '&H00B8C8D8'), style('V', 30, 2, 24, '&H0060C0F0'),
                     '[Events]', 'Format: Layer,Start,End,Style,Text'] + [f'Dialogue: 0,{ts(a)},{ts(b)},{s},{t}' for a, b, s, t in lines])
    with tempfile.TemporaryDirectory(dir=out) as d:
        d = Path(d)
        (d / 's.ass').write_text(ass)
        np.concatenate(audio).astype('<f4').tofile(d / 'a.raw')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(FS), '-ac', '1', '-i', 'a.raw', '-filter_complex',
                        f'color=0x1b1f24:s=960x540:r=25:d={now:.2f}[b];[0:a]showwaves=s=960x170:mode=cline:rate=25:colors=0x60a0c0:scale=sqrt[w];'
                        '[b][w]overlay=0:310:shortest=1,ass=s.ass,format=yuv420p[v]', '-map', '[v]', '-map', '0:a', '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '26', '-threads', '2', '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str((out / f'{name}.mp4').resolve())], cwd=d, check=True)
    print(name, round(now, 1), '秒', len(ev), '个事件')
