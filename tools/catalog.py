#!/usr/bin/env python3
"""由事件表生成 sounds.json、中英字幕、CREDITS.md 和 CATALOG.md。用法：python3 tools/catalog.py [CATALOG 输出路径]"""
import json, sys
from pathlib import Path
from check import head
import re
from synth import EVENTS as SYN, OUT, ROOT, path
from cc0 import EVENTS as CC0
from voice import ready

TTSV = ready()

EVENTS = {**SYN, **CC0, **TTSV}
assert len(EVENTS) == len(SYN) + len(CC0) + len(TTSV)
# 包目录 -> (标题, 作者, 链接)
PACK = {re.sub(r'\W+', '_', r[1].replace('&amp;', '&')).strip('_'): r[1:4] for r in (l.split('\t') for l in (Path(__file__).with_name('oga-cc0.tsv')).read_text().splitlines())}

A = OUT.parent
MOD = 'meridian_sounds'


def secs(p):
    b = p.read_bytes(); k = b.rfind(b'OggS')
    return int.from_bytes(b[k + 6:k + 14], 'little') / 44100


sounds, zh, en, rows, cred = {}, {}, {}, [], []
for n, e in EVENTS.items():
    key = f'subtitles.{MOD}.{n}'
    zh[key], en[key] = e['zh'], e['en']
    fs = [path(n, i) for i in range(e['n'])]
    rel = [str(f.relative_to(OUT))[:-4] for f in fs]
    sounds[n] = {'subtitle': key, 'sounds': [f'{MOD}:{r}' for r in rel]}
    rows.append(f'| `{MOD}:{n}` | {e["zh"]} | {e["when"]} | {len(fs)} | ' + '、'.join(f'{r}.ogg（{secs(f):.2f}s）' for r, f in zip(rel, fs)) + (' | OpenGameArt | CC0 |' if n in CC0 else ' | 语音合成 | 见 CREDITS |' if n in TTSV else ' | 合成 | 本项目自制 |'))
    if n in CC0:
        for r, (pk, stem, a, b, rate, hp) in zip(rel, e['clips']):
            t, who, url = PACK[pk]
            cred.append(f'| {r}.ogg | [{t}]({url})，文件名以 {stem} 开头 | {who} | CC0；截 {a}–{b} 秒，高通 {hp} Hz' + (f'，变调 ×{rate}' if rate != 1 else '') + ('，首尾叠成循环' if e['loop'] else '') + '，规整响度 |')
    elif n in TTSV:
        cred += [f'| {r}.ogg | Qwen3-TTS VoiceDesign，念「{text}」 | 本项目 | 文字描述的音色：{who}；裁静音、规整响度 |' for r, (who, text) in zip(rel, e['lines'])]
    else:
        cred += [f'| {r}.ogg | tools/synth.py（{n}，变体 {i + 1}） | 本项目 | 自制合成，未用任何外部素材 |' for i, r in enumerate(rel)]
    assert all(head(f) == 'vorbis,44100,1' for f in fs), n


def dump(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


(ROOT / 'src/main/resources/meridian_sounds_events.txt').write_text('\n'.join(sounds) + '\n')
dump(A / 'sounds.json', sounds); dump(A / 'lang/zh_cn.json', zh); dump(A / 'lang/en_us.json', en)
TTS = '''## 语音合成所用模型

人声（voice.*）由 Qwen3-TTS-12Hz-1.7B-VoiceDesign 生成，音色只用文字描述，没有使用任何真人录音作参考。

- 权重：https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign ，提交 5ecdb67327fd37bb2e042aab12ff7391903235d3
- 模型卡许可行：`license: apache-2.0`；官方代码仓 https://github.com/QwenLM/Qwen3-TTS 的 LICENSE 为 Apache-2.0（Copyright 2026 Alibaba Cloud）
- 核对日期：2026-12-23
'''
(ROOT / 'CREDITS.md').write_text('# 音效来源与许可\n\n| 文件 | 来源 | 作者 | 许可和改动 |\n|---|---|---|---|\n' + '\n'.join(cred) + '\n\n' + (TTS if TTSV else ''))
total = sum(path(n, i).stat().st_size for n, e in EVENTS.items() for i in range(e['n']))
text = (f'# 通用音效库清单\n\n{len(EVENTS)} 个事件，{len(cred)} 个文件，{total / 1024:.0f} KB。单声道 44.1 kHz ogg vorbis；'
        '响度统一到 400 ms 窗最大瞬时 −18 LUFS，成品峰值目标 −2 dBFS。循环底噪 −26。由 tools/catalog.py 生成，别手改。\n\n'
        '| 事件 | 字幕 | 何时播 | 变体 | 文件（时长） | 来路 | 许可 |\n|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(text)
print(len(EVENTS), '个事件', len(cred), '个文件', total // 1024, 'KB')
