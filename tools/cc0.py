#!/usr/bin/env python3
"""CC0 素材截取：从 handoff 下载目录里截片段、变调、规整响度，写成库里的 ogg。
用法：python3 tools/cc0.py <素材目录 dl> [事件名前缀…]
每个片段：(包, 文件名开头, 起秒, 止秒, 音高倍率, 高通 Hz)；同一段素材只用在一个地方。"""
import os; os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from dsp import FS, finish, hpf, loudness

O = 'https://opengameart.org/content/'
PACK = {}      # 包目录 -> (标题, 作者, 链接)，由 oga-cc0.tsv 填
EVENTS = {}


def ev(name, zh, en, when, *clips, loop=None):
    EVENTS[name] = dict(zh=zh, en=en, when=when, n=len(clips), clips=[(c + (1.0, 60))[:6] if len(c) == 4 else (c + (60,))[:6] for c in clips], loop=loop)


P, G, F = 'Pain_sounds_by_EmoPreben', 'grunts_of_male_death_and_pain', 'Female_Hurt_Grunts_Groans'
V15, C80 = '15_vocal_male_strain_hurt_pain_jump_sounds', '80_CC0_creature_SFX'
ev('voice.hurt.male', '男子吃痛', 'Man grunts in pain', '男性受击', (P, '001', 0, .5), (P, '002', 0, .57), (P, '004', .1, .63), (P, '005', 0, .57), (V15, '004', .03, .6))
ev('voice.hurt.female', '女子吃痛', 'Woman cries in pain', '女性受击', (F, 'female', .47, 1.15), (F, 'female', 2.07, 2.72), (F, 'female', 3.69, 4.16), (F, 'female', 7.34, 8.14))
ev('voice.strain.male', '使劲闷哼', 'Man strains', '搬扛、硬撑、挣脱', (V15, '009', .03, .7), (V15, '005', .05, .47), (V15, '014', .08, .7))
ev('voice.death.male', '男子惨叫', 'Man cries out', '重伤、毙命', (G, 'death', 14.47, 16.1), (G, 'death', 23.9, 25.8), (G, 'death', 4.0, 6.1), (G, 'death', 36.0, 37.35))
ev('voice.scream.female', '女子惊叫', 'Woman screams', '受惊、重伤', ('Female_Scream_1', 'female', .55, 1.5), (F, 'female', 4.95, 6.15))
ev('voice.cough.old', '老人咳嗽', 'Old man coughs', '老者、病人', ('Old_Man_Cough', 'old', 0, 2.4), ('Old_Man_Cough', 'old', 0, 1.25, .92), ('Old_Man_Cough', 'old', 1.2, 2.35, 1.06))
ev('voice.cough.adult', '咳嗽', 'Coughing', '呛着、着凉', (C80, '017', 0, .43), (C80, '018', 0, .35), (C80, '019', 0, .84))
B = '10_Book_Page_Flips'
ev('ui.page.turn', '翻动书页', 'Page turns', '翻书、看秘籍', (B, '000', .12, .95), (B, '001', .05, .65), (B, '004', .15, .8), (B, '005', 0, .5), (B, '003', .1, .65))
ev('ui.scroll.open', '展开卷轴', 'Scroll unrolls', '展卷、看榜文', ('Book_Flip_Sounds', '006', .1, 1.5, .85, 90), ('Book_Flip_Sounds', '008', 0, 1.3, .85, 90))
K = 'coin_sounds'
ev('ui.coin', '铜钱作响', 'Coins clink', '付钱、收钱', ('Coin_Drop', 'coin', .42, 1.2), (K, 'coin', .35, 1.1), (K, 'coin', 6.9, 7.72), (K, 'coin', 9.56, 10.3), (K, 'coin', 12.6, 13.15))
D = 'Door_Open_Door_Close_Set'
ev('town.door.open', '木门推开', 'Wooden door opens', '开木门', (D, '016', 0, .85), (D, '010', 0, .6), (D, '014', 0, .45))
ev('town.door.close', '木门合上', 'Wooden door closes', '关木门', (D, '005', 0, .65), (D, '008', 0, .65), (D, '009', 0, .6))
ev('town.gate.creak', '柴门吱呀', 'Old gate creaks', '柴门、旧院门', ('Creaky_Door_Hinge_Spooky', 'creaky', .2, 3.2))
ev('town.dishes', '碗筷轻碰', 'Bowls clatter', '摆饭、收拾碗筷', *[('100_CC0_SFX', f'00{i}', 0, .8) for i in (3, 4, 5, 6)])
ev('town.dog.bark', '狗叫', 'Dog barks', '看门狗', ('Dog_sounds', '002', 0, .21), ('Dog_sounds', '003', 0, .33), ('Dog_sounds', '004', 0, .3), ('Dog_sounds', '005', 0, .39))
ev('town.dog.growl', '狗低吼', 'Dog growls', '狗示警', ('Dog_Growl', 'dog', 0, .61), ('Dog_Growl', 'dog', 0, .6, .84), ('Dog_Growl', 'dog', .05, .55, 1.15))
ev('town.horse.trot', '马蹄得得', 'Horse trots', '马、镖车经过', ('Horse_Trotting', 'Trot', .05, 4.1, 1, 90), ('Horse_Trotting', 'Trot', 4.2, 8.2, 1, 90))
ev('town.smith.hammer', '铁锤敲砧', 'Hammer rings on anvil', '铁匠打铁', ('Hammer_on_Anvil', 'forger', .05, 1.8), ('Hammer_on_Anvil', 'forger', .05, 1.4, .9), ('Hammer_on_Anvil', 'forger', .05, 1.1, 1.1))
A = 'Applause_in_a_large_hall_or_church'
ev('town.crowd.applause', '众人鼓掌', 'Crowd applauds', '擂台、卖艺收场', (A, 'app', 2, 5.5), (A, 'app', 12, 15.5), (A, 'app', 22, 25.5))
W = 'Fleshy_Bone_Break_Snap_SFX'
ev('body.bone.shatter', '骨裂皮开', 'Bone tears through', '开放性骨折', (W, '001', 0, .55), (W, '002', .03, .65), (W, '005', 0, .6), (W, '008', .04, .78))
S6 = '6_Short_water_splashes'
ev('move.water.splash', '踏水', 'Water splashes underfoot', '踏水、落水', (S6, '000', 0, .75), (S6, '002', 0, .72), (S6, '005', 0, 1.16))
ev('wild.bear.growl', '熊低吼', 'Bear growls', '熊示威', ('Bear_Growls', '003', 0, 1.19), ('Bear_Growls', '003', 0, 1.1, .82), ('Bear_Growls', '003', .1, 1.0, .92))
I = 'Ice_breaking_shattering'
C2 = '80_CC0_creture_SFX_2'
ev('wild.tiger.roar', '虎啸', 'Tiger roars', '虎扑、示威', (C2, '063', 0, .91, .72), (C2, '064', 0, 1.13, .75), (C2, '065', 0, .95, .72))
ev('wild.ice.crack', '冰面开裂', 'Ice cracks', '冰裂', (I, '000', 0, .45), (I, '001', .04, .4), (I, '002', .03, .7), (I, '003', .03, .7), (I, '004', .06, .84))
ev('wild.thunder', '雷声', 'Thunder', '雷击、天气', ('100_CC0_SFX_2', '092', 0, 5.26), ('100_CC0_SFX_2', '092', 0, 3.4, .8), ('100_CC0_SFX_2', '092', .5, 4.6, 1.12))
ev('ambience.crowd', '人声嘈杂', 'Crowd murmurs', '集市底噪，循环', ('Crowd_Shouting_Speaking_Ambience', 'crowd', 1, 16), loop=1.5)
ev('ambience.crickets', '夜虫', 'Crickets at night', '夜里野外，循环', ('Crickets_Ambient_Noise_loopable', 'crickets', .1, 11.3, 1, 300), loop=1.0)
ev('ambience.cave.drip', '洞中滴水', 'Water drips in a cave', '山洞，循环', ('Dripping_water_loop', 'atmos', 0, 15), loop=1.0)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'src/main/resources/assets/meridian_sounds/sounds'
LOOP_LUFS = -26.0


def path(name, i):
    return OUT / (name.replace('.', '/') + f'_{"abcdefgh"[i]}.ogg')


def source(dl, pack, stem):
    m = [p for p in sorted((dl / pack).iterdir()) if p.name.startswith(stem) and p.suffix.lower() in ('.flac', '.wav', '.ogg', '.mp3')]
    if not m:
        raise SystemExit(f'缺素材 {pack}/{stem}')
    return m[0]


def render(job):
    dl, name, i = job
    e = EVENTS[name]; pack, stem, a, b, rate, hp = e['clips'][i]
    p = source(dl, pack, stem)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(a), '-t', str(b - a), '-i', str(p), '-ac', '1', '-ar', str(int(FS / rate)), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    x = hpf(np.frombuffer(raw, '<f4').astype(float), hp)
    if len(x) < .1 * FS or np.abs(x).max() < 1e-3:
        raise SystemExit(f'{name}/{i} 截出来是空的')
    if e['loop']:                                     # 尾巴叠到开头，首尾相接
        k = int(e['loop'] * FS); w = np.linspace(0, np.pi / 2, k)
        y = x[:-k].copy(); y[:k] = y[:k] * np.sin(w) + x[-k:] * np.cos(w)
        x = y * 10 ** ((LOOP_LUFS - loudness(y)) / 20)
        x *= min(1, .79 / np.abs(x).max())
    else:
        x = finish(x, fade_in=.004, fade_out=.25 if b - a > 3 else .04)
    q = path(name, i); q.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(3):                                # 高频素材编码后峰值会涨，超了就降一点重编
        encode(x, q)
        y = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(q), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, '<f4')
        if np.abs(y).max() <= .89:
            break
        x = x * .84 / np.abs(y).max()
    return name


def encode(x, q):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(FS), '-ac', '1', '-i', '-', '-c:a', 'libvorbis', '-q:a', '4', '-map_metadata', '-1',
                    '-fflags', '+bitexact', '-flags:a', '+bitexact', str(q)], input=x.astype('<f4').tobytes(), check=True)


if __name__ == '__main__':
    dl = Path(sys.argv[1])
    seen = [c[:5] for e in EVENTS.values() for c in e['clips']]
    assert len(seen) == len(set(seen)), '有素材片段用了两次'
    jobs = [(dl, n, i) for n, e in EVENTS.items() if not sys.argv[2:] or n.startswith(tuple(sys.argv[2:])) for i in range(e['n'])]
    with ThreadPoolExecutor(4) as ex:
        print(len(list(ex.map(render, jobs))), '个文件')
