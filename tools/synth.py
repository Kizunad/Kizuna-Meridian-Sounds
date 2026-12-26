#!/usr/bin/env python3
"""合成类音效。每个事件一个函数 f(rng, v)，v 是变体序号；种子由「事件名/变体」定，重跑结果逐位相同。
用法：python3 tools/synth.py [事件名前缀…]    写进 src/main/resources/assets/meridian_sounds/sounds/
"""
import os, subprocess, sys, zlib
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from dsp import *

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'src/main/resources/assets/meridian_sounds/sounds'
EVENTS = {}


def event(name, n, zh, en, when, loop=0, overlap=0):
    def deco(fn):
        EVENTS[name] = dict(fn=fn, n=n, zh=zh, en=en, when=when, loop=loop, overlap=overlap)
        return fn
    return deco


def pick(v, *xs):
    return xs[v % len(xs)]


# ---------- 挥空 ----------
def swish(rng, dur, peak, lo, hi, width, sharp, whistle=0.0, body=0.0, rough=0.25):
    """破风：通带中心随速度先升后降；whistle 是刃口的哨音，body 是大件带起的低风。"""
    rise, fall = peak * 0.42, (dur - peak) * 0.36

    def g(t, f):
        s = bell(t, peak, rise, fall)
        fc = lo + (hi - lo) * s
        y = s ** sharp * band(f, fc, width) * (f / 1000) ** -0.25
        if whistle:
            y = y + whistle * s ** (sharp + 1.5) * band(f, fc * 1.55, 0.05)
        if body:
            y = y + body * s ** 1.3 * band(f, 130 + 160 * s, 0.7)
        return y
    x = tfnoise(rng, dur, g)
    return x * slow(rng, dur, 45, rough)


@event('weapon.sword.swing', 3, '剑刃破风', 'Sword cuts the air', '剑类挥空、起手')
def _(r, v):
    return swish(r, pick(v, .34, .42, .30), pick(v, .13, .19, .10), 700, pick(v, 4200, 3500, 5200), .55, 2.2, whistle=pick(v, 1.2, .8, 1.6))


@event('weapon.blade.swing', 3, '刀锋劈风', 'Blade sweeps', '刀、斧挥空')
def _(r, v):
    return swish(r, pick(v, .42, .5, .38), pick(v, .17, .24, .13), 350, pick(v, 2300, 1800, 2800), .75, 1.9, whistle=.35, body=.7)


@event('weapon.polearm.swing', 3, '长杆抡风', 'Polearm whirls', '枪、棍挥空')
def _(r, v):
    x = swish(r, pick(v, .55, .65, .36), pick(v, .24, .3, .12), 220, pick(v, 1100, 900, 1700), .6, 1.6, body=.9, rough=.2)
    if v < 2:   # 杆身颤动带来的呜呜声；第三个变体是直刺，没有
        t = tt(len(x) / FS)
        x *= 1 + .45 * np.sin(2 * np.pi * pick(v, 17, 13) * t)
    return x


@event('weapon.hammer.swing', 2, '重锤带风', 'Heavy weapon heaves', '锤、鞭、锏挥空')
def _(r, v):
    return swish(r, pick(v, .62, .75), pick(v, .32, .42), 110, pick(v, 620, 480), .8, 1.5, body=2.2, rough=.18)


@event('weapon.fist.swing', 3, '拳掌带风', 'Fist whips past', '拳、掌、肘挥空')
def _(r, v):
    x = swish(r, pick(v, .22, .27, .32), pick(v, .09, .11, .15), 300, pick(v, 1700, 1400, 1100), .8, 1.8, body=.5)
    t0 = pick(v, .1, .13, .17)   # 袖口抖一下
    cloth = tfnoise(r, .09, lambda t, f: band(f, 2600, .7) * bell(t, .012, .006, .02))
    return put(np.concatenate([x, silence(.05)]), cloth, t0, 1.1)


@event('weapon.throw.release', 3, '暗器出手', 'Hidden weapon flies', '飞刀、镖、石子出手')
def _(r, v):
    x = swish(r, .3, .045, 1500, pick(v, 6500, 5200, 7600), .4, 1.6, whistle=1.2)
    t = tt(.3)
    x *= 1 + pick(v, .7, .5, .8) * np.sin(2 * np.pi * pick(v, 46, 33, 60) * t)   # 翻转
    return x


# ---------- 金属 ----------
BAR = np.array([1, 2.756, 5.404, 8.933, 13.34, 18.64])


def steel(rng, dur, base, ring, bright=0.6, extra=22, beat=0.003):
    """钢条的模态：自由梁的弯曲模态，加一把随机的扭转和板面模态。"""
    f = np.concatenate([base * BAR * rng.uniform(.985, 1.015, 6), base * rng.uniform(1.8, 16, extra)])
    a = (f / base) ** (-1 + bright) * rng.uniform(.5, 1, len(f))
    a[0] *= .4
    a[6:] *= .6
    d = ring * (f / 1000) ** -0.35 * rng.uniform(.7, 1.2, len(f))
    return modes(rng, dur, f, d, a, beat=beat) / np.sqrt(np.sum(a ** 2))


def scrape(rng, dur, f0, f1, base, amp=lambda t: 1.0):
    """刃贴着东西滑：带细齿的噪声，激起一点金属共振。"""
    t = tt(dur)
    n = tfnoise(rng, dur, lambda tt_, f: band(f, f0 + (f1 - f0) * tt_ / dur, .45) + .25 * band(f, base * 5.4, .12) + .3 * band(f, base * 8.9, .1))
    teeth = 1 + .5 * np.sign(np.sin(2 * np.pi * np.cumsum(slow(rng, dur, 30, .3)) * 140 / FS))
    x = n * lpf(teeth, 1200)
    return x / (np.std(x) + 1e-9) * .3 * amp(t)


@event('weapon.sword.draw', 2, '长剑出鞘', 'Sword unsheathed', '拔剑')
def _(r, v):
    d = pick(v, .34, .46)
    x = silence(1.3)
    put(x, tick(r, .08, .012, 900), 0, .5)
    put(x, scrape(r, d, 2200, pick(v, 6500, 5600), 760, lambda t: (t / d) ** .8 * np.minimum(1, (d - t) / .015)), .02, .9)
    put(x, steel(r, 1.2, pick(v, 830, 720), .28, .75), d, .55)
    return room(r, x)


@event('weapon.sword.sheathe', 2, '长剑归鞘', 'Sword sheathed', '收剑')
def _(r, v):
    d = pick(v, .3, .4)
    x = silence(.9)
    put(x, scrape(r, d, 5200, 1500, 760, lambda t: np.minimum(1, t / .02) * (1 - .7 * t / d)), 0, .7)
    put(x, tick(r, .1, .018, 700, 1.0), d, 1.6)
    put(x, thump(r, .12, 260, 150, .03), d, .6)
    put(x, steel(r, .4, 1500, .035, .4), d + .004, .35)
    return room(r, x)


@event('weapon.blade.draw', 2, '钢刀出鞘', 'Blade drawn', '拔刀')
def _(r, v):
    d = pick(v, .24, .32)
    x = silence(1.0)
    put(x, thump(r, .1, 300, 180, .02), 0, .4)
    put(x, scrape(r, d, 1300, pick(v, 3800, 3200), 480, lambda t: (t / d) ** .5 * np.minimum(1, (d - t) / .01)), .015, 1.0)
    put(x, steel(r, .8, pick(v, 510, 440), .16, .6), d, .5)
    return room(r, x)


@event('weapon.blade.sheathe', 2, '钢刀入鞘', 'Blade sheathed', '收刀')
def _(r, v):
    d = pick(v, .22, .3)
    x = silence(.8)
    put(x, scrape(r, d, 3000, 900, 480, lambda t: np.minimum(1, t / .015) * (1 - .6 * t / d)), 0, .7)
    put(x, thump(r, .15, 220, 110, .035), d, 1.0)
    put(x, tick(r, .1, .014, 1100, 1.0), d, 1.5)
    return room(r, x)


# ---------- 弓弩 ----------
def creak(rng, dur, r0, r1, res, q=.03):
    """粘滑：越拉越密的小顿挫敲着木头的共振。"""
    x = silence(dur + .1)
    t = 0.0
    while t < dur:
        k = t / dur
        g = modes(rng, .05, np.array(res) * rng.uniform(.96, 1.04), [q * .35] * len(res), [1, .6, .4][:len(res)])
        put(x, g, t, rng.uniform(.4, 1) * (.35 + .65 * k))
        t += 1 / (r0 + (r1 - r0) * k) * rng.uniform(.6, 1.5)
    return x


@event('weapon.bow.draw', 2, '弓弦拉紧', 'Bowstring tightens', '开弓')
def _(r, v):
    d = pick(v, .7, .95)
    x = creak(r, d, 22, pick(v, 75, 60), pick(v, [520, 1240, 2300], [430, 1050, 2050]))
    s = tfnoise(r, d, lambda t, f: band(f, 900 + 1500 * t / d, .6) * (.3 + t / d))
    return put(x, s, 0, .35 * np.std(x) / np.std(s))


@event('weapon.bow.release', 3, '弓弦崩响', 'Bowstring snaps', '放箭')
def _(r, v):
    x = silence(.6)
    put(x, pluck(r, .5, pick(v, 98, 118, 84), pick(v, .93, .92, .94), .55), 0, 1.0)
    put(x, tick(r, .08, .008, 1800, 1.0), 0, 1.2)
    put(x, modes(r, .2, [310, 690, 1300], [.03, .02, .012], [1, .6, .4]), .002, .35)
    put(x, swish(r, .3, .04, 900, 3600, .5, 1.6), .01, .9)
    return x


@event('weapon.crossbow.load', 2, '弩机上弦', 'Crossbow cocks', '弩张弦、挂机')
def _(r, v):
    d = pick(v, .6, .8)
    x = silence(d + .4)
    put(x, creak(r, d, 14, pick(v, 34, 28), [340, 860, 1750], .035), 0, .5)       # 弩臂比弓硬，顿挫稀而沉
    put(x, tfnoise(r, d, lambda t, f: band(f, 700 + 900 * t / d, .5) * (.2 + t / d)), 0, .25)
    put(x, tick(r, .04, .004, 2600), d, 2.2)                                      # 弦挂上铜牙，先轻后重两响
    put(x, steel(r, .2, 1300, .03, .5), d, .5)
    put(x, thump(r, .1, 330, 190, .02), d + .05, .5)
    put(x, tick(r, .05, .006, 1500), d + .05, 2.6)
    return room(r, x)


@event('weapon.crossbow.release', 3, '弩箭击发', 'Crossbow fires', '扣悬刀放弩')
def _(r, v):
    x = silence(.6)
    put(x, tick(r, .03, .003, 3200), 0, 1.4)                                      # 悬刀松脱
    at = .018
    put(x, tick(r, .1, .012, pick(v, 900, 760, 1050), .9), at, 3.2)               # 弩臂砸到底
    put(x, thump(r, .2, pick(v, 240, 205, 275), 105, .035), at, .8)
    put(x, modes(r, .25, np.array([210, 505, 940, 1610]) * pick(v, 1, .9, 1.12), [.045, .03, .018, .012], [1, .8, .5, .3]), at, .4)
    put(x, swish(r, .22, .03, 1300, pick(v, 4800, 4200, 5400), .45, 1.6), at + .01, .8)
    return room(r, x)


# ---------- 命中 ----------
def wet(rng, dur, fc=1400):
    """湿润的皮肉声：一串极短、音高下滑的小泡。"""
    x = silence(dur)
    for _ in range(int(dur * 150)):
        at = dur * rng.beta(1.1, 3)
        f = fc * rng.uniform(.5, 1.7)
        put(x, thump(rng, .02, f * 1.5, f, .004, .004), at, rng.uniform(.2, 1) * (1 - at / dur))
    return x


@event('hit.flesh.slash', 3, '利刃割肉', 'Blade cuts flesh', '刀剑砍中无甲的身体')
def _(r, v):
    x = silence(.5)
    put(x, tfnoise(r, .22, lambda t, f: band(f, 3600 - 9000 * t, .6) * bell(t, .025, .01, .05)), 0, 1.8)
    put(x, thump(r, .2, pick(v, 210, 180, 240), 85, .045), .012, .7)
    put(x, wet(r, pick(v, .2, .28, .16), pick(v, 1300, 1050, 1600)), .02, .28)
    return x


@event('hit.flesh.pierce', 2, '利器入肉', 'Point sinks in', '枪尖、箭、匕首扎中身体')
def _(r, v):
    x = silence(.4)
    put(x, tick(r, .05, .006, 2600, .9), 0, 1.8)
    put(x, thump(r, .18, pick(v, 300, 260), 110, .03, .015), .003, .5)
    put(x, tick(r, .1, .016, 700, .7), .003, 1.1)
    put(x, tfnoise(r, .14, lambda t, f: band(f, 1500 - 5000 * t, .5) * bell(t, .03, .012, .035)), .01, 1.3)
    put(x, wet(r, .13, pick(v, 900, 1200)), .03, .22)
    return x


@event('hit.flesh.blunt', 3, '钝击到肉', 'Blunt blow lands', '拳脚、棍、锤打中身体')
def _(r, v):
    x = silence(.45)
    put(x, thump(r, .35, pick(v, 190, 160, 220), pick(v, 72, 62, 85), pick(v, .055, .07, .045)), 0, .6)
    put(x, tick(r, .12, .022, pick(v, 480, 380, 620), .9), 0, 2.2)
    put(x, tfnoise(r, .12, lambda t, f: band(f, 2200, .7) * bell(t, .006, .003, .018)), 0, .8)
    return x


@event('hit.armor.leather', 3, '打在皮甲上', 'Leather armor takes a blow', '打中皮甲')
def _(r, v):
    x = silence(.45)
    put(x, thump(r, .25, pick(v, 270, 230, 310), 130, .032), 0, .4)
    put(x, tick(r, .1, .016, pick(v, 1100, 850, 1400), .7), 0, 2.6)
    put(x, creak(r, .12, 60, 25, [700, 1500], .02), .05, .16)
    return x


@event('hit.armor.chain', 3, '打在锁子甲上', 'Mail rattles', '打中锁子甲')
def _(r, v):
    x = silence(.7)
    put(x, thump(r, .2, 200, 95, .035), 0, .25)
    for _ in range(pick(v, 60, 75, 48)):         # 几十个铁环互碰
        at = r.exponential(.07)
        f = r.uniform(2300, 7800)
        put(x, modes(r, .09, [f, f * 1.51, f * 2.3], [.012, .008, .005], [1, .6, .3]), at, r.uniform(.1, .5) * np.exp(-at / .12))
    return x


@event('hit.armor.plate', 3, '打在铁甲上', 'Plate armor clangs', '打中铁甲')
def _(r, v):
    x = silence(.9)
    b = pick(v, 310, 260, 370)                    # 弯过的甲片，模态密、收得快
    f = b * np.array([1, 1.58, 2.14, 2.65, 3.4, 4.2, 5.6, 7.1, 9.3, 12]) * r.uniform(.97, 1.03, 10)
    put(x, modes(r, .8, f, .11 * (f / 400) ** -.5, np.array([1, .9, .8, .8, .6, .6, .5, .4, .3, .2]), beat=.006), 0, .45)
    put(x, tick(r, .05, .004, 4200, .9), 0, 1.4)
    put(x, thump(r, .2, 190, 100, .04), 0, .6)
    return room(r, x)


@event('hit.shield.wood', 3, '木盾挡下', 'Wooden shield blocks', '木盾格挡')
def _(r, v):
    x = silence(.6)
    b = pick(v, 185, 160, 215)
    f = b * np.array([1, 1.9, 2.7, 3.9, 5.3, 7.4]) * r.uniform(.96, 1.04, 6)
    put(x, modes(r, .4, f, [.06, .042, .03, .02, .014, .01], [.7, .9, .9, .7, .5, .35]), 0, .35)
    put(x, tick(r, .08, .011, 1300, 1.0), 0, 2.4)
    if v == 2:                                    # 盾边铁箍跟着响一下
        put(x, steel(r, .3, 900, .05, .3), .004, .2)
    return room(r, x)


@event('hit.parry', 4, '兵刃格开', 'Weapon parried', '兵器格挡、拨开')
def _(r, v):
    x = silence(1.1)
    put(x, tick(r, .04, .003, 5200, .8), 0, 1.6)
    put(x, steel(r, 1.0, pick(v, 640, 760, 560, 690), pick(v, .2, .16, .25, .12), .75), 0, .8)
    put(x, steel(r, .8, pick(v, 910, 1030, 820, 1240), .13, .7), .003, .55)
    d = pick(v, .12, .2, .08, .26)
    put(x, scrape(r, d, 5200, 3400, 700, lambda t: 1 - t / d), .012, pick(v, .25, .45, .15, .5))
    return room(r, x)


@event('hit.clash', 3, '兵刃硬撞', 'Weapons clash', '两件兵器全力相撞')
def _(r, v):
    x = silence(1.6)
    put(x, tick(r, .06, .005, 3200, 1.1), 0, 2.0)
    put(x, thump(r, .2, 260, 120, .035), 0, .7)
    put(x, steel(r, 1.5, pick(v, 420, 350, 480), pick(v, .38, .45, .3), .7, extra=28, beat=.005), 0, .9)
    put(x, steel(r, 1.2, pick(v, 570, 610, 730), .28, .7, extra=24), .002, .7)
    if v == 1:                                    # 弹开又碰一下
        put(x, steel(r, .7, 640, .15, .7), .085, .45); put(x, tick(r, .04, .003, 5000), .085, .8)
    return room(r, x, .12, .16)


# ---------- 身体和治疗 ----------
def cracks(rng, dur, n, fc, spread=1.0):
    x = silence(dur)
    for i in range(n):
        at = 0 if i == 0 else dur * .6 * rng.beta(1, 2.5) * spread
        f = fc * rng.uniform(.6, 1.7)
        put(x, modes(rng, .05, [f, f * 1.7, f * 2.9], [.006, .004, .002], [1, .7, .5]), at, rng.uniform(.35, 1) if i else 1.2)
        put(x, tick(rng, .02, .002, f * 2.2, .8), at, .8)
    return x


@event('body.bone.break', 3, '骨头折断', 'Bone breaks', '骨折')
def _(r, v):
    x = cracks(r, .35, pick(v, 9, 14, 6), pick(v, 1150, 950, 1350))
    put(x, thump(r, .2, 190, 90, .03), 0, .3)
    return put(x, wet(r, .15, 900), .03, .12)


@event('body.joint.reset', 2, '关节归位', 'Joint pops back', '脱臼复位')
def _(r, v):
    at = pick(v, .16, .24)
    x = silence(.55)
    put(x, creak(r, at, 45, 90, [480, 1100], .02), 0, .16)
    put(x, thump(r, .15, 420, 130, .022, .008), at, 1.1)      # 闷的一声「咯」
    put(x, modes(r, .06, [820, 1500], [.008, .005], [1, .6]), at, .9)
    return x


@event('body.bandage.wrap', 3, '缠上绷带', 'Bandage wraps', '缠绷带，一圈一声')
def _(r, v):
    d = pick(v, .6, .75, .5)
    x = tfnoise(r, d, lambda t, f: band(f, 1500 + 1500 * bell(t, d * .45, d * .2, d * .25), .7)
                * (bell(t, d * .4, d * .16, d * .2) + .5 * bell(t, d * .8, .04, .05)))
    x *= 1 + .5 * np.sin(2 * np.pi * np.cumsum(slow(r, d, 12, .4)) * 85 / FS)     # 布纹
    return rustle(r, x, 160, .8)


@event('body.cloth.tear', 3, '撕开布条', 'Cloth tears', '撕布')
def _(r, v):
    d = pick(v, .42, .6, .3)
    x = silence(d + .1)
    t = 0.0
    while t < d:                                  # 一根根线崩断，越撕越快
        k = t / d
        put(x, tick(r, .012, .0018, r.uniform(2200, 5200) * (1 + .3 * k), .6), t, r.uniform(.3, 1) * (.5 + .5 * k))
        t += r.exponential(1 / (190 + 330 * k))
    n = tfnoise(r, d, lambda tt_, f: band(f, 2600 + 1600 * tt_ / d, .6) * np.minimum(1, tt_ / .03) * np.minimum(1, (d - tt_) / .03 + .02))
    return put(x, n, 0, .5 * np.std(x) / np.std(n))


@event('body.salve.apply', 2, '抹上药膏', 'Salve is spread', '敷药')
def _(r, v):
    d = .75
    x = silence(d + .1)
    for c in pick(v, (.18, .5), (.15, .36, .58)):              # 抹两三下
        put(x, rustle(r, tfnoise(r, .28, lambda t, f: band(f, 750 + 900 * t / .28, .55) * bell(t, .11, .045, .06)), 120, .7), c - .11, 1.0)
        put(x, wet(r, .16, 650), c - .05, .10)
    return x


@event('body.splint.fix', 2, '夹板绑紧', 'Splint tightened', '上夹板')
def _(r, v):
    x = silence(.9)
    for at, b in pick(v, ((0, 620), (.13, 540)), ((0, 700), (.2, 610), (.3, 660))):
        put(x, modes(r, .12, b * np.array([1, 2.6, 4.9]), [.016, .01, .006], [1, .6, .35]), at, .7)
        put(x, tick(r, .03, .004, 2400), at, .6)
    at = pick(v, .3, .42)
    put(x, rustle(r, tfnoise(r, .28, lambda t, f: band(f, 1500 + 3500 * t, .6) * bell(t, .16, .07, .03))), at, 1.1)   # 勒紧
    put(x, creak(r, .15, 40, 70, [560, 1300], .02), at + .12, .18)
    return x


@event('body.arrow.extract', 2, '拔出箭头', 'Arrow pulled free', '拔箭')
def _(r, v):
    d = pick(v, .26, .38)
    x = silence(d + .4)
    put(x, tfnoise(r, d, lambda t, f: band(f, 700 + 900 * t / d, .45) * (.2 + .8 * t / d) * np.minimum(1, (d - t) / .01 + .01)), 0, 1.0)
    put(x, wet(r, d, 800), 0, .10)
    put(x, thump(r, .1, 300, 620, .018, .02), d, .7)          # 离肉的「啵」，音往上走
    put(x, wet(r, .2, 1100), d, .25)
    return x


@event('body.fall', 3, '身子倒地', 'Body falls', '倒地、被打翻')
def _(r, v):
    x = silence(1.0)
    hits = pick(v, ((0, 1.0), (.14, .6), (.23, .35)), ((0, .7), (.1, 1.0)), ((0, 1.0), (.2, .4), (.31, .3), (.4, .2)))
    for at, g in hits:
        put(x, thump(r, .35, 130, r.uniform(55, 72), .06), at, .6 * g)
        put(x, tick(r, .16, .032, r.uniform(300, 520), .9), at, 2.0 * g)
        put(x, rustle(r, tfnoise(r, .2, lambda t, f: band(f, 2400, .8) * bell(t, .02, .01, .05))), at, .8 * g)   # 衣裳和尘土
    return x


@event('body.roll', 2, '就地翻滚', 'Body rolls', '翻滚闪避')
def _(r, v):
    d = pick(v, .65, .8)
    x = tfnoise(r, d, lambda t, f: band(f, 1300, .9) * (bell(t, .14, .06, .1) + .8 * bell(t, d * .65, .09, .1)))
    x = rustle(r, x, 140, .8)
    x = np.concatenate([x, silence(.15)])
    for at, g in ((.12, .5), (d * .45, .35), (d * .72, .5)):
        put(x, thump(r, .2, 120, 60, .05), at, g * .5)
        put(x, tick(r, .1, .02, 420), at, g * .4)
    return x


@event('body.pant', 3, '粗重喘息', 'Heavy panting', '力竭、受伤后的喘')
def _(r, v):
    k = pick(v, 1.0, .84, 1.2)                                # 声道长短：中、壮、瘦小
    x = silence(1.9)

    def breath(d, f1, f2, f3, tilt):
        return tfnoise(r, d, lambda t, f: bell(t, d * .4, d * .19, d * .24) * (f / 1000) ** -tilt *
                       (band(f, f1 * k, .2) + .75 * band(f, f2 * k, .16) + .45 * band(f, f3 * k, .16) + .06))
    at = 0.0
    for i in range(2):
        a, b = r.uniform(.34, .42), r.uniform(.42, .52)
        put(x, breath(a, 480, 1750, 2900, .0), at, .6)        # 吸：亮、短
        put(x, breath(b, 720, 1250, 2500, .5), at + a, 1.0)   # 呼：暗、长
        at += a + b + .03
    return x


# ---------- 野外 ----------
@event('wild.wind.gust', 3, '一阵山风', 'Mountain wind gusts', '山口、崖边')
def _(r, v):
    d = pick(v, 4.2, 5.0, 3.4)
    pk = d * pick(v, .4, .5, .35)
    drift = np.interp(np.linspace(0, d, 400), np.linspace(0, d, 9), r.uniform(-.35, .35, 9))   # 风口忽高忽低

    def g(t, f):
        s = bell(t, pk, d * .17, d * .2)
        fc = pick(v, 330, 260, 420) * 2 ** (1.1 * s + np.interp(t, np.linspace(0, d, 400), drift))
        return s * (band(f, fc, .7) + .35 * band(f, fc * 3.1, .5) * s + .5 * band(f, 110, .7))
    return tfnoise(r, d, g, n=2048, hop=512) * slow(r, d, 5, .3)


# ---------- 城镇 ----------
@event('town.bell.temple', 3, '寺钟', 'Temple bell tolls', '寺庙报时、晨钟')
def _(r, v):
    f = pick(v, 118, 98, 140)
    p = np.array([.5, 1, 1.19, 1.5, 2, 2.52, 3.01, 4.1, 5.35, 6.7])
    x = modes(r, 6.0, f * p, 2.6 * p ** -.75, [.22, .7, .8, .5, 1, .6, .55, .4, .25, .15], attack=.003, beat=.004)
    put(x, tick(r, .2, .03, 420, 1.0), 0, 1.2)        # 木杵撞上去的闷声
    return room(r, x, .2, .2)


@event('town.drum.big', 3, '大鼓', 'Big drum beats', '擂台、开市、衙门')
def _(r, v):
    x = silence(1.6)
    f = pick(v, 74, 66, 84)
    for at, g in pick(v, ((0, 1),), ((0, 1), (.42, .8)), ((0, .7), (.16, .7), (.32, 1))):
        put(x, modes(r, 1.0, f * np.array([1, 1.59, 2.14, 2.65, 3.5, 4.6]), [.28, .17, .12, .09, .05, .03], [.7, .9, .9, .8, .6, .45], attack=.0015), at, g * .4)
        put(x, tick(r, .12, .022, 520, 1.0), at, g * 3)
    return room(r, x, .12, .15)


@event('town.clapper.watch', 3, '梆子', 'Watch clapper knocks', '更夫打更')
def _(r, v):
    x = silence(1.9)
    f = pick(v, 640, 580, 710)
    for at in pick(v, (0, .55), (0, .28, .9), (0, .45, .9, 1.1)):
        put(x, modes(r, .2, f * np.array([1, 2.42, 3.9]) * r.uniform(.99, 1.01), [.045, .02, .01], [1, .5, .3]), at, r.uniform(.8, 1))
        put(x, tick(r, .02, .002, 2600), at, 1.0)
    return room(r, x, .16, .3)


@event('town.abacus', 3, '算盘珠响', 'Abacus beads click', '掌柜算账')
def _(r, v):
    x = silence(1.5); t = 0.0
    while t < pick(v, 1.0, 1.35, .75):
        f = r.uniform(2100, 3300)
        put(x, modes(r, .05, [f, f * 1.7], [.007, .004], [1, .5]), t, r.uniform(.4, 1))
        if r.random() < .5:
            put(x, modes(r, .05, [f * .93, f * 1.6], [.006, .004], [1, .5]), t + r.uniform(.015, .03), .5)
        t += r.choice([.07, .09, .11, .2])
    return x


def bubbles(rng, dur, rate, lo, hi, env=lambda k: 1.0):
    """水声：成群小气泡，每个是音高略升的短正弦。"""
    x = silence(dur + .1); t = 0.0
    while t < dur:
        f = np.exp(rng.uniform(np.log(lo), np.log(hi))); d = .012 * (1000 / f) ** .6
        u = tt(d * 5)
        put(x, tail(np.sin(2 * np.pi * f * (u + 3 * u ** 2)) * np.exp(-u / d) * np.minimum(1, u / .001), .003), t, rng.uniform(.2, 1) * (700 / f) ** .3 * env(t / dur))
        t += rng.exponential(1 / rate)
    return x


@event('town.pour.tea', 3, '倒茶', 'Tea is poured', '茶馆、沏茶')
def _(r, v):
    d = pick(v, 1.7, 2.1, 1.3)
    x = bubbles(r, d, 170, 900, 3800, lambda k: min(1, k * 12, (1 - k) * 8))
    n = tfnoise(r, d, lambda t, f: band(f, 1300 + 1500 * t / d, .5) * np.minimum(1, np.minimum(t * 10, (d - t) * 6)).clip(0))   # 水面升高，音跟着高
    return put(x, n, 0, .7 * np.std(x) / np.std(n))


@event('town.pour.wine', 3, '斟酒', 'Wine is poured', '酒肆、敬酒')
def _(r, v):
    d = pick(v, 1.5, 1.9, 1.1)
    x = bubbles(r, d, 60, 380, 1500, lambda k: min(1, k * 12, (1 - k) * 8))
    x = x * (1 + .7 * np.sin(2 * np.pi * pick(v, 6.5, 5.5, 7.5) * tt(len(x) / FS)))      # 坛口咕嘟咕嘟
    return put(x, bubbles(r, d, 90, 1100, 3000, lambda k: min(1, k * 12, (1 - k) * 8)), 0, .5)


@event('town.cart.roll', 2, '镖车碾过', 'Cart rumbles past', '镖车、货车')
def _(r, v):
    d = pick(v, 3.6, 4.2)
    e = lambda t: bell(t, d / 2, d * .22, d * .22)
    x = rustle(r, tfnoise(r, d, lambda t, f: e(t) * (band(f, 160, .8) + .35 * band(f, 900, .8))), 14, .5)
    x /= np.std(x) * 5
    t = .3
    while t < d - .3:
        g = float(bell(np.array(t), d / 2, d * .22, d * .22))
        put(x, modes(r, .12, r.uniform(150, 210) * np.array([1, 2.3, 3.7]), [.03, .015, .01], [1, .6, .4]), t, .5 * g)
        if r.random() < .3:
            put(x, creak(r, .3, 30, 45, [610, 1450], .03), t, .15 * g)
        t += r.uniform(.12, .4)
    return x


# ---------- 身法 ----------
@event('move.tile.step', 4, '脚点屋瓦', 'Roof tile clinks', '踏瓦')
def _(r, v):
    x = silence(.35)
    f = pick(v, 1150, 1320, 990, 1240)
    put(x, modes(r, .15, f * np.array([1, 1.83, 2.71, 4.1]), [.016, .012, .008, .005], [1, .7, .5, .3]), 0, .7)
    put(x, tick(r, .06, .008, 600), 0, 1.0)
    put(x, modes(r, .12, f * 1.13 * np.array([1, 1.9, 3.1]), [.012, .008, .005], [1, .6, .4]), pick(v, .045, .06, .035, .08), .4)   # 瓦片回落
    return x


@event('move.cloth.flap', 3, '衣袂破风', 'Robes flutter', '轻功起落、疾行')
def _(r, v):
    d = pick(v, .5, .65, .4)
    x = tfnoise(r, d, lambda t, f: bell(t, d * .4, d * .17, d * .22) * (band(f, 850, .8) + .4 * band(f, 2600, .6)))
    k = np.sin(2 * np.pi * np.cumsum(pick(v, 21, 17, 26) * slow(r, d, 10, .25)) / FS)
    return x * (.25 + np.maximum(0, k) ** 2)


@event('move.land.light', 3, '轻巧落地', 'Lands softly', '轻功落地')
def _(r, v):
    x = silence(.3)
    put(x, tick(r, .1, .016, pick(v, 420, 500, 360), .9), 0, 1.4)
    put(x, rustle(r, tfnoise(r, .2, lambda t, f: band(f, 1900, .7) * bell(t, .03, .012, .045))), 0, .8)
    return x


@event('move.land.heavy', 3, '重重落地', 'Lands heavily', '高处跳下')
def _(r, v):
    x = silence(.6)
    put(x, thump(r, .3, 170, pick(v, 62, 55, 70), .06), 0, .8)
    for at, g in ((0, 1), (pick(v, .035, .05, .025), .7)):             # 两脚先后着地
        put(x, tick(r, .14, .024, 420, .9), at, 2.0 * g)
    put(x, rustle(r, tfnoise(r, .35, lambda t, f: band(f, 2300, .9) * bell(t, .04, .02, .1))), .01, .6)
    return x


@event('move.wall.kick', 3, '蹬墙借力', 'Kicks off a wall', '蹬墙')
def _(r, v):
    x = silence(.35)
    put(x, tick(r, .1, .012, pick(v, 700, 600, 820), .8), 0, 2.2)
    put(x, thump(r, .15, 210, 110, .025), 0, .4)
    put(x, tfnoise(r, .2, lambda t, f: band(f, 2700 - 5000 * t, .6) * bell(t, .05, .015, .04)), .01, .9)      # 鞋底搓墙
    return x


@event('move.slide', 3, '贴地滑铲', 'Slides along the ground', '滑铲')
def _(r, v):
    d = pick(v, .7, .9, .55)
    x = rustle(r, tfnoise(r, d, lambda t, f: band(f, 2100 - 900 * t / d, .8) * bell(t, d * .22, d * .09, d * .3)), 180, .9)
    for _ in range(14):
        put(x, tick(r, .02, .003, r.uniform(1500, 4000)), r.uniform(.05, d * .8), .4)      # 石子
    return x


@event('move.climb', 3, '攀抓借力', 'Grips and climbs', '攀爬')
def _(r, v):
    x = silence(.5)
    put(x, tick(r, .06, .009, pick(v, 900, 1050, 780), .8), 0, 1.5)
    put(x, rustle(r, tfnoise(r, .3, lambda t, f: band(f, 1700, .7) * bell(t, .12, .04, .06))), .04, .9)
    for _ in range(5):
        put(x, tick(r, .02, .003, r.uniform(1800, 4200)), r.uniform(.12, .4), .35)
    return x


# ---------- 真炁 ----------
def hum(rng, dur, f0, env, partials=8, vib=.004):
    """运功的嗡鸣：一列慢慢飘的谐波，高次谐波来回起伏。"""
    t = tt(dur); y = np.zeros_like(t)
    ph = 2 * np.pi * np.cumsum(f0(t) * (1 + vib * np.sin(2 * np.pi * 4.5 * t))) / FS
    for k in range(1, partials + 1):
        y += np.sin(k * ph + rng.uniform(0, 6)) * slow(rng, dur, 3, .8) / k ** 1.1
    return y * env(t)


def ends(d, a=.2, b=.4):
    return lambda t: np.minimum(1, t / a) * np.clip((d - t) / b, 0, 1) ** 1.5


@event('qi.circulate', 3, '真炁运转', 'Qi circulates', '运功')
def _(r, v):
    d = pick(v, 2.4, 3.0, 2.0); f = pick(v, 110, 98, 131)
    x = hum(r, d, lambda t: f * (1 + .02 * np.sin(2 * np.pi * t / d)), ends(d, .5, .8))
    n = tfnoise(r, d, lambda t, g: band(g, 900 + 500 * np.sin(2 * np.pi * 1.2 * t), .35) * np.clip(np.minimum(t * 2, d - t), 0, 1))
    return put(x, n, 0, .35 * np.std(x) / np.std(n))


@event('qi.gather', 3, '聚气', 'Qi gathers', '蓄力、起手')
def _(r, v):
    d = pick(v, 1.1, 1.4, .85)
    x = hum(r, d, lambda t: pick(v, 120, 105, 140) * 2 ** (t / d), lambda t: (t / d) ** 1.6 * np.clip((d - t) / .09, 0, 1))
    n = tfnoise(r, d, lambda t, f: band(f, 400 * 2 ** (2.6 * t / d), .5) * (t / d) ** 1.8 * np.clip((d - t) / .09, 0, 1))
    return put(x, n, 0, 1.0 * np.std(x) / np.std(n))


@event('qi.breakthrough', 2, '冲开穴道', 'A meridian opens', '冲穴、开脉')
def _(r, v):
    a = pick(v, .7, .95)
    x = silence(a + 1.6)
    put(x, hum(r, a, lambda t: 95 * 2 ** (t / a), lambda t: (t / a) ** 2), 0, .35)
    put(x, thump(r, .5, 160, 55, .12), a, 1.2)
    put(x, tick(r, .15, .025, 900, 1.2), a, 1.6)
    put(x, modes(r, 1.5, pick(v, 523, 466) * np.array([1, 1.5, 2, 3.01, 4.2]), [.6, .5, .4, .25, .15], [.8, .6, .5, .3, .2], attack=.01, beat=.004), a + .02, .25)
    return room(r, x, .15, .2)


@event('qi.deviation', 2, '真炁逆乱', 'Qi runs wild', '走火')
def _(r, v):
    d = pick(v, 1.9, 2.4)
    w = np.interp(tt(d), np.linspace(0, d, 24), r.uniform(-.35, .35, 24))
    x = hum(r, d, lambda t: 92 * 2 ** w[:len(t)], ends(d, .08, .5), 12) + hum(r, d, lambda t: 97.5 * 2 ** (-w[:len(t)]), ends(d, .08, .5), 12)   # 两股气互相顶
    return np.tanh(1.3 * x) * slow(r, d, 14, .6)


@event('qi.element.wind', 2, '风属真炁', 'Wind qi swirls', '风属招式')
def _(r, v):
    d = pick(v, 1.1, 1.4)
    return tfnoise(r, d, lambda t, f: ends(d, .25, .5)(t) * (band(f, 900 * 2 ** (.9 * np.sin(2 * np.pi * pick(v, 2.6, 2.0) * t)), .3) + .3 * band(f, 3200, .6)))


@event('qi.element.fire', 2, '火属真炁', 'Fire qi flares', '火属招式')
def _(r, v):
    d = pick(v, 1.2, 1.5)
    x = rustle(r, tfnoise(r, d, lambda t, f: bell(t, .15, .05, d * .3) * (band(f, 260, .9) + .5 * band(f, 1100, .9))), 28, .7)
    x /= np.std(x) * 5
    for _ in range(38):
        at = d * r.beta(1.3, 2.2)
        put(x, tick(r, .015, .002, r.uniform(1500, 6000), .5), at, r.uniform(.2, 1.2))
    return x


@event('qi.element.water', 2, '水属真炁', 'Water qi surges', '水属招式')
def _(r, v):
    d = pick(v, 1.2, 1.5)
    x = bubbles(r, d, 130, 320, 2200, lambda k: np.sin(np.pi * k) ** .7)
    n = tfnoise(r, d, lambda t, f: bell(t, d * .35, d * .14, d * .22) * band(f, 700 + 900 * bell(t, d * .35, d * .14, d * .22), .6))
    return put(x, n, 0, 1.1 * np.std(x) / np.std(n))


@event('qi.element.thunder', 2, '雷属真炁', 'Thunder qi crackles', '雷属招式')
def _(r, v):
    d = pick(v, .9, 1.2)
    x = silence(d + .2); t = 0.0
    while t < d:                                      # 电弧：一簇簇密集的尖响
        for _ in range(r.integers(3, 11)):
            put(x, tick(r, .012, .0015, r.uniform(2500, 7500), .7), min(d, t + r.exponential(.012)), r.uniform(.4, 1.3) * (1 - .6 * t / d))
        t += r.exponential(.06)
    put(x, tick(r, .35, .06, 420, 1.2), 0, 2.4); put(x, thump(r, .4, 140, 62, .08), 0, .35)
    return x


@event('qi.element.ice', 2, '冰属真炁', 'Ice qi crystallizes', '冰属招式')
def _(r, v):
    d = pick(v, 1.1, 1.4)
    x = silence(d + .5)
    for _ in range(46):                               # 结晶：细碎高音越来越密
        at = d * r.beta(2.4, 1.3); f = r.uniform(2600, 7800)
        put(x, modes(r, .25, [f, f * 1.53, f * 2.2], [.035, .02, .012], [1, .5, .3]), at, r.uniform(.1, .6))
    put(x, tfnoise(r, d, lambda t, f: band(f, 5200, .5) * (t / d) ** 1.5), 0, .5)
    put(x, cracks(r, .2, 5, 1900), d, .6)
    return x


# ---------- 界面 ----------
@event('ui.seal.stamp', 3, '落印', 'Seal stamped', '盖章、画押')
def _(r, v):
    x = silence(.35)
    put(x, thump(r, .15, 240, 120, .025), 0, .6)
    put(x, tick(r, .08, .012, pick(v, 650, 560, 760), .9), 0, 2.0)
    put(x, tfnoise(r, .1, lambda t, f: band(f, 2600, .6) * bell(t, .04, .012, .015)), pick(v, .11, .14, .09), .8)      # 印从纸上揭起
    return x


def chime(rng, notes, gap, d=.5):
    """玉磬似的提示音。"""
    x = silence(gap * len(notes) + d + .2)
    for i, f in enumerate(notes):
        put(x, modes(rng, d, f * np.array([1, 2.76, 5.4]), [d * .35, d * .14, d * .06], [1, .3, .12], attack=.002, beat=.002), i * gap, .8)
    return room(rng, x, .08, .12)


@event('ui.gain', 3, '收入囊中', 'Item received', '获得物品')
def _(r, v):
    return chime(r, pick(v, (784, 1175), (698, 1047), (880, 1319)), .09)


@event('ui.notice', 3, '提示', 'Notice', '一般提示')
def _(r, v):
    return chime(r, pick(v, (988,), (880,), (1047,)), .1, .6)


@event('ui.fail', 3, '不成', 'Action fails', '条件不够、失败')
def _(r, v):
    x = silence(.5)
    for at, f in ((0, pick(v, 330, 294, 349)), (.12, pick(v, 262, 233, 277))):
        put(x, modes(r, .2, f * np.array([1, 2.4, 4.1]), [.05, .02, .01], [1, .5, .25]), at, .8)
        put(x, tick(r, .03, .004, 1200), at, .5)
    return x


@event('ui.bounty.take', 3, '揭下榜文', 'Notice torn down', '接榜')
def _(r, v):
    d = pick(v, .34, .44, .28)
    x = tfnoise(r, d, lambda t, f: band(f, 3000 + 2500 * t / d, .7) * bell(t, d * .55, d * .22, d * .12))
    x = np.concatenate([rustle(r, x, 260, 1.1), silence(.35)])
    put(x, rustle(r, tfnoise(r, .22, lambda t, f: band(f, 2300, .8) * bell(t, .08, .03, .04)), 90, 1.0), d + .04, .7)      # 纸抖一下
    return x


# ---------- 野兽和野外 ----------
@event('wild.wolf.howl', 3, '狼嚎', 'Wolf howls', '夜里、狼群')
def _(r, v):
    d = pick(v, 2.6, 3.2, 2.1); f = pick(v, 430, 390, 480)
    k = np.array([0, .12, .3, .65, .85, 1]); c = np.array([-.55, -.05, .12, .1, -.05, -.45]) + r.uniform(-.03, .03, 6)
    env = lambda t: np.interp(t / d, [0, .1, .3, .75, 1], [0, .7, 1, .8, 0])
    t = tt(d); ph = 2 * np.pi * np.cumsum(f * 2 ** np.interp(t / d, k, c) * (1 + .006 * np.sin(2 * np.pi * 5.2 * t) + .004 * lpf(r.standard_normal(len(t)), 30) * 30)) / FS
    x = sum(a * np.sin(n * ph) for n, a in ((1, 1), (2, .45), (3, .22), (4, .08), (5, .04))) * env(t)
    n = tfnoise(r, d, lambda t, g: env(t) * band(g, 900, .7))
    return room(r, put(x, n, 0, .10 * np.std(x) / np.std(n)), .3, .5)


@event('wild.eagle.cry', 3, '鹰唳', 'Eagle cries', '山崖、高空')
def _(r, v):
    x = silence(1.6)
    for i, at in enumerate(pick(v, (0,), (0, .55), (0, .4, .75))):
        d = pick(v, .95, .5, .35); t = tt(d)
        f = pick(v, 2900, 3100, 3250) * 2 ** np.interp(t / d, [0, .08, .3, 1], [-.35, .06, 0, -.55])
        y = np.sin(2 * np.pi * np.cumsum(f * (1 + .02 * np.sin(2 * np.pi * 62 * t))) / FS)
        y = np.tanh(2 * y * (1 + .4 * lpf(r.standard_normal(len(t)), 400) * 8)) * np.interp(t / d, [0, .05, .5, 1], [0, 1, .7, 0])
        put(x, y + .25 * hpf(r.standard_normal(len(t)), 2500) * np.interp(t / d, [0, .05, 1], [0, 1, 0]) * .5, at, 1 - .15 * i)
    return room(r, x, .3, .4)


@event('wild.snake.hiss', 3, '蛇嘶', 'Snake hisses', '毒蛇示警')
def _(r, v):
    d = pick(v, .9, 1.3, .6)
    return rustle(r, tfnoise(r, d, lambda t, f: ends(d, .06, .35)(t) * (band(f, 6200, .45) + .3 * band(f, 3300, .4))), 45, .35)


@event('wild.fire.earth', 2, '地火喷涌', 'Ground fire erupts', '地火口')
def _(r, v):
    d = pick(v, 2.2, 2.8)
    x = rustle(r, tfnoise(r, d, lambda t, f: np.interp(t / d, [0, .12, .5, 1], [0, 1, .7, 0]) * (band(f, 120, .9) + .4 * band(f, 700, 1.0))), 18, .6)
    x /= np.std(x) * 5
    for _ in range(60):
        put(x, tick(r, .02, .003, r.uniform(900, 4500), .6), d * r.beta(1.2, 1.8), r.uniform(.2, .8))
    return x


def drift(r, d, rate, depth):
    return lambda t, w=r.uniform(-1, 1, max(4, int(d * rate))): 1 + depth * np.interp(t, np.linspace(0, d, len(w)), w)


@event('ambience.bamboo', 1, '风过竹林', 'Wind through bamboo', '竹林，循环', loop=1.5)
def _(r, v):
    d = 13.6; m = drift(r, d, .7, .75)
    x = rustle(r, tfnoise(r, d, lambda t, f: m(t) * (band(f, 3600, .7) + .3 * band(f, 700, .6))), 40, .45)
    for _ in range(16):                               # 竹竿相碰
        f = r.uniform(420, 820)
        put(x, modes(r, .15, [f, f * 2.6, f * 4.4], [.03, .012, .007], [1, .4, .2]), r.uniform(.3, d - .3), np.std(x) * r.uniform(1, 3))
    return x


@event('ambience.pines', 1, '松涛', 'Wind in the pines', '松林，循环', loop=2.0)
def _(r, v):
    d = 14.1; m = drift(r, d, .4, .65)
    return tfnoise(r, d, lambda t, f: m(t) * band(f, 650 * m(t) ** .6, 1.0), n=2048, hop=512)


@event('ambience.waterfall.near', 1, '瀑布轰鸣', 'Waterfall roars', '瀑布近处，循环', loop=1.0)
def _(r, v):
    x = tfnoise(r, 11.1, lambda t, f: band(f, 420, 1.5) + .5 * band(f, 2600, 1.0), n=2048, hop=512) * slow(r, 11.1, 3, .12)
    return put(x, bubbles(r, 11.0, 90, 300, 1800), 0, .5 * np.std(x))


@event('ambience.waterfall.far', 1, '远处瀑布', 'Distant waterfall', '瀑布远处，循环', loop=1.0)
def _(r, v):
    return tfnoise(r, 11.1, lambda t, f: band(f, 300, .9), n=2048, hop=512) * slow(r, 11.1, 1.5, .2)


@event('ambience.furnace.smolder', 3, '丹炉闷烧', 'Furnace smolders', '丹炉、药釜炼着时；每 80 刻放一次，首尾各 1 秒交叠', overlap=1.0)
def _(r, v):
    d = 5.1; m = drift(r, d, 1.6, .3)
    # 炉膛里闷着的火：低频滚动，加铜炉壁的两处共鸣
    x = tfnoise(r, d, lambda t, f: m(t) * (band(f, 150, .8) + .8 * band(f, pick(v, 232, 224, 240), .07) + .35 * band(f, pick(v, 545, 560, 530), .08)), n=2048, hop=512)
    x = x / np.std(x) * slow(r, d, 9, .22)
    b = lpf(bubbles(r, d, 26, 260, 900), 1100)[:len(x)]                   # 药液微沸，隔着炉盖
    return x + .55 * b / np.std(b) * slow(r, d, 2, .35)


# ---------- 镣铐和零碎 ----------
def links(rng, dur, n, spread, lo=1500, hi=4200, env=lambda k: 1.0):
    """粗铁链：比锁子甲的环大，音低，余音稍长。"""
    x = silence(dur)
    for _ in range(n):
        at = dur * .75 * spread(rng); f = rng.uniform(lo, hi)
        put(x, modes(rng, .2, [f * .38, f, f * 1.62, f * 2.4], [.03, .028, .018, .01], [.4, 1, .6, .3]), at, rng.uniform(.25, 1) * env(at / dur))
        put(x, tick(rng, .015, .002, f * 1.3), at, .4 * env(at / dur))
    return x


@event('restraint.shackle.close', 3, '镣铐扣上', 'Shackles lock', '上铐、上枷')
def _(r, v):
    x = silence(.7)
    put(x, links(r, .3, 5, lambda g: g.random()), 0, .35)
    at = pick(v, .16, .2, .12)
    put(x, steel(r, .4, pick(v, 520, 470, 590), .05, .55), at, .8)
    put(x, tick(r, .06, .007, 1500), at, 2.2)
    put(x, tick(r, .03, .003, 3300), at + pick(v, .07, .09, .055), 1.5)          # 锁簧咬住
    return room(r, x)


@event('restraint.shackle.open', 3, '镣铐松开', 'Shackles unlock', '开锁、卸铐')
def _(r, v):
    x = silence(.75)
    put(x, tick(r, .03, .003, 3600), 0, 1.4)
    put(x, tick(r, .04, .005, 2000), pick(v, .06, .08, .05), 1.6)
    put(x, steel(r, .3, pick(v, 640, 570, 700), .06, .6), pick(v, .06, .08, .05), .5)
    put(x, links(r, .5, 9, lambda g: g.beta(1.2, 2)), .13, .45)
    return room(r, x)


@event('restraint.chain.rattle', 4, '铁链哗啦', 'Chains rattle', '挣动、拖链走路')
def _(r, v):
    return room(r, links(r, pick(v, .7, .95, .5, .8), pick(v, 22, 32, 14, 24), lambda g: g.random(), env=lambda k: .35 + .65 * np.sin(np.pi * min(1, k * 1.3)) ** 2))


@event('restraint.chain.drop', 3, '铁链落地', 'Chains drop', '链子掉在地上')
def _(r, v):
    x = links(r, .8, pick(v, 30, 38, 24), lambda g: g.beta(1, 2.6), 1100, 3300, lambda k: 1 - .7 * k)
    put(x, tick(r, .12, .02, 420, .9), .02, 1.6)
    return room(r, x)


@event('restraint.chain.snap', 3, '铁链崩断', 'Chain snaps', '挣断锁链')
def _(r, v):
    x = silence(1.0)
    put(x, tick(r, .05, .004, 3600, 1.0), 0, 2.4)
    put(x, steel(r, .7, pick(v, 760, 680, 850), .14, .75), 0, .8)
    put(x, links(r, .7, 14, lambda g: g.beta(1.2, 1.8), env=lambda k: 1 - .6 * k), .06, .5)
    return room(r, x)


@event('weapon.whetstone', 3, '磨刀霍霍', 'Blade on whetstone', '磨刃，一推一声')
def _(r, v):
    d = pick(v, .5, .62, .42)
    x = tfnoise(r, d, lambda t, f: bell(t, d * .42, d * .17, d * .2) * (band(f, 3400 + 1500 * t / d, .45) + .5 * band(f, 1300, .5)))
    x = rustle(r, x, 300, .6)
    return put(x, steel(r, d, 1700, .1, .8, extra=10), d * .3, .06)


@event('body.bandage.unwrap', 3, '解开绷带', 'Bandage comes off', '拆绷带')
def _(r, v):
    d = pick(v, .55, .7, .45)
    x = tfnoise(r, d, lambda t, f: band(f, 2700 - 1300 * t / d, .7) * (.8 * bell(t, d * .2, d * .07, d * .12) + bell(t, d * .6, d * .15, d * .14)))
    x = rustle(r, x, 110, 1.0)
    for _ in range(10):                               # 粘住的布丝扯开
        put(x, tick(r, .012, .002, r.uniform(2400, 4800)), d * r.uniform(.1, .5), .5 * np.std(x) / .05)
    return x


@event('body.splint.remove', 3, '卸下夹板', 'Splint removed', '拆夹板')
def _(r, v):
    x = silence(.75)
    put(x, rustle(r, tfnoise(r, .22, lambda t, f: band(f, 3300 - 6000 * t, .6) * bell(t, .06, .03, .05))), 0, 1.0)
    for at, b in pick(v, ((.24, 640), (.4, 520)), ((.2, 580), (.3, 690)), ((.26, 610), (.38, 560), (.47, 500))):
        put(x, modes(r, .15, b * np.array([1, 2.7, 5.1]), [.02, .012, .007], [1, .6, .35]), at, .7)
        put(x, tick(r, .03, .005, 1700), at, .7)
    return x


@event('hit.shield.break', 3, '盾牌碎裂', 'Shield shatters', '盾被砸坏')
def _(r, v):
    x = silence(.9)
    put(x, tick(r, .12, .02, 600, 1.1), 0, 3.0); put(x, thump(r, .25, 190, 85, .05), 0, .5)
    for i in range(pick(v, 13, 17, 10)):              # 木茬断裂，再是碎片落地
        at = r.beta(1, 3) * .65; b = r.uniform(380, 1500)
        put(x, modes(r, .1, [b, b * 2.3, b * 4.1], [.014, .008, .004], [1, .6, .4]), at, r.uniform(.2, .8) * (1 - at))
        put(x, tick(r, .02, .003, r.uniform(1500, 3800)), at, r.uniform(.4, 1.3) * (1 - at))
    return room(r, x)


@event('hit.dummy.wood', 4, '打在木桩上', 'Training post struck', '练功木桩、木人')
def _(r, v):
    x = silence(.4)
    f = pick(v, 270, 235, 310, 250)
    put(x, modes(r, .3, f * np.array([1, 2.1, 3.4, 5.2]), [.04, .022, .013, .008], [.9, .9, .6, .4]), 0, .5)
    put(x, tick(r, .07, .009, pick(v, 850, 700, 1000, 1200), .9), 0, 2.2)
    if v == 3:                                        # 桩臂跟着晃一下
        put(x, creak(r, .18, 30, 20, [480, 1150], .02), .08, .2)
    return x


@event('ui.lots.shake', 3, '摇动签筒', 'Lots rattle', '求签、摇签')
def _(r, v):
    d = pick(v, .9, 1.15, .7); x = silence(d + .1)
    for c in np.arange(.08, d, pick(v, .17, .19, .15)):        # 一晃一簇
        for _ in range(9):
            f = r.uniform(1300, 2700)
            put(x, modes(r, .05, [f, f * 2.2], [.007, .004], [1, .5]), max(0, c + r.normal(0, .018)), r.uniform(.2, .8))
        put(x, modes(r, .1, [430, 980], [.015, .009], [1, .5]), c, .4)          # 竹筒
    return x


@event('ui.lots.draw', 3, '竹签落案', 'Lot drops', '抽出一签')
def _(r, v):
    x = silence(.6)
    f = pick(v, 1500, 1340, 1680); t, g = 0.0, 1.0
    for gap in pick(v, (0, .11, .06, .035), (0, .13, .075), (0, .09, .055, .03, .02)):       # 落下弹几下
        t += gap
        put(x, modes(r, .08, [f, f * 2.7, f * 4.6], [.014, .007, .004], [1, .6, .3]), t, g)
        put(x, tick(r, .02, .002, 2800), t, .7 * g)
        g *= .6
    return x


@event('ui.item.pickup', 3, '拾起东西', 'Item picked up', '捡起地上的东西')
def _(r, v):
    x = silence(.3)
    put(x, rustle(r, tfnoise(r, .2, lambda t, f: band(f, pick(v, 1900, 1600, 2300), .7) * bell(t, .06, .025, .04))), 0, 1.0)
    put(x, tick(r, .04, .006, pick(v, 900, 750, 1100)), .1, .9)
    return x


@event('town.flint.strike', 3, '火石打火', 'Flint strikes', '生火、点灯')
def _(r, v):
    x = silence(.7)
    for at in pick(v, (0,), (0, .24), (0, .2, .38)):
        d = .07
        put(x, scrape(r, d, 3200, 6200, 1500, lambda t: np.minimum(1, t / .004) * (1 - t / d)), at, .9)
        put(x, tick(r, .03, .003, 4500), at, 1.5)
    for _ in range(12):
        put(x, tick(r, .01, .0015, r.uniform(3000, 7500)), at + .05 + r.exponential(.06), r.uniform(.1, .5))
    return x


def throat(rng, pitch, env, forms, rough=.0, partials=26):
    """喉音：按给定音高曲线（每采样一个赫兹值）堆谐波，再按共振峰给每个谐波定强弱。"""
    ph = 2 * np.pi * np.cumsum(pitch * (1 + rough * lpf(rng.standard_normal(len(pitch)), 90) * 12)) / FS
    y = np.zeros(len(pitch))
    for k in range(1, partials + 1):
        f = k * pitch
        y += sum(a * band(np.maximum(f, 20), fc, w) for fc, w, a in forms) * np.sin(k * ph) * (f < 12000) / k ** .3
    return y * env


@event('town.rooster.crow', 3, '公鸡打鸣', 'Rooster crows', '清晨（合成）')
def _(r, v):
    k = pick(v, 1, .9, 1.1); x = silence(2.3); at = 0.0
    for d, a, b, c, g in ((.16, 480, 640, 600, .6), (.13, 620, 720, 680, .75), (.3, 700, 980, 930, 1), (pick(v, 1.0, 1.25, .85), 900, 830, 470, .95)):
        t = tt(d)
        y = throat(r, k * np.interp(t / d, [0, .25, 1], [a, b, c]), np.interp(t / d, [0, .08, .6, 1], [0, 1, .85, 0]),
                   [(1500 * k, .35, 1), (2900 * k, .25, .7), (4300 * k, .3, .25)], .05, 14)
        put(x, y, at, g); at += d + .03
    return room(r, x, .15, .2)


@event('town.horse.neigh', 3, '马嘶', 'Horse neighs', '马匹受惊、唤主（合成）')
def _(r, v):
    d = pick(v, 1.5, 1.8, 1.25); t = tt(d); k = pick(v, 1, .92, 1.08)
    shake = np.sin(2 * np.pi * np.cumsum(np.interp(t / d, [0, 1], [13, 8])) / FS)
    deep = np.interp(t / d, [0, .15, .4, 1], [.01, .04, .11, .15])
    f = k * np.interp(t / d, [0, .12, .35, .75, 1], [620, 1050, 980, 620, 380]) * (1 + deep * shake)
    y = throat(r, f, np.interp(t / d, [0, .06, .6, 1], [0, 1, .8, 0]) * (1 - 2.5 * deep * (1 - shake)), [(1300, .5, 1), (2600, .35, .6), (4200, .35, .25)], .06, 14)
    n = tfnoise(r, d, lambda u, g: band(g, 2400, .8) * np.interp(u / d, [0, .1, .6, 1], [0, .6, 1, 0]))
    x = np.concatenate([put(y, n, 0, .16 * np.std(y) / np.std(n)), silence(.7)])
    s = tfnoise(r, .55, lambda u, g: band(g, 700, .9) * bell(u, .1, .04, .14))                      # 末了打个响鼻
    s = s * (1 + .8 * np.sin(2 * np.pi * 27 * tt(.55)))
    return room(r, put(x, s, d + .05, .5 * np.std(y) / np.std(s)), .15, .15)


# ---------- 状态和绳索 ----------
@event('status.acupoint.seal', 3, '穴道被封', 'Acupoint sealed', '点穴')
def _(r, v):
    x = silence(.8)
    put(x, tick(r, .05, .006, pick(v, 1100, 950, 1300), .7), 0, 2.0)          # 指尖一点
    put(x, thump(r, .12, 300, 150, .02), 0, .5)
    f = pick(v, 1180, 1050, 1320)                                             # 随即气血一滞：短音往下坠、骤停
    t = tt(.34); y = np.sin(2 * np.pi * np.cumsum(f * 2 ** (-1.6 * t / .34)) / FS) * np.minimum(1, t / .01) * np.clip((.34 - t) / .03, 0, 1)
    put(x, y, .05, .22)
    return x


@event('status.slow', 3, '身子发沉', 'Limbs grow heavy', '迟缓')
def _(r, v):
    d = pick(v, .9, 1.1, .75); t = tt(d)
    ph = 2 * np.pi * np.cumsum(pick(v, 210, 185, 235) * 2 ** (-1.1 * t / d)) / FS
    x = (np.sin(ph) + .5 * np.sin(2 * ph + 1) + .3 * np.sin(3 * ph)) * ends(d, .04, .5)(t)
    x = x * (1 + .5 * np.sin(2 * np.pi * np.cumsum(9 * 2 ** (-1.6 * t / d)) / FS))      # 抖动越来越慢
    n = tfnoise(r, d, lambda u, f: band(f, 900 * 2 ** (-1.5 * u / d), .5) * ends(d, .04, .5)(u))
    return put(x, n, 0, .7 * np.std(x) / np.std(n))


@event('status.poison', 3, '毒性发作', 'Poison takes hold', '中毒')
def _(r, v):
    d = pick(v, .8, 1.0, .65)
    x = bubbles(r, d, 55, 260, 900, lambda k: 1 - .6 * k)
    n = rustle(r, tfnoise(r, d, lambda t, f: band(f, 4300 - 1800 * t / d, .5) * ends(d, .02, .5)(t)), 60, .6)       # 腐蚀的滋声
    return put(x, n, 0, .6 * np.std(x) / np.std(n))


@event('status.poison.slow', 3, '毒性慢慢渗入', 'Poison seeps in', '慢毒')
def _(r, v):
    d = pick(v, 1.5, 1.9, 1.2); x = silence(d + .3); t = .02
    while t < d:                                                              # 一滴一滴，越来越闷
        f = 620 * 2 ** (-.9 * t / d) * r.uniform(.92, 1.08)
        put(x, thump(r, .12, f * .75, f * 1.25, .022, .02), t, 1 - .5 * t / d)
        t += r.uniform(.2, .34)
    n = tfnoise(r, d, lambda u, f: band(f, 380, .7) * ends(d, .4, .6)(u))
    return put(x, n, 0, .5 * np.std(x) / np.std(n))


@event('status.dazed', 3, '头晕目眩', 'Head spins', '眩晕')
def _(r, v):
    d = pick(v, 1.5, 1.8, 1.2); t = tt(d); f = pick(v, 1450, 1300, 1620)
    w = np.sin(2 * np.pi * pick(v, 2.6, 2.2, 3.1) * t)
    x = np.sin(2 * np.pi * np.cumsum(f * (1 + .02 * w)) / FS) + .7 * np.sin(2 * np.pi * np.cumsum(f * 1.014 * (1 - .02 * w)) / FS)    # 两个音错开，耳鸣般打晃
    x = x * ends(d, .02, .9)(t) * (.65 + .35 * w)
    put(x, thump(r, .25, 190, 80, .05), 0, 1.6); put(x, tick(r, .08, .012, 600), 0, 2.0)
    return x


@event('restraint.rope.tie', 3, '绳索勒紧', 'Rope pulled tight', '捆绑、系绳')
def _(r, v):
    d = pick(v, .36, .46, .3); x = silence(d + .35)
    y = tfnoise(r, d, lambda t, f: band(f, 1100 + 1300 * t / d, .6) * bell(t, d * .65, d * .26, d * .12))
    put(x, rustle(r, y, 150, .9), 0, 1.0)                                     # 麻绳穿过
    put(x, creak(r, .16, 55, 95, [430, 980, 1900], .018), d * .8, .25)        # 勒住的吱嘎
    put(x, tick(r, .06, .01, 700), d * .8 + .15, .9)
    return x


@event('restraint.rope.untie', 3, '绳索松开', 'Rope comes loose', '解绳')
def _(r, v):
    d = pick(v, .5, .62, .42); x = silence(d + .3)
    put(x, tick(r, .05, .008, 1000), 0, .9)
    put(x, rustle(r, tfnoise(r, d, lambda t, f: band(f, 2100 - 1100 * t / d, .7) * (bell(t, d * .2, d * .07, d * .1) + .8 * bell(t, d * .6, d * .1, d * .15))), 120, .9), .03, 1.0)
    put(x, tick(r, .1, .02, 420, .9), d + .04, .9)                            # 绳头落地
    return x


# ---------- 暗器 ----------
# 四种各一套：短箭是机括弹出、铁镞木杆；梅花镖是薄铁片旋着飞；铁莲子是小铁丸；飞蝗石是石子。
def into_wood(r, v, weight, depth):
    """木板挨了一下：weight 越大越沉，depth 是钉进去的木纤维声。"""
    x = silence(.6); f = pick(v, 410, 360, 465) / weight
    put(x, modes(r, .3, f * np.array([1, 1.9, 3.2, 4.9]), [.045, .026, .015, .009], [1, .9, .6, .4]), 0, .5)
    put(x, tick(r, .06, .007, 1500 / weight, .9), 0, 1.8)
    if depth:
        put(x, cracks(r, .06, 7, 2600), .002, depth)
    return x


def pebble(r, f, g=1.0):
    """石子磕石头：几个短促的高频模态，没有余音。"""
    return g * (modes(r, .1, f * np.array([1, 1.47, 2.09, 2.8]), [.009, .007, .005, .003], [1, .8, .6, .4]) + .8 * np.pad(tick(r, .04, .003, f * 1.2, 1.0), (0, 4410))[:4410])


def hops(v, first):
    """弹跳的时刻和力度，间隔越来越短。"""
    t, g, gap = 0.0, 1.0, pick(v, first, first * 1.2, first * .82)
    for _ in range(pick(v, 4, 5, 3)):
        yield t, g
        t += gap; gap *= .62; g *= .5


@event('thrown.sleeve_bolt.launch', 3, '袖箭弹出', 'Sleeve arrow springs out', '袖箭机括击发')
def _(r, v):
    x = silence(.5)
    put(x, tick(r, .02, .002, 4200), 0, 1.3)                                  # 蝴蝶片松开
    k = pick(v, 1, .92, 1.1)
    put(x, tick(r, .04, .005, 1900 * k), .014, 2.4)
    put(x, modes(r, .22, k * np.array([690, 1240, 2130, 3480]), [.05, .04, .025, .015], [.6, 1, .7, .4], beat=.01), .014, .35)     # 筒里的簧颤
    return put(x, swish(r, .16, .02, 2200, pick(v, 7000, 6200, 7800), .4, 1.8), .02, .8)


@event('thrown.sleeve_bolt.hit', 3, '短箭入肉', 'Short bolt sinks in', '袖箭打中人')
def _(r, v):
    x = silence(.35)
    put(x, tick(r, .03, .004, pick(v, 3000, 2600, 3400), .9), 0, 1.8)
    put(x, tick(r, .08, .012, 850, .7), .003, 1.2)
    put(x, thump(r, .12, 340, 150, .02, .012), .003, .35)
    return put(x, wet(r, .09, pick(v, 1300, 1100, 1500)), .02, .2)


@event('thrown.sleeve_bolt.land.wood', 3, '短箭钉入木头', 'Short bolt sticks in wood', '袖箭钉在木头上')
def _(r, v):
    x = into_wood(r, v, .85, .5)
    d = .3; t = tt(d); f = pick(v, 118, 104, 133)                             # 箭杆嗡嗡颤几下
    y = sum(np.sin(2 * np.pi * f * k * t + k) / k for k in (1, 2, 3, 5)) * np.exp(-t / .07)
    return put(x, y, .012, .16)


@event('thrown.sleeve_bolt.land.stone', 3, '短箭磕在石上', 'Short bolt clatters on stone', '袖箭打在石头、砖瓦上')
def _(r, v):
    x = silence(.75)
    put(x, tick(r, .04, .005, 3000), 0, 3.6); put(x, steel(r, .15, pick(v, 2100, 1900, 2350), .02, .7), 0, 1.1)
    f = pick(v, 1050, 930, 1180)                                              # 木杆落地滚两下
    for t, g in hops(v, .13):
        put(x, modes(r, .08, f * r.uniform(.94, 1.06) * np.array([1, 2.6, 4.4]), [.014, .008, .004], [1, .6, .3]), .14 + t, .28 * g)
    return x


@event('thrown.sleeve_bolt.empty', 3, '袖箭空筒', 'Sleeve arrow clicks empty', '筒里没箭还扣机')
def _(r, v):
    x = silence(.25); k = pick(v, 1, .9, 1.12)
    put(x, tick(r, .02, .002, 3900 * k), 0, 1.2)
    put(x, tick(r, .03, .004, 1700 * k, .6), pick(v, .03, .038, .024), 1.6)
    return put(x, modes(r, .12, k * np.array([820, 1560, 2700]), [.018, .013, .008], [1, .7, .4]), pick(v, .03, .038, .024), .35)


@event('thrown.plum_dart.launch', 3, '梅花镖出手', 'Plum dart spins out', '甩出梅花镖')
def _(r, v):
    d = .38; t = tt(d)
    x = swish(r, d, .05, 1300, pick(v, 3700, 3200, 4200), .5, 1.4, whistle=1.0)
    turn = np.cumsum(pick(v, 44, 37, 52) * (1 - .3 * t / d)) / FS             # 五瓣薄铁打着旋
    return x * (.35 + .65 * np.abs(np.sin(np.pi * turn)) ** 1.5 * 1.4)


@event('thrown.plum_dart.hit', 3, '梅花镖割入', 'Plum dart cuts in', '梅花镖打中人')
def _(r, v):
    x = silence(.35)
    put(x, tfnoise(r, .1, lambda t, f: band(f, pick(v, 4600, 4000, 5200) - 22000 * t, .6) * bell(t, .012, .005, .025)), 0, 1.4)
    put(x, tick(r, .07, .01, 950, .8), .004, 1.0)
    put(x, steel(r, .1, 2900, .012, .8), 0, .18)
    return put(x, wet(r, .12, pick(v, 1500, 1300, 1800)), .02, .28)


@event('thrown.plum_dart.land.wood', 3, '梅花镖钉入木头', 'Plum dart bites wood', '梅花镖钉在木头上')
def _(r, v):
    x = into_wood(r, v, .7, .35)
    return put(x, steel(r, .3, pick(v, 1750, 1560, 1950), .05, .7, beat=.012), 0, .4)       # 露在外面的瓣还在颤


@event('thrown.plum_dart.land.stone', 3, '梅花镖叮当落地', 'Plum dart rings on stone', '梅花镖打在石头、砖瓦上')
def _(r, v):
    x = silence(1.0); f = pick(v, 2300, 2050, 2600)
    for t, g in hops(v, .17):
        put(x, steel(r, .35, f * r.uniform(.98, 1.02), .075, .75), t, .8 * g)
        put(x, tick(r, .02, .002, 5200), t, 1.2 * g)
    return x


@event('thrown.iron_lotus_seed.launch', 3, '铁莲子弹出', 'Iron seed flicked', '弹指打出铁莲子')
def _(r, v):
    x = silence(.3)
    put(x, tick(r, .03, .004, pick(v, 1500, 1300, 1750), .6), 0, 1.6)         # 指甲一弹
    y = swish(r, .18, .025, 1700, pick(v, 3000, 2600, 3400), .22, 2.0, whistle=1.4)          # 小圆丸，哨音细而直
    return put(x, y, .008, .9)


@event('thrown.iron_lotus_seed.hit', 3, '铁莲子打中', 'Iron seed strikes', '铁莲子打中人')
def _(r, v):
    x = silence(.25)
    put(x, tick(r, .05, .007, pick(v, 1250, 1080, 1450), .7), 0, 2.0)
    put(x, thump(r, .12, pick(v, 420, 370, 480), 190, .018, .012), 0, .5)
    return put(x, tfnoise(r, .06, lambda t, f: band(f, 2600, .5) * bell(t, .004, .002, .012)), 0, .6)


@event('thrown.iron_lotus_seed.land.wood', 3, '铁莲子嵌进木头', 'Iron seed knocks wood', '铁莲子打在木头上')
def _(r, v):
    x = into_wood(r, v, .62, .15)
    for t, g in list(hops(v, .15))[1:]:                                       # 弹下来在板上蹦
        put(x, modes(r, .08, pick(v, 900, 800, 1010) * np.array([1, 2.2, 3.7]), [.012, .007, .004], [1, .6, .3]), t, .4 * g)
    return x


@event('thrown.iron_lotus_seed.land.stone', 3, '铁莲子滚落', 'Iron seed skitters on stone', '铁莲子打在石头、砖瓦上')
def _(r, v):
    x = silence(1.1); f = pick(v, 3900, 3500, 4300); end = 0
    for t, g in hops(v, .14):
        put(x, modes(r, .12, f * np.array([1, 1.62, 2.3]), [.022, .014, .008], [1, .6, .3]), t, .7 * g)
        put(x, tick(r, .02, .002, 3000), t, 1.3 * g); end = t
    d = .45                                                                   # 剩下一段骨碌碌滚
    y = tfnoise(r, d, lambda t, g: (band(g, 2700, .4) + .5 * band(g, f, .15)) * np.exp(-t / .16)) * (1 + .7 * np.sin(2 * np.pi * np.cumsum(np.linspace(34, 15, len(tt(d)))) / FS))
    return put(x, y, end + .04, .22)


@event('thrown.locust_stone.launch', 3, '飞蝗石出手', 'Stone hurled', '抡臂掷出石子')
def _(r, v):
    d = .42
    x = swish(r, d, .11, 500, pick(v, 2300, 2000, 2700), .7, 1.1, body=.6, rough=.5)          # 抡臂带起的风，低而宽
    return put(x, rustle(r, tfnoise(r, .2, lambda t, f: band(f, 1500, .7) * bell(t, .06, .03, .05)), 160, .8), 0, .35)


@event('thrown.locust_stone.hit', 3, '石子砸中', 'Stone thuds home', '飞蝗石打中人')
def _(r, v):
    x = silence(.4)
    put(x, thump(r, .25, pick(v, 230, 200, 265), 95, .04, .02), 0, .6)
    put(x, tick(r, .1, .016, pick(v, 640, 540, 740), .9), 0, 2.2)
    return put(x, pebble(r, pick(v, 1500, 1350, 1700)), 0, .25)


@event('thrown.locust_stone.land.wood', 3, '石子砸在木头上', 'Stone knocks wood', '飞蝗石打在木头上')
def _(r, v):
    x = into_wood(r, v, 1.35, 0)
    put(x, pebble(r, 1450), 0, .3)
    for t, g in list(hops(v, .2))[1:3]:
        put(x, tick(r, .05, .008, 620, .8), t, 1.1 * g)
    return x


@event('thrown.locust_stone.land.stone', 3, '石子蹦跳', 'Stone skips on stone', '飞蝗石打在石头、砖瓦上')
def _(r, v):
    x = silence(.9)
    for t, g in hops(v, .16):
        put(x, pebble(r, pick(v, 1900, 1650, 2150) * r.uniform(.85, 1.15)), t, g)
    for _ in range(9):                                                        # 崩下来的碎渣
        put(x, pebble(r, r.uniform(3200, 5200)), .02 + r.exponential(.09), r.uniform(.04, .14))
    return x


# ---------- 神兵 ----------
# 十二件各一套：声音跟料走（陨铁、寒玉、雷击木、赤铜、建木、龙骨、灵泉），来历见神兵的特效单。命中声是整声，不用再叠普通命中声。
CHIP = np.array([1, 1.53, 2.2])


def ringing(r, dur, f, ring, parts=(1, 2.01, 3.02, 5.1), amps=(1, .35, .18, .08), beat=.0015):
    """磬、玉一类的清音：泛音少而整，收得慢。"""
    return modes(r, dur, f * np.array(parts), [ring / p ** .7 for p in parts], amps, attack=.002, beat=beat)


def specks(r, dur, n, lo, hi, a, b, ring=.02, drift=0.0):
    """细碎的亮点：星屑、霜晶。a、b 定疏密的走向，drift 为正时越往后音越高。"""
    x = silence(dur + .15)
    for _ in range(n):
        k = r.beta(a, b); f = min(14000, r.uniform(lo, hi) * 2 ** (drift * k))
        put(x, modes(r, .12, f * CHIP, [ring, ring * .6, ring * .4], [1, .5, .25]), dur * k, r.uniform(.15, 1) * (1 - .6 * k))
    return x


def embers(r, dur, n, lo=1500, hi=6000, a=1.2, b=2.4):
    """火星噼啪。"""
    x = silence(dur + .05)
    for _ in range(n):
        k = r.beta(a, b)
        put(x, tick(r, .015, .002, r.uniform(lo, hi), .5), dur * k, r.uniform(.2, 1.2) * (1 - .5 * k))
    return x


def arcs(r, dur, rate, fade=.6):
    """电弧：一簇簇尖响。"""
    x = silence(dur + .05); t = 0.0
    while t < dur:
        for _ in range(r.integers(3, 9)):
            put(x, tick(r, .012, .0015, r.uniform(2500, 7500), .7), min(dur, t + r.exponential(.01)), r.uniform(.3, 1.2) * (1 - fade * t / dur))
        t += r.exponential(rate)
    return x


def knock(r, f, ring=.05, g=1.0):
    """木头磕一下。"""
    return g * modes(r, .3, f * np.array([1, 1.9, 2.9, 4.6]), [ring, ring * .6, ring * .35, ring * .2], [1, .8, .5, .3])


def clack(r, f, g=1.0):
    """骨头碰骨头：比木头脆、比石头空。"""
    return g * (modes(r, .14, f * np.array([1, 1.71, 2.62, 4.1]), [.02, .013, .008, .004], [1, .8, .6, .3]) + .35 * tick(r, .14, .004, f * 1.8))


def leaves(r, dur, peak, fc=4200):
    return rustle(r, tfnoise(r, dur, lambda t, f: band(f, fc, .6) * bell(t, peak, peak * .5, (dur - peak) * .35)), 90, 1.0)


def pull(d, power=.8, stop=.015):
    return lambda t: (t / d) ** power * np.minimum(1, (d - t) / stop)


def push(d):
    return lambda t: np.minimum(1, t / .02) * (1 - .7 * t / d)


def level(x, rms):
    return x * rms / (np.std(x) + 1e-9)


# 坠星：陨铁长剑，正。清、长，一声到底
@event('divine.falling_star.draw', 2, '坠星出鞘', 'Falling Star rings free', '神兵坠星（陨铁长剑）出鞘')
def _(r, v):
    d = pick(v, .36, .44); x = silence(2.3)
    put(x, scrape(r, d, 2800, pick(v, 7200, 6600), 880, pull(d)), 0, .55)
    put(x, steel(r, .8, pick(v, 880, 830), .16, .7), d, .3)
    put(x, ringing(r, 1.9, pick(v, 1318, 1245), .62), d - .01, .34)             # 磬尾
    return room(r, put(x, specks(r, .5, 7, 5200, 7800, 1.2, 1.5, .05, .4), d, .06))


@event('divine.falling_star.sheathe', 2, '坠星归鞘', 'Falling Star comes to rest', '神兵坠星收回鞘里')
def _(r, v):
    d = pick(v, .4, .48); x = silence(1.2)
    put(x, scrape(r, d, 5600, 1900, 880, push(d)), 0, .5)
    put(x, tick(r, .08, .012, 1000, .9), d, 1.2); put(x, thump(r, .12, 240, 150, .03), d, .4)
    return room(r, put(x, ringing(r, .6, pick(v, 988, 932), .13), d + .004, .3))  # 金口轻合


@event('divine.falling_star.swing', 3, '坠星划过', 'Falling Star streaks', '神兵坠星挥动')
def _(r, v):
    d, p = pick(v, .36, .44, .32), pick(v, .13, .18, .1); t = tt(.75); x = silence(.75)
    put(x, swish(r, d, p, 900, pick(v, 4600, 3900, 5400), .5, 2.3, whistle=1.0), 0, 1.0)
    f = pick(v, 1318, 1175, 1480) * (1 + .05 * bell(t, p, .05, .08))          # 剑身自己的一线清音，过了刀风还留一点
    tone = np.sin(2 * np.pi * np.cumsum(f) / FS) * bell(t, p, .04, .14)
    put(x, level(tone, .35 * np.std(x)), 0)
    return put(x, level(specks(r, .4, 9, 4200, 6000, 1.3, 1.6, .03, .7), .2 * np.std(x)), p)


@event('divine.falling_star.hit', 3, '坠星斩中', 'Falling Star bites', '神兵坠星打中人')
def _(r, v):
    x = silence(1.2)
    put(x, tfnoise(r, .2, lambda t, f: band(f, 4400 - 10000 * t, .6) * bell(t, .02, .008, .04)), 0, 1.7)
    put(x, thump(r, .2, pick(v, 220, 195, 245), 90, .045), .01, .7); put(x, wet(r, .16, 1400), .02, .18)
    put(x, ringing(r, .9, pick(v, 1318, 1175, 1480), .2), .004, .2)
    return put(x, specks(r, .55, 14, 3800, 5600, 1.1, 2.2, .035, .9), .02, .14)  # 星屑往上散


# 荧惑：陨铁长剑，邪。双锋，两声总差一点
@event('divine.baleful_star.draw', 2, '荧惑出鞘', 'Baleful Star slides out', '神兵荧惑（陨铁长剑）出鞘')
def _(r, v):
    d = pick(v, .46, .56); x = silence(2.0)
    put(x, level(creak(r, d * .7, 40, 70, [310, 720, 1500], .02), .05), 0)    # 铁擦漆木
    put(x, scrape(r, d, 1700, pick(v, 7600, 7000), 620, pull(d, 1.3)), 0, .9)
    f = pick(v, 740, 690)                                                     # 两锋先后离鞘，隔小二度
    put(x, ringing(r, 1.3, f * 2, .34, beat=.004), d, .24); put(x, ringing(r, 1.3, f * 2.12, .38, beat=.004), d + pick(v, .07, .09), .26)
    return room(r, put(x, steel(r, .6, f, .12, .7), d, .25))


@event('divine.baleful_star.sheathe', 2, '荧惑归鞘', 'Baleful Star goes dark', '神兵荧惑收回鞘里')
def _(r, v):
    d = pick(v, .42, .5); x = silence(1.1)
    put(x, scrape(r, d, 5200, 1100, 620, push(d)), 0, .7)
    put(x, tick(r, .06, .008, 1700, .7), d, 1.1); put(x, steel(r, .35, 1480, .05, .5), d, .3)
    put(x, thump(r, .3, 120, 62, .09), d, .5)                                 # 光灭时闷闷一沉
    return room(r, x)


@event('divine.baleful_star.swing', 3, '荧惑裂风', 'Baleful Star tears the air', '神兵荧惑挥动')
def _(r, v):
    d, p, gap = pick(v, .36, .42, .32), pick(v, .13, .17, .1), pick(v, .055, .07, .045); x = silence(.75)
    put(x, swish(r, d, p, 500, pick(v, 3300, 2800, 3900), .5, 2.4, whistle=1.3, body=.5, rough=.5), 0, 1.0)
    put(x, swish(r, d, p, 700, pick(v, 4500, 3900, 5300), .3, 2.8, whistle=1.6, rough=.5), gap, .55)     # 副锋晚一步
    return put(x, level(embers(r, .4, 16, 900, 3200), .22 * np.std(x)), p)


@event('divine.baleful_star.hit', 3, '荧惑撕开皮肉', 'Baleful Star rends', '神兵荧惑打中人')
def _(r, v):
    gap = pick(v, .05, .065, .04); x = silence(.95)
    for at, g, fc in ((0, 1, 3300), (gap, .7, 4300)):
        put(x, tfnoise(r, .2, lambda t, f: band(f, fc - 8500 * t, .55) * bell(t, .02, .008, .045)), at, 1.7 * g)
        put(x, thump(r, .2, pick(v, 190, 170, 210), 72, .055), at + .008, .7 * g)
    put(x, wet(r, .28, pick(v, 1000, 900, 1150)), .03, .28)
    put(x, ringing(r, .5, pick(v, 1400, 1300, 1520), .09), 0, .1); put(x, ringing(r, .5, pick(v, 1484, 1378, 1611), .09), gap, .1)
    return put(x, embers(r, .5, 22, 700, 2800, 1.1, 2.0), .06, .3)


# 潮骨：龙骨刀。低，带水和骨头
@event('divine.tide_bone.draw', 2, '潮骨出鞘', 'Tide Bone stirs', '神兵潮骨（龙骨刀）出鞘')
def _(r, v):
    d = pick(v, .32, .4); x = silence(1.5)
    put(x, scrape(r, d, 1100, pick(v, 3400, 3000), 430, pull(d, .6, .01)), 0, .8)
    put(x, steel(r, .7, pick(v, 460, 415), .13, .55), d, .4)
    g = hum(r, 1.1, lambda t: pick(v, 74, 66) * (1 + .12 * np.exp(-t / .2)), ends(1.1, .12, .7), 10, .012)       # 底下一声骨头响
    put(x, level(g * slow(r, 1.1, 32, .8), .09), .12)
    for i in range(5):                                                        # 骨节一节节松开
        put(x, clack(r, pick(v, 620, 560) * 1.09 ** i, .22), .08 + i * d / 5)
    return room(r, x)


@event('divine.tide_bone.sheathe', 2, '潮骨归鞘', 'Tide Bone settles', '神兵潮骨收回鞘里')
def _(r, v):
    d = pick(v, .28, .35); x = silence(1.1)
    put(x, scrape(r, d, 2800, 800, 430, push(d)), 0, .6)
    put(x, thump(r, .15, 210, 105, .035), d, .9); put(x, tick(r, .08, .012, 1000), d, 1.3)
    put(x, ringing(r, .4, pick(v, 2350, 2200), .06, (1, 2.76, 5.2)), d + pick(v, .11, .14), .22)                   # 玉环磕柄
    return room(r, x)


@event('divine.tide_bone.swing', 3, '潮骨卷浪', 'Tide Bone rolls like surf', '神兵潮骨挥动')
def _(r, v):
    d, p = pick(v, .46, .54, .4), pick(v, .18, .24, .14); x = silence(.95)
    put(x, swish(r, d, p, 300, pick(v, 1900, 1600, 2300), .75, 1.8, body=1.0), 0, 1.0)
    foam = rustle(r, tfnoise(r, .8, lambda t, f: band(f, 3600 - 2600 * t, .7) * bell(t, p + .08, .05, .2)), 70, .7)                 # 浪头碎开退下去
    return put(x, level(foam, .55 * np.std(x)), 0)


@event('divine.tide_bone.hit', 3, '潮骨劈落', 'Tide Bone chops down', '神兵潮骨打中人')
def _(r, v):
    x = silence(.9)
    put(x, tfnoise(r, .2, lambda t, f: band(f, 2700 - 7000 * t, .65) * bell(t, .022, .009, .05)), 0, 1.5)
    put(x, thump(r, .35, pick(v, 170, 150, 190), 60, .075), .006, .9); put(x, clack(r, pick(v, 540, 480, 610)), .004, .7)
    put(x, clack(r, pick(v, 830, 760, 920)), .05, .3); put(x, wet(r, .2, 950), .03, .25)
    return put(x, rustle(r, tfnoise(r, .5, lambda t, f: band(f, 2400, .7) * bell(t, .07, .03, .12)), 120, 1.0), .03, .45)       # 骨粉扑开


# 扶桑枝：建木弓。活的木头
@event('divine.living_bough.draw', 2, '扶桑枝醒来', 'Living Bough wakes', '神兵扶桑枝（建木弓）取到手里')
def _(r, v):
    d = pick(v, .55, .7); x = silence(1.3)
    put(x, level(creak(r, d, 18, pick(v, 48, 40), pick(v, [390, 930, 1700], [340, 850, 1600]), .035), .08), 0)
    put(x, level(leaves(r, .7, .4), .025), d - .3)
    return put(x, ringing(r, .7, pick(v, 659, 587), .2), d, .1)


@event('divine.living_bough.sheathe', 2, '扶桑枝松下来', 'Living Bough eases', '神兵扶桑枝收起')
def _(r, v):
    d = pick(v, .4, .5); x = silence(1.1)
    put(x, level(creak(r, d, 42, 12, pick(v, [360, 880, 1600], [320, 800, 1500]), .035), .07), 0)
    put(x, knock(r, pick(v, 300, 270), .05), d, .25)
    return put(x, level(leaves(r, .6, .15, 3800), .04), d + .02)


@event('divine.living_bough.pull', 2, '扶桑枝拉满', 'Living Bough bends', '神兵扶桑枝开弓')
def _(r, v):
    d = pick(v, .8, 1.0); x = silence(d + .15)
    put(x, level(creak(r, d, 16, pick(v, 62, 52), pick(v, [460, 1090, 1950], [410, 990, 1800]), .03), .08), 0)
    put(x, level(hum(r, d, lambda t: pick(v, 165, 147) * 2 ** (.58 * t / d), lambda t: (t / d) ** 1.8 * np.clip((d - t) / .06, 0, 1), 5), .035), 0)  # 光一路亮到弓梢
    return put(x, level(leaves(r, d, d * .8, 4600), .012), 0)


@event('divine.living_bough.release', 3, '扶桑枝弦响', 'Living Bough sings', '神兵扶桑枝放箭')
def _(r, v):
    x = silence(1.0); f = pick(v, 110, 123, 98)
    put(x, pluck(r, .8, f, pick(v, .965, .96, .97), .5), 0, 1.0); put(x, tick(r, .06, .007, 1500, 1.0), 0, 1.1)
    put(x, knock(r, pick(v, 420, 455, 385), .06), .002, .35)
    put(x, swish(r, .32, .04, 1000, pick(v, 3900, 4300, 3500), .45, 1.6, whistle=.6), .01, .8)
    return put(x, level(leaves(r, .5, .12), .03), .06)


@event('divine.living_bough.hit', 3, '扶桑箭没入', 'A living arrow sinks in', '神兵扶桑枝的箭打中')
def _(r, v):
    x = silence(.9)
    put(x, tick(r, .05, .006, 2500, .9), 0, 1.7); put(x, thump(r, .18, pick(v, 280, 250, 310), 110, .03, .015), .003, .6)
    put(x, knock(r, pick(v, 520, 470, 580), .035), .002, .4); put(x, cracks(r, .16, 7, 2300), .012, .35)          # 崩几根木屑
    put(x, wet(r, .1, 1100), .02, .15)
    return put(x, level(leaves(r, .5, .12, 5000), .022), .12)


# 霜信：寒玉细剑。玉声，短、凉
JADE = (1, 2.76, 5.4, 8.9)


def jade(r, dur, f, ring):
    return ringing(r, dur, f, ring, JADE, (1, .5, .25, .1), beat=.001)


@event('divine.frost_letter.draw', 2, '霜信出鞘', 'Frost Letter chills the air', '神兵霜信（寒玉细剑）出鞘')
def _(r, v):
    d = pick(v, .3, .38); x = silence(1.7)
    put(x, scrape(r, d, 4200, pick(v, 9000, 8300), 1400, pull(d, 1.0)), 0, .4)
    put(x, jade(r, 1.1, pick(v, 1760, 1661), .3), d, .4)
    return room(r, put(x, specks(r, .8, 26, 3400, 8200, 1.4, 1.8, .025), d * .5, .12))       # 鞘口结霜


@event('divine.frost_letter.sheathe', 2, '霜信归鞘', 'Frost Letter stills', '神兵霜信收回鞘里')
def _(r, v):
    d = pick(v, .34, .42); x = silence(1.0)
    put(x, scrape(r, d, 7800, 3000, 1400, push(d)), 0, .4); put(x, tick(r, .05, .006, 2100, .8), d, 1.0)
    put(x, jade(r, .5, pick(v, 1318, 1245), .07), d, .45)
    return room(r, put(x, cracks(r, .25, 5, 3300), d + .05, .1))


@event('divine.frost_letter.swing', 3, '霜信掠过', 'Frost Letter whispers past', '神兵霜信挥动')
def _(r, v):
    d, p = pick(v, .28, .34, .24), pick(v, .1, .14, .08); x = silence(.75)
    put(x, swish(r, d, p, 1600, pick(v, 6800, 5900, 7800), .4, 2.4, whistle=1.5), 0, 1.0)
    return put(x, level(specks(r, .45, 24, 4200, 9500, 1.2, 1.9, .016), .3 * np.std(x)), p)


@event('divine.frost_letter.hit', 3, '霜信刺骨', 'Frost Letter freezes the wound', '神兵霜信打中人')
def _(r, v):
    x = silence(1.0)
    put(x, tick(r, .05, .005, 3400, .8), 0, 1.7); put(x, thump(r, .15, pick(v, 300, 270, 330), 130, .028), .004, .5)
    put(x, tfnoise(r, .14, lambda t, f: band(f, 4800 - 14000 * t, .5) * bell(t, .02, .008, .03)), 0, 1.3)
    put(x, jade(r, .5, pick(v, 1760, 1568, 1976), .08), .002, .25)
    return put(x, cracks(r, .55, pick(v, 16, 20, 13), 3000), .04, .3)         # 伤口上结冰，喀喀往外爬


# 惊蛰：雷击木古剑。阴天还会响
@event('divine.waking_thunder.draw', 2, '惊蛰出鞘', 'Waking Thunder crackles awake', '神兵惊蛰（雷击木古剑）出鞘')
def _(r, v):
    d = pick(v, .4, .5); x = silence(1.8)
    put(x, scrape(r, d, 1900, pick(v, 5200, 4700), 690, pull(d, .7)), 0, .7); put(x, steel(r, .9, pick(v, 690, 640), .2, .6), d, .4)
    put(x, arcs(r, .55, .05), d * .6, .5)
    return room(r, put(x, level(tfnoise(r, 1.1, lambda t, f: band(f, 95, .6) * bell(t, .25, .12, .3)) * slow(r, 1.1, 11, .7), .07), d))          # 远处滚一声闷雷


@event('divine.waking_thunder.sheathe', 2, '惊蛰归鞘', 'Waking Thunder falls silent', '神兵惊蛰收回鞘里')
def _(r, v):
    d = pick(v, .34, .42); x = silence(1.0)
    put(x, scrape(r, d, 4400, 1300, 690, push(d)), 0, .6); put(x, arcs(r, d, .09, .2), 0, .22)
    put(x, knock(r, pick(v, 340, 305), .05), d, .7); put(x, tick(r, .08, .012, 900), d, 1.3)
    return room(r, put(x, arcs(r, .05, .02), d + .16, .3))                    # 最后一点火花


@event('divine.waking_thunder.swing', 3, '惊蛰带电', 'Waking Thunder sparks', '神兵惊蛰挥动')
def _(r, v):
    d, p = pick(v, .36, .42, .32), pick(v, .14, .18, .11); x = silence(.65)
    put(x, swish(r, d, p, 600, pick(v, 3700, 3200, 4300), .6, 2.0, whistle=.5, body=.3), 0, 1.0)
    return put(x, level(arcs(r, .32, .03, .8), .5 * np.std(x)), p - .04)


@event('divine.waking_thunder.hit', 3, '惊蛰炸响', 'Waking Thunder strikes', '神兵惊蛰打中人')
def _(r, v):
    x = silence(1.1)
    put(x, tick(r, .3, .045, pick(v, 620, 540, 720), 1.3), 0, 2.4); put(x, tick(r, .03, .002, 5200), 0, 2.0)
    put(x, thump(r, .4, pick(v, 160, 145, 178), 58, .08), 0, .7); put(x, arcs(r, .4, .035, .8), .01, .7)
    put(x, tfnoise(r, .15, lambda t, f: band(f, 3000 - 7000 * t, .6) * bell(t, .02, .008, .04)), .004, .9)
    return put(x, level(tfnoise(r, .8, lambda t, f: band(f, 110, .6) * bell(t, .12, .05, .22)) * slow(r, .8, 14, .7), .08), .1)


# 流火：陨铁雁翎刀。刀背上有火星跟着
@event('divine.flowing_ember_yi.draw', 2, '流火出鞘', 'Flowing Ember kindles', '神兵流火（陨铁雁翎刀）出鞘')
def _(r, v):
    d = pick(v, .26, .33); x = silence(1.4)
    put(x, scrape(r, d, 1500, pick(v, 4600, 4100), 540, pull(d, .5, .01)), 0, .9); put(x, steel(r, .9, pick(v, 587, 540), .2, .65), d, .45)
    put(x, level(rustle(r, tfnoise(r, .7, lambda t, f: (band(f, 320, .8) + .5 * band(f, 1300, .8)) * bell(t, .08, .03, .16)), 30, .7), .07), d - .05)  # 腾地一下着了
    return room(r, put(x, embers(r, .7, 20), d, .25))


@event('divine.flowing_ember_yi.sheathe', 2, '流火入鞘', 'Flowing Ember is banked', '神兵流火收回鞘里')
def _(r, v):
    d = pick(v, .24, .3); x = silence(1.0)
    put(x, scrape(r, d, 3400, 950, 540, push(d)), 0, .7); put(x, thump(r, .15, 230, 120, .035), d, .9); put(x, tick(r, .08, .012, 1200), d, 1.4)
    return room(r, put(x, level(tfnoise(r, .5, lambda t, f: band(f, 5200, .6) * bell(t, .03, .015, .13)), .03), d + .02))     # 火气嗤地灭掉


@event('divine.flowing_ember_yi.swing', 3, '流火拖尾', 'Flowing Ember trails sparks', '神兵流火挥动')
def _(r, v):
    d, p = pick(v, .38, .46, .34), pick(v, .15, .2, .12); x = silence(.85)
    put(x, swish(r, d, p, 450, pick(v, 2700, 2300, 3200), .7, 1.9, whistle=.5, body=.6), 0, 1.0)
    f = rustle(r, tfnoise(r, .7, lambda t, g: (band(g, 380, .8) + .4 * band(g, 1500, .8)) * bell(t, p + .07, .05, .13)), 32, .8)
    put(x, level(f, .45 * np.std(x)), 0)
    return put(x, level(embers(r, .5, 30, 2200, 7500), .3 * np.std(x)), p)


@event('divine.flowing_ember_yi.hit', 3, '流火灼开', 'Flowing Ember sears', '神兵流火打中人')
def _(r, v):
    x = silence(1.0)
    put(x, tfnoise(r, .2, lambda t, f: band(f, 3200 - 8000 * t, .6) * bell(t, .022, .009, .045)), 0, 1.7)
    put(x, thump(r, .25, pick(v, 200, 180, 225), 78, .055), .01, .8); put(x, steel(r, .4, pick(v, 587, 540, 640), .06, .6), 0, .2)
    put(x, level(rustle(r, tfnoise(r, .8, lambda t, f: band(f, 5600, .6) * bell(t, .08, .03, .18)), 80, .5), .035), .02)       # 皮肉滋的一声
    return put(x, embers(r, .5, 18), .03, .4)


# 燎原：地火赤铜枪。铜声厚、火声大
def copper(r, dur, f, ring):
    return modes(r, dur, f * np.array([1, 2.0, 2.42, 3.01, 4.2, 5.4]), [ring, ring * .8, ring * .6, ring * .5, ring * .3, ring * .2], [1, .7, .6, .45, .3, .2], attack=.0015, beat=.006)


def blaze(r, dur, peak, fall, fc=240):
    return rustle(r, tfnoise(r, dur, lambda t, f: (band(f, fc, .9) + .45 * band(f, fc * 4, .9)) * bell(t, peak, peak * .4, fall)), 26, .7)


@event('divine.prairie_fire.draw', 2, '燎原横枪', 'Prairie Fire is leveled', '神兵燎原（赤铜枪）取到手里')
def _(r, v):
    at = pick(v, .3, .36); x = silence(1.8)
    put(x, swish(r, .4, .18, 220, 900, .6, 1.5, body=.8), 0, .7)
    put(x, copper(r, 1.3, pick(v, 294, 262), .4), at, .35); put(x, tick(r, .07, .01, 1100), at, 1.2)              # 手掌拍住枪杆，铜身嗡一声
    return room(r, put(x, level(blaze(r, .9, .14, .22), .08), at))


@event('divine.prairie_fire.sheathe', 2, '燎原收枪', 'Prairie Fire is grounded', '神兵燎原收起')
def _(r, v):
    x = silence(1.3)
    put(x, swish(r, .3, .12, 200, 700, .6, 1.5, body=.8), 0, .5); at = pick(v, .24, .29)
    put(x, thump(r, .25, 150, 70, .06), at, .9); put(x, tick(r, .08, .012, 700), at, 1.6)                         # 枪尾顿地
    put(x, copper(r, .7, pick(v, 220, 196), .15), at, .35)
    return room(r, put(x, embers(r, .5, 9, 900, 3000), at + .05, .25))


@event('divine.prairie_fire.swing', 3, '燎原卷火', 'Prairie Fire roars around', '神兵燎原挥动')
def _(r, v):
    d, p = pick(v, .52, .62, .34), pick(v, .22, .28, .11); x = silence(1.0)
    put(x, swish(r, d, p, 220, pick(v, 1200, 1000, 1900), .6, 1.6, body=1.1, rough=.2), 0, 1.0)
    put(x, level(blaze(r, .95, p + .05, pick(v, .18, .22, .13)), .8 * np.std(x)), 0)
    return put(x, level(embers(r, .5, 14, 1200, 4800), .2 * np.std(x)), p)


@event('divine.prairie_fire.hit', 3, '燎原贯入', 'Prairie Fire burns through', '神兵燎原打中人')
def _(r, v):
    x = silence(1.2)
    put(x, tick(r, .05, .006, 2200, .9), 0, 1.8); put(x, thump(r, .3, pick(v, 230, 205, 255), 75, .06, .02), .003, .8)
    put(x, tick(r, .1, .016, 640, .7), .003, 1.2); put(x, copper(r, .6, pick(v, 294, 262, 330), .1), 0, .25)
    return put(x, put(level(blaze(r, 1.0, .09, .2, 210), .15), embers(r, .6, 22), .05, .4), .015)                # 枪尖上轰地一团火


# 撑云：建木长棍。木声圆，会长
@event('divine.cloud_prop.draw', 2, '撑云舒展', 'Cloud Prop stretches', '神兵撑云（建木长棍）取到手里')
def _(r, v):
    d = pick(v, .5, .62); x = silence(1.4)
    put(x, level(creak(r, d, 60, 20, pick(v, [250, 610, 1180], [220, 560, 1080]), .04), .07), 0)                  # 抽长一截
    put(x, knock(r, pick(v, 196, 175), .12), d, .8); put(x, tick(r, .06, .009, 800), d, 1.0)
    return room(r, put(x, level(hum(r, .7, lambda t: pick(v, 98, 87) * (1 + .5 * np.clip(t / .5, 0, 1)), ends(.7, .3, .3), 4), .03), .1))


@event('divine.cloud_prop.sheathe', 2, '撑云顿地', 'Cloud Prop taps the ground', '神兵撑云收起')
def _(r, v):
    x = silence(.9); f = pick(v, 185, 165)
    put(x, knock(r, f, .1), 0, .8); put(x, thump(r, .2, 140, 72, .05), 0, .7); put(x, tick(r, .06, .009, 650), 0, 1.2)
    put(x, knock(r, f * 1.03, .07), pick(v, .13, .16), .25)
    return room(r, put(x, level(leaves(r, .5, .15, 3200), .015), .1))


@event('divine.cloud_prop.swing', 3, '撑云扫过', 'Cloud Prop sweeps', '神兵撑云挥动')
def _(r, v):
    d, p = pick(v, .58, .7, .42), pick(v, .26, .33, .17); x = swish(r, d, p, 160, pick(v, 820, 680, 1150), .55, 1.5, body=1.8, rough=.15)
    t = tt(len(x) / FS); turn = np.cumsum(pick(v, 11, 9, 14) * (.6 + .8 * bell(t, p, .15, .15))) / FS             # 一圈圈抡圆了
    x *= .55 + .6 * np.abs(np.sin(np.pi * turn))
    return put(np.concatenate([x, silence(.1)]), level(leaves(r, d, p, 3000), .12 * np.std(x)), 0)


@event('divine.cloud_prop.hit', 3, '撑云砸实', 'Cloud Prop lands', '神兵撑云打中人')
def _(r, v):
    x = silence(.8)
    put(x, thump(r, .4, pick(v, 175, 155, 195), pick(v, 62, 55, 70), .075), 0, .9); put(x, tick(r, .12, .02, pick(v, 460, 400, 540), .9), 0, 2.0)
    put(x, knock(r, pick(v, 262, 233, 294), .08), 0, .55)                     # 打实了，棍身空空地应一声
    return room(r, put(x, cracks(r, .1, 4, 1500), .01, .15))


# 寒：寒玉月牙短戟。脆、凉，像冰
@event('divine.cold_halberd.draw', 2, '冰锥折断', 'An icicle snaps', '神兵寒（一对短戟里的寒玉那把）出鞘')
def _(r, v):
    d = pick(v, .2, .24); x = silence(1.3)
    put(x, scrape(r, d, 3800, 8600, 1500, pull(d)), 0, .3)
    put(x, tick(r, .05, .004, pick(v, 3000, 3400), .7), d, 1.5); put(x, cracks(r, .16, 6, 3600), d + .005, .5)       # 一折
    put(x, jade(r, .9, pick(v, 2093, 1976), .16), d + .01, .4)
    return room(r, put(x, specks(r, .55, 12, 3600, 8600, 1.2, 2, .022), d + .08, .14))      # 碎碴往下掉


@event('divine.cold_halberd.sheathe', 2, '冰口合拢', 'The ice closes', '神兵寒收回鞘里')
def _(r, v):
    d = pick(v, .26, .31); x = silence(1.0)
    put(x, scrape(r, d, 7200, 2600, 1500, push(d)), 0, .35)
    put(x, tick(r, .06, .009, 1900, .7), d, 1.0); put(x, jade(r, .4, pick(v, 1047, 988), .05), d, .5)
    return room(r, put(x, cracks(r, .3, pick(v, 9, 7), 2700), d + .03, .22))                # 冰一路结上


@event('divine.cold_halberd.swing', 3, '寒戟掠过', 'A cold crescent sweeps by', '神兵寒挥动')
def _(r, v):
    d, p = pick(v, .27, .32, .23), pick(v, .1, .13, .08); x = silence(.7)
    put(x, swish(r, d, p, 1200, pick(v, 5400, 4800, 6100), .45, 2.1, whistle=.9), 0, 1.0)
    return put(x, level(cracks(r, .3, 9, 4200), .22 * np.std(x)), p + .02)


@event('divine.cold_halberd.hit', 3, '寒戟凿裂', 'Ice splits the flesh', '神兵寒打中人')
def _(r, v):
    x = silence(.9)
    put(x, tfnoise(r, .13, lambda t, f: band(f, 4400 - 14000 * t, .55) * bell(t, .014, .006, .028)), 0, 1.4)
    put(x, thump(r, .16, pick(v, 280, 300, 260), 110, .035), .004, .7)
    put(x, jade(r, .5, pick(v, 1568, 1480, 1661), .08), .004, .3); put(x, cracks(r, .35, 12, 3000), .015, .35)
    return put(x, wet(r, .14, 1500), .03, .15)


# 暑：赤铜月牙短戟。烧红的铜，闷、烫
@event('divine.heat_halberd.draw', 2, '热铜一响', 'Hot copper rings', '神兵暑（一对短戟里的赤铜那把）出鞘')
def _(r, v):
    d = pick(v, .22, .27); x = silence(1.4)
    put(x, scrape(r, d, 1500, 4000, 600, pull(d)), 0, .35)
    put(x, tick(r, .06, .007, 1300, .7), d, 1.1); put(x, copper(r, 1.0, pick(v, 440, 415), .3), d, .6)                # 敲一下
    put(x, thump(r, .15, 210, 120, .04), d, .35)
    return room(r, put(x, embers(r, .6, 12), d + .05, .22))


@event('divine.heat_halberd.sheathe', 2, '热气一嘶', 'Heat hisses out', '神兵暑收回鞘里')
def _(r, v):
    d = pick(v, .28, .33); x = silence(1.25)
    put(x, scrape(r, d, 3400, 1000, 600, push(d)), 0, .4)
    put(x, tick(r, .07, .01, 850, .7), d, 1.1); put(x, copper(r, .4, pick(v, 294, 277), .07), d, .5)
    hiss = tfnoise(r, .7, lambda t, f: band(f, 5200 - 2600 * t, .7) * bell(t, .05, .025, .2))
    return room(r, put(x, level(hiss, .55 * np.std(x)), d + .03))


@event('divine.heat_halberd.swing', 3, '暑戟卷热', 'A hot crescent rolls past', '神兵暑挥动')
def _(r, v):
    d, p = pick(v, .32, .37, .28), pick(v, .13, .16, .11); x = silence(.8)
    put(x, swish(r, d, p, 340, pick(v, 1900, 1650, 2200), .7, 1.7, body=.6), 0, 1.0); s = np.std(x)
    return put(x, level(embers(r, .4, pick(v, 16, 13, 19)), .25 * s), p)


@event('divine.heat_halberd.hit', 3, '暑戟烙下', 'Hot copper brands', '神兵暑打中人')
def _(r, v):
    x = silence(1.0)
    put(x, tfnoise(r, .15, lambda t, f: band(f, 2700 - 8000 * t, .6) * bell(t, .02, .008, .035)), 0, 1.3)
    put(x, thump(r, .2, pick(v, 200, 215, 185), 75, .05), .004, .9); put(x, copper(r, .5, pick(v, 392, 370, 415), .09), .006, .3)
    sear = tfnoise(r, .5, lambda t, f: band(f, 4300, .8) * bell(t, .06, .03, .14))
    put(x, level(sear, .4 * np.std(x)), .04)                                                # 皮肉烫着的嘶声
    return put(x, embers(r, .35, 9), .05, .25)


# 游脊：龙骨九节鞭。九节，一节一声
def nine(r, at, f, step=1.05, g=.5):
    """九节脊骨挨个响，at(i) 给第 i 节的时刻。"""
    x = silence(at(8) + .3)
    for i in range(9):
        put(x, clack(r, f * step ** i * r.uniform(.98, 1.02)), at(i) + r.uniform(0, .008), g * r.uniform(.7, 1))
    return x


@event('divine.spine_whip.draw', 2, '游脊抖开', 'Wandering Spine uncoils', '神兵游脊（九节鞭）取到手里')
def _(r, v):
    d = pick(v, .5, .62); x = silence(d + .7)
    put(x, nine(r, lambda i: d * (i / 8) ** .7, pick(v, 640, 580), 1.06), 0, 1.0)
    put(x, clack(r, pick(v, 430, 390)), d + .06, .9)                          # 末节坠到底，绷直
    return room(r, put(x, thump(r, .15, 200, 110, .03), d + .06, .4))


@event('divine.spine_whip.sheathe', 2, '游脊盘起', 'Wandering Spine curls up', '神兵游脊收起')
def _(r, v):
    d = pick(v, .55, .68); x = silence(d + .5)
    put(x, nine(r, lambda i: d * (i / 8) ** 1.3, pick(v, 900, 830), .94, .4), 0, 1.0)
    y = rustle(r, tfnoise(r, d, lambda t, f: band(f, 2300, .5) * np.sin(np.pi * t / d)), 70, .8)                   # 自己往一处盘
    return room(r, put(x, level(y, .02), 0))


@event('divine.spine_whip.swing', 3, '游脊甩出', 'Wandering Spine lashes', '神兵游脊挥动')
def _(r, v):
    d, p = pick(v, .46, .54, .4), pick(v, .22, .27, .18); x = silence(.8)
    put(x, swish(r, d, p, 260, pick(v, 2900, 2500, 3400), .45, 2.1, whistle=.9, body=.5), 0, 1.0); s = np.std(x)
    put(x, level(nine(r, lambda i: p * (i / 8) ** .8, pick(v, 760, 690, 840), 1.05), .4 * s), 0)
    return put(x, tick(r, .05, .004, pick(v, 3000, 2700, 3400), 1.1), p + .03, 14 * s if v < 2 else 9 * s)       # 鞭梢脆响


@event('divine.spine_whip.hit', 3, '游脊抽中', 'Wandering Spine cracks down', '神兵游脊打中人')
def _(r, v):
    x = silence(.8)
    put(x, tick(r, .05, .005, 3200, 1.1), 0, 2.6); put(x, thump(r, .2, pick(v, 260, 235, 290), 95, .04), .002, .6)
    put(x, tick(r, .08, .012, 900, .8), .002, 1.4)
    for i in range(pick(v, 5, 6, 4)):                                         # 后几节跟着砸上来
        put(x, clack(r, pick(v, 700, 640, 780) * r.uniform(.85, 1.2)), .025 + i * .032, .55 * .72 ** i)
    return put(x, wet(r, .12, 1300), .02, .15)


# 摇光：建木扇。扇骨、风和一点暖光
def ribs(r, dur, n, f, up=True):
    x = silence(dur + .15)
    for i in range(n):
        k = i / (n - 1)
        put(x, knock(r, f * (1 + (.35 * k if up else -.25 * k)), .012), dur * k ** (.8 if up else 1.2), .35 + .3 * k)
        put(x, tick(r, .02, .003, 2600), dur * k ** (.8 if up else 1.2), .5)
    return x


@event('divine.swaying_light.draw', 2, '摇光展开', 'Swaying Light unfolds', '神兵摇光（建木扇）打开')
def _(r, v):
    d = pick(v, .16, .21); x = silence(1.3)
    put(x, ribs(r, d, 13, pick(v, 900, 820)), 0, .8); put(x, tick(r, .06, .008, 1300, .9), d, 2.2)               # 唰，啪
    put(x, level(leaves(r, .35, .12, 3600), .05), 0)
    return room(r, put(x, ringing(r, .9, pick(v, 1047, 988), .26, (1, 1.5, 2.01, 3.0), (1, .5, .4, .15)), d, .14))


@event('divine.swaying_light.sheathe', 2, '摇光合拢', 'Swaying Light folds', '神兵摇光合上')
def _(r, v):
    d = pick(v, .14, .18); x = silence(.6)
    put(x, ribs(r, d, 13, pick(v, 1150, 1040), False), 0, .7); put(x, knock(r, pick(v, 620, 560), .03), d, .9)
    return room(r, put(x, tick(r, .05, .007, 1500, .8), d, 1.8))


@event('divine.swaying_light.swing', 3, '摇光扇风', 'Swaying Light stirs a breeze', '神兵摇光挥动')
def _(r, v):
    d, p = pick(v, .46, .56, .4), pick(v, .17, .22, .14); x = silence(.9)
    put(x, swish(r, d, p, 280, pick(v, 1300, 1100, 1600), .95, 1.2, body=.8, rough=.35), 0, 1.0); s = np.std(x)
    put(x, level(leaves(r, d, p, 3400), .3 * s), .02)
    f = pick(v, 1047, 932, 1175)                                              # 叶子的光晃一晃：两个轻音前后叠着
    return put(x, level(put(np.pad(ringing(r, .5, f, .1), (0, 4410)), ringing(r, .5, f * 1.5, .1), .06, .7), .16 * s), p)


@event('divine.swaying_light.hit', 3, '摇光拍中', 'Swaying Light slaps home', '神兵摇光打中人')
def _(r, v):
    x = silence(.9)
    put(x, tick(r, .07, .01, pick(v, 1400, 1250, 1600), .9), 0, 2.4); put(x, thump(r, .15, pick(v, 300, 270, 330), 130, .03), 0, .5)
    put(x, ribs(r, .05, 6, pick(v, 850, 780, 940)), .006, .6)
    put(x, level(blaze(r, .6, .06, .1, 420), .05), .02)                       # 扇着了一下
    return put(x, ringing(r, .7, pick(v, 1047, 932, 1175), .16, (1, 1.5, 2.01), (1, .5, .3)), .01, .13)


# 照水：灵泉淬匕首。短，带水滴
def drop(r, f, g=1.0):
    """一滴水：音高往上挑。"""
    t = tt(.16); y = np.sin(2 * np.pi * np.cumsum(f * (1 + 1.1 * t / .06 * (t < .06) + 1.1 * (t >= .06))) / FS)
    return tail(g * y * np.exp(-t / .028) * (1 - np.exp(-t / .002)))


@event('divine.spring_mirror.draw', 2, '照水离鞘', 'Spring Mirror slips out', '神兵照水（灵泉淬匕首）出鞘')
def _(r, v):
    d = pick(v, .15, .19); x = silence(1.1)
    put(x, scrape(r, d, 3000, pick(v, 7400, 6800), 1150, pull(d, .9, .008)), 0, .6); put(x, steel(r, .5, pick(v, 1244, 1175), .1, .7), d, .3)
    put(x, drop(r, pick(v, 980, 900)), d + .13, .45)
    return room(r, put(x, drop(r, pick(v, 1250, 1150)), d + pick(v, .27, .31), .22), .12, .2)


@event('divine.spring_mirror.sheathe', 2, '照水归鞘', 'Spring Mirror settles', '神兵照水收回鞘里')
def _(r, v):
    d = pick(v, .14, .18); x = silence(.8)
    put(x, scrape(r, d, 5600, 2100, 1150, push(d)), 0, .5); put(x, tick(r, .05, .007, 1700, .8), d, 1.4)
    return room(r, put(x, drop(r, pick(v, 640, 580)), d + .07, .5), .12, .2)


@event('divine.spring_mirror.swing', 3, '照水一闪', 'Spring Mirror flashes', '神兵照水挥动')
def _(r, v):
    d, p = pick(v, .2, .25, .17), pick(v, .07, .09, .055); x = silence(.55)
    put(x, swish(r, d, p, 1300, pick(v, 5400, 4700, 6200), .4, 2.2, whistle=.9), 0, 1.0); s = np.std(x)
    y = bubbles(r, .3, 26, 700, 2600, lambda k: (1 - k) ** 1.5)               # 甩出去一串水珠
    return put(x, level(y, .4 * s), p)


@event('divine.spring_mirror.hit', 3, '照水没入', 'Spring Mirror slides in', '神兵照水打中人')
def _(r, v):
    x = silence(.75)
    put(x, tick(r, .04, .005, 2900, .9), 0, 1.7); put(x, tick(r, .08, .012, 780, .7), .003, 1.1); put(x, thump(r, .13, pick(v, 330, 300, 365), 140, .025, .012), .003, .45)
    put(x, tfnoise(r, .1, lambda t, f: band(f, 2200 - 9000 * t, .5) * bell(t, .02, .008, .025)), .005, 1.0)
    put(x, drop(r, pick(v, 760, 690, 840)), .07, .4)
    return put(x, drop(r, pick(v, 1100, 1000, 1220)), pick(v, .18, .21, .16), .18)


# ---------- 功法各式 ----------
# 一式一声，照剪辑的节拍做：时长和里头各段的时刻对着动作，变体只换音色、不挪时刻。接线时刻见交付的对照表。
def jian(r, dur, *segs):
    """剑走的一路：segs 每段 (起点, 长, 峰, 低频, 高频, 响度, 哨音, 低风)。"""
    x = silence(dur)
    for at, d, p, lo, hi, g, wh, body in segs:
        put(x, swish(r, d, p, lo, hi, .5, 1.9, whistle=wh, body=body), at, g)
    return x


def puff(r, d, k=1.0, out=True, peak=.35):
    """口鼻的气：呼暗吸亮。"""
    f1, f2, f3, tilt = (720, 1250, 2500, .5) if out else (480, 1750, 2900, 0)
    return tfnoise(r, d, lambda t, f: bell(t, d * peak, d * peak * .45, d * (1 - peak) * .38) * (f / 1000) ** -tilt *
                   (band(f, f1 * k, .2) + .75 * band(f, f2 * k, .16) + .45 * band(f, f3 * k, .16) + .05))


def sleeve(r, d, peak, rate=20, fc=900):
    x = tfnoise(r, d, lambda t, f: bell(t, peak, peak * .45, (d - peak) * .35) * (band(f, fc, .8) + .4 * band(f, fc * 3, .6)))
    return x * (.3 + np.maximum(0, np.sin(2 * np.pi * np.cumsum(rate * slow(r, d, 9, .25)) / FS)) ** 2)


def sole(r, fc=430, g=1.0):
    """鞋底落地。"""
    return g * (tick(r, .1, .016, fc, .9) + .25 * np.pad(thump(r, .09, 150, 80, .03), (0, 441))[:4410])


def mix(x, y, at, k, ref=None):
    """按参照件的强弱混入。"""
    return put(x, level(y, k * np.std(x if ref is None else ref)), at)


# 太极剑：缓式没有破风声，各配各的
@event('form.taiji.opening', 3, '起势开合', 'Arms open and close', '太极剑·起势；出手前 0.6 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.12)
    x = jian(r, 1.1, (0, .5, .2, 200, 700 * k, .7, 0, .9), (.36, .55, .24, 260, 1000 * k, 1.0, 0, 1.3))
    mix(x, sleeve(r, .9, .3, 11, 700 * k), .05, .5); return mix(x, puff(r, .5, k), .5, .3)


@event('form.taiji.close_sword', 3, '上步合剑', 'Sword gathered and thrust', '太极剑·上步合剑；出手前 0.5 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1)
    x = jian(r, .85, (.3, .32, .19, 900, 3600 * k, 1.0, .7, 0)); s = np.std(x)
    put(x, tick(r, .06, .009, 820 * k, .8), .08, 9 * s); put(x, knock(r, 520 * k, .02), .08, 2.2 * s)          # 掌心接住剑柄
    return put(x, sole(r, 460), .22, 5 * s)


@event('form.taiji.point_way', 3, '仙人指路', 'Sword points afar', '太极剑·仙人指路；出手前 0.45 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); d = 1.0; t = tt(d)
    x = jian(r, 1.15, (.1, .55, .35, 1100, 4300 * k, 1.0, .5, 0))
    f = (1500 + 900 * np.clip(t / .45, 0, 1)) * k                             # 剑尖远远指出去，一线细音留在后头
    return mix(x, np.sin(2 * np.pi * np.cumsum(f) / FS) * bell(t, .45, .16, .22), .02, .4)


@event('form.taiji.swallow_right', 3, '燕子回抄', 'Swallow skims back', '太极剑·燕子抄水（右）；出手前 0.5 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.12)
    x = jian(r, .95, (0, .34, .12, 420, 2100 * k, .7, .2, .4), (.28, .42, .22, 500, 2900 * k, 1.0, .4, .5))
    return mix(x, rustle(r, tfnoise(r, .6, lambda t, f: band(f, 3300, .6) * bell(t, .3, .14, .13)), 110, .9), .15, .45)       # 贴地带起的草屑


@event('form.taiji.small_star', 3, '小魁星上挑', 'Sword flicks upward', '太极剑·小魁星；出手前 0.4 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); d = .5
    x = silence(.95)
    put(x, tfnoise(r, d, lambda t, f: bell(t, .38, .13, .04) * band(f, 700 * k * 2 ** (2.6 * np.clip(t / .4, 0, 1)), .45)), 0, 1.0)            # 一路往上收在高处
    return mix(x, steel(r, .5, 1650 * k, .11, .7), .39, .5)                   # 剑尖一颤


@event('form.taiji.great_star', 3, '大魁星劈落', 'Sword held high, then falls', '太极剑·大魁星；出手前 0.7 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.1)
    x = jian(r, 1.2, (.5, .42, .2, 380, 2600 * k, 1.0, .35, 1.1)); s = np.std(x)
    mix(x, sleeve(r, .45, .2, 16, 800), 0, .35, x.copy()); put(x, sole(r, 340), .68, 9 * s)
    return put(x, thump(r, .3, 150, 62, .07), .68, 2.5 * s)                   # 跟着一踏


@event('form.taiji.bees_to_wood', 3, '送蜂入林', 'Sword hums around behind', '太极剑·送蜂入林；出手前 0.65 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); d = 1.05; t = tt(d)
    x = jian(r, 1.15, (0, .5, .25, 500, 1700 * k, .5, 0, .3), (.3, .6, .35, 600, 3000 * k, 1.0, .3, .3))
    buzz = signal.sawtooth(2 * np.pi * np.cumsum(k * (205 + 60 * bell(t, .62, .2, .15) + 7 * np.sin(2 * np.pi * 9 * t))) / FS)
    return mix(x, bpf(buzz, 380, 2600) * bell(t, .58, .24, .16), 0, .3)       # 蜂鸣似的剑颤，绕到身后


@event('form.taiji.dragon_tail', 3, '乌龙摆尾', 'Sword sways aside', '太极剑·乌龙摆尾；出手前 0.45 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.12)
    x = jian(r, 1.1, (.08, .6, .36, 260, 1500 * k, 1.0, .15, 1.2)); t = tt(1.1)
    x *= 1 + .5 * np.sin(2 * np.pi * 7 * t) * (t > .42) * np.exp(-(t - .42) / .25)                                # 尾巴甩两下才停
    return mix(x, sleeve(r, .6, .35, 8, 520 * k), .1, .4)


@event('form.taiji.goose_draw', 3, '射雁抽剑', 'Sword drawn back across', '太极剑·射雁抽剑；出手前 0.35 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1)
    x = silence(.85); put(x, sole(r, 520), .05, 1.3)                          # 退步坐身
    put(x, scrape(r, .42, 5600 * k, 2300 * k, 980, lambda t: bell(t, .2, .08, .09)), .12, .55)                    # 抽着割过去
    return put(x, swish(r, .45, .24, 700, 2500 * k, .45, 2.0), .1, .9)


@event('form.taiji.crane_wings', 3, '白鹤展翅', 'Crane spreads both wings', '太极剑·白鹤双展翅；出手前 0.4 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.12)
    x = jian(r, 1.0, (.12, .5, .28, 600, 2200 * k, 1.0, .2, .3), (.15, .5, .28, 1500, 4800 * k, .55, .4, 0))
    return mix(x, sleeve(r, .8, .36, 27, 1500 * k), .08, .7)                  # 两翅扑开，羽声细密


@event('form.taiji.fence_step', 3, '左右拦扫', 'Sword wards left and right', '太极剑·左右拦扫；出手前 0.5 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1)
    x = jian(r, .95, (0, .22, .09, 700, 2400 * k, .7, .3, .2), (.19, .22, .09, 800, 2900 * k, .8, .3, .2), (.36, .36, .15, 500, 2000 * k, 1.0, .2, .7))
    s = np.std(x); put(x, sole(r, 480), .1, 4 * s); return put(x, sole(r, 430), .3, 4 * s)


@event('form.taiji.lift_way', 3, '仙人托架', 'Sword raised level overhead', '太极剑·仙人托架；出手前 0.45 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.1)
    x = jian(r, 1.15, (0, .55, .36, 240, 1100 * k, 1.0, 0, 1.3)); mix(x, ringing(r, .75, 494 * k, .22, (1, 2.76, 5.4), (1, .5, .2), .004), .42, .45)  # 托住一声沉铁
    return mix(x, puff(r, .35, .9 * k, False), 0, .3)


@event('form.taiji.ivory_tablet', 3, '手捧牙笏', 'Sword offered with both hands', '太极剑·手捧牙笏；出手前 0.4 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1)
    x = jian(r, .95, (.1, .5, .28, 800, 2300 * k, 1.0, .6, .2)); mix(x, sleeve(r, .3, .1, 14, 650), 0, .4)
    return mix(x, puff(r, .4, 1.05 * k), .34, .45)                            # 稳稳一送，随一口气


@event('form.taiji.return_origin', 3, '抱剑归原', 'Sword held close, breath settles', '太极剑·抱剑归原；出手前 0.45 秒起')
def _(r, v):
    k = pick(v, 1, .9, 1.1)
    x = jian(r, 1.6, (0, .5, .22, 350, 1300 * k, .6, .1, .5), (.22, .5, .24, 300, 1700 * k, 1.0, .1, 1.0)); s = x.copy()
    mix(x, puff(r, .85, .85 * k, True, .25), .62, .55, s)                     # 长长吐一口气
    return put(x, sole(r, 330), .55, 3.5 * np.std(s))


# 苇间剑
def reeds(r, d, peak, fc=3100):
    x = rustle(r, tfnoise(r, d, lambda t, f: band(f, fc, .55) * bell(t, peak, peak * .4, (d - peak) * .35)), 140, 1.0)
    return x


@event('form.weijian.root_stab', 3, '俯身刺根', 'Low thrust at the roots', '苇间剑·俯身刺根；出手前 0.45 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1)
    x = jian(r, 1.0, (.18, .4, .26, 700, 3000 * k, 1.0, .5, .4)); s = x.copy(); mix(x, reeds(r, .7, .38, 2600 * k), 0, .7, s)
    return put(put(x, sole(r, 300), .14, 5 * np.std(s)), tick(r, .06, .01, 700, .8), .46, 4 * np.std(s))           # 剑尖带到泥


@event('form.weijian.level_offer', 3, '捧剑平送', 'Sword offered level and heavy', '苇间剑·捧剑平送；出手前 0.5 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.08)
    x = jian(r, 1.3, (0, .75, .48, 300, 2000 * k, 1.0, .3, 1.5)); s = x.copy()
    mix(x, reeds(r, .55, .1, 3700 * k), .5, .6, s)                            # 剑过之后苇叶才往两边倒
    return put(x, thump(r, .3, 130, 60, .08), .48, 2.2 * np.std(s))


# 练身
@event('form.basic.stone_lock_lift', 3, '举起石锁', 'Stone lock heaved up', '举石锁，一举一放一声，2.4 秒一回')
def _(r, v):
    k = pick(v, 1, .92, 1.07); x = silence(2.0)
    put(x, puff(r, .3, .95 * k, False), 0, .5); put(x, level(creak(r, .4, 25, 40, [260 * k, 640, 1200], .02), .03), .15)
    put(x, puff(r, .55, .85 * k, True, .2), .4, 1.0)                          # 举过顶时吐气
    put(x, level(rustle(r, tfnoise(r, .35, lambda t, f: band(f, 1500, .7) * bell(t, .12, .05, .08))), .05), .3)
    put(x, thump(r, .2, 130 * k, 70, .05), 1.45, .35); return put(x, pebble(r, 640 * k), 1.45, .25)                # 落回来，手里一沉


@event('form.basic.sand_palm', 4, '掌插铁砂', 'Palm drives into iron sand', '铁砂掌，一插一声，0.9 秒一下')
def _(r, v):
    k = pick(v, 1, .93, 1.07, .97); x = silence(.75)
    y = silence(.6)
    for _ in range(170):                                                      # 铁砂粒互相挤
        at = r.exponential(.055); put(y, tick(r, .008, .0012, r.uniform(2600, 7500) * k, .5), at, r.uniform(.15, 1) * np.exp(-at / .12))
    put(x, y, 0, 1.0); put(x, thump(r, .14, 210 * k, 95, .03), 0, .6); put(x, tick(r, .1, .02, 900 * k, .8), 0, 1.3)
    return put(x, level(rustle(r, tfnoise(r, .3, lambda t, f: band(f, 4300, .5) * bell(t, .1, .04, .07)), 160, .9), .03), .27)                     # 抽手，砂往回流


@event('form.basic.water_bucket_hold', 3, '桶水轻晃', 'Bucket water sways', '平举水桶，3 秒一回')
def _(r, v):
    d = pick(v, 1.5, 1.8, 1.3); x = bubbles(r, d, 16, 260, 900, lambda k: np.sin(np.pi * k))
    n = tfnoise(r, d, lambda t, f: band(f, 520 + 260 * np.sin(2 * np.pi * 1.1 * t), .5) * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2)
    put(x, level(n, .8 * np.std(x)), 0); s = np.std(x)
    return put(x, level(creak(r, .3, 14, 22, [700, 1650, 2900], .016), .5 * s), pick(v, .3, .8, .5))               # 桶梁吱一声


@event('form.basic.frog_jump', 3, '蛙跳', 'Squat leap and landing', '蛙跳，起跳到落地一声，3 秒一回')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(1.4)
    put(x, sole(r, 520 * k), 0, 1.0); put(x, puff(r, .3, k, True, .2), .02, .6)
    put(x, level(sleeve(r, .5, .2, 19, 850), .025), .1)
    for at, g in ((.66, 1), (.69, .7)):                                       # 双脚一先一后
        put(x, sole(r, 360 * k), at, 1.7 * g)
    put(x, thump(r, .3, 150, 60, .06), .66, .6); return put(x, puff(r, .3, .9 * k), .8, .35)


@event('form.basic.step_up', 3, '踏上石阶', 'Up the step and down', '踏阶，一上一下四步一声，2 秒一回')
def _(r, v):
    k = pick(v, 1, .94, 1.06); x = silence(1.65)
    for at, fc, g in ((0, 620, 1), (.42, 560, .8), (.9, 400, 1.1), (1.3, 440, .8)):                                  # 踏上、跟上、踩下、跟下
        put(x, sole(r, fc * k * r.uniform(.96, 1.04)), at, g); put(x, pebble(r, 1500 * k), at, .08 if at < .8 else .03)
    return put(x, puff(r, .35, k), .5, .25)


@event('form.basic.high_knee', 4, '急踏', 'Quick stamping steps', '急踏调息的急踏，一踏一声，半秒一下')
def _(r, v):
    x = silence(.35); put(x, sole(r, pick(v, 470, 430, 510, 450)), 0, 1.5); return put(x, level(sleeve(r, .2, .06, 25, 1100), .02), 0)


@event('form.basic.settle_breath', 2, '站定调息', 'Breath brought to rest', '急踏调息的调息，四秒一轮')
def _(r, v):
    k = pick(v, 1, .93); x = silence(3.6)
    for at, a, b, g in ((0, .55, .75, 1), (1.45, .75, 1.15, .7)):             # 头一口急，第二口匀
        put(x, puff(r, a, k, False, .5), at, .6 * g); put(x, puff(r, b, k), at + a, g)
    return x


@event('form.basic.trace_breath', 2, '溯息入定', 'Breath traced to its source', '溯息诀起运')
def _(r, v):
    d = pick(v, 2.2, 2.6); x = silence(d + .2)
    put(x, puff(r, 1.1, .9, False, .6), 0, 1.0); s = x.copy()
    y = hum(r, d - .5, lambda t: pick(v, 82, 73) * 2 ** (.5 * t / d), ends(d - .5, .6, .8), 5)                     # 气往下沉，低音反着往上找
    mix(x, y, .5, .8, s); return mix(x, bubbles(r, .8, 9, 500, 1400), d - 1.0, .12, s)


# 熬药
@event('form.brewing.stir', 3, '长勺搅锅', 'Ladle stirs the cauldron', '熬药搅动，1 秒一圈')
def _(r, v):
    k = pick(v, 1, .93, 1.08); d = .9; x = bubbles(r, d, 55, 180, 1100, lambda q: np.sin(np.pi * q) ** .6)
    n = tfnoise(r, d, lambda t, f: band(f, k * (420 + 380 * bell(t, .4, .2, .2)), .5) * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 1.5)
    put(x, level(n, 1.2 * np.std(x)), 0); s = np.std(x)
    return put(x, copper(r, .4, 520 * k, .05), pick(v, .62, .55, .68), 1.0 * s)                                     # 勺背蹭到锅壁


@event('form.brewing.fan', 3, '扇旺灶火', 'Hearth fanned to life', '熬药扇火')
def _(r, v):
    x = silence(.9)
    for i in range(2):
        put(x, swish(r, .3, .12, 260, pick(v, 900, 800, 1050), .8, 1.4, body=.6), i * .26, 1 - .2 * i)
    s = x.copy(); mix(x, blaze(r, .7, .3, .14, 260), .1, .6, s); return mix(x, embers(r, .5, 9), .25, .25, s)


@event('form.brewing.sniff', 3, '凑近闻药', 'A sniff at the brew', '熬药闻气味')
def _(r, v):
    k = pick(v, 1, 1.12, .9); x = silence(.7)
    for at, d, g in ((0, .16, .7), (.21, .3, 1)):
        put(x, tfnoise(r, d, lambda t, f: bell(t, d * .5, d * .22, d * .17) * (band(f, 1900 * k, .3) + .6 * band(f, 3900 * k, .3))), at, g)
    return x


# 尸行六式
def rot(r, d, f, g=1.0):
    """尸腔里的喉声：低、破、带痰。"""
    t = tt(d); src = signal.sawtooth(2 * np.pi * np.cumsum(f * slow(r, d, 16, .18) * (1 - .25 * t / d)) / FS) * slow(r, d, 38, .9)
    y = .9 * bpf(src, 260, 620) + .6 * bpf(src, 900, 1500) + .06 * r.standard_normal(len(t)) * slow(r, d, 30, 1)
    return g * level(y * ends(d, .06, d * .45)(t), .15)


@event('form.undead.leap', 3, '尸身扑起', 'Corpse springs', '尸行·尸跃起跳')
def _(r, v):
    k = pick(v, 1, .9, 1.1); x = silence(.9)
    put(x, cracks(r, .12, 5, 1100 * k), 0, .5); put(x, rot(r, .5, 84 * k), .02, .8); put(x, sole(r, 330), .05, 1.4)
    return put(x, sleeve(r, .6, .22, 15, 600), .08, .8)


@event('form.undead.bronze_hide', 3, '铜色漫身', 'Hide hardens to bronze', '尸行·铜皮')
def _(r, v):
    f = pick(v, 175, 158, 194); x = silence(1.7)
    put(x, rot(r, .6, 66), 0, .5)
    for i in range(7):                                                        # 从骨缝一片片漫上来
        put(x, copper(r, .7, f * (1 + .19 * i), .1 + .03 * i), .12 + .075 * i, .12 + .035 * i)
    return room(r, put(x, copper(r, .9, f, .3), .72, .5))


@event('form.undead.moon_bow', 2, '拜月吐丹', 'Corpse breathes to the moon', '尸行·拜月')
def _(r, v):
    k = pick(v, 1, .92); x = silence(3.4)
    put(x, cracks(r, .5, 6, 900 * k), .1, .2)                                 # 颈骨一节节仰上去
    put(x, rot(r, 2.0, 58 * k), .5, .7); s = x.copy()
    y = hum(r, 2.2, lambda t: 294 * k * (1 + .01 * np.sin(2 * np.pi * 3 * t)), ends(2.2, 1.1, .9), 4); mix(x, y, 1.0, .45, s)
    return mix(x, puff(r, 1.6, .7, True, .4), 1.1, .4, s)


@event('form.undead.throttle', 3, '尸手扼喉', 'Dead hands close on a throat', '尸行·锁喉；出手前 0.3 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(1.2)
    put(x, sleeve(r, .4, .22, 13, 650), 0, .7); put(x, rot(r, .4, 78 * k), 0, .5)
    put(x, tick(r, .08, .012, 780 * k, .8), .3, 1.8); put(x, thump(r, .15, 230, 120, .03), .3, .6)                 # 十指合上
    return put(x, level(creak(r, .6, 55, 30, [380 * k, 860, 1700], .018), .07), .36)


@event('form.undead.inhale', 3, '夺人生气', 'Living breath torn away', '尸行·夺气')
def _(r, v):
    k = pick(v, 1, .92, 1.1); d = 1.0; x = silence(1.3)
    put(x, tfnoise(r, d, lambda t, f: (t / d) ** 1.5 * np.clip((d - t) / .05, 0, 1) * (band(f, k * 500 * 2 ** (1.6 * t / d), .3) + .5 * band(f, k * 2200 * 2 ** (.6 * t / d), .25))), 0, 1.6)
    put(x, rot(r, .9, 62 * k), .05, .4); return put(x, tick(r, .07, .01, 520, .7), d, 1.5)                        # 嘴一合


@event('form.undead.corpse_venom', 3, '尸爪撕开', 'Rotten nails rake', '尸行·尸毒；出手前 0.25 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(.95); put(x, swish(r, .32, .2, 500, 2300 * k, .6, 1.8, body=.4), 0, 1.0)
    for i in range(4):                                                        # 四道指甲
        put(x, tfnoise(r, .12, lambda t, f: band(f, (2100 + 380 * i) * k, .3) * bell(t, .02, .008, .035)), .23 + .014 * i, 1.0)
    put(x, wet(r, .3, 800 * k), .27, .35)
    return put(x, level(tfnoise(r, .5, lambda t, f: band(f, 5000, .5) * bell(t, .1, .04, .12)), .02), .32)         # 毒液嘶嘶渗着


# 猪灵金身四式
def coins(r, d, n, f=3100):
    x = silence(d + .2)
    for _ in range(n):
        q = f * r.uniform(.8, 1.5); put(x, modes(r, .2, q * np.array([1, 1.57, 2.4]), [.035, .022, .012], [1, .6, .3]), d * r.beta(1.2, 2), r.uniform(.2, 1))
    return x


@event('form.piglin.swallow_gold', 2, '吞下金子', 'Gold goes down', '猪灵·服金')
def _(r, v):
    k = pick(v, 1, .92); x = silence(1.8)
    put(x, coins(r, .25, 7, 3000 * k), .15, .5)                               # 摸出来
    put(x, coins(r, .08, 3, 2600 * k), .72, .4); put(x, tick(r, .05, .007, 1300, .7), .8, 1.3)                      # 咬住
    put(x, thump(r, .16, 330 * k, 120, .04, .03), 1.05, .9); put(x, wet(r, .15, 700), 1.05, .3)                     # 咕咚一口
    return put(x, copper(r, .5, 260 * k, .12), 1.18, .25)


@event('form.piglin.gilding', 3, '金色漫上皮肤', 'Gold spreads over skin', '猪灵·鎏金')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(1.6)
    put(x, coins(r, .9, 26, 3600 * k), 0, .18); return room(r, put(x, ringing(r, 1.1, 660 * k, .3, (1, 1.5, 2.42, 4.2), (1, .5, .4, .2), .004), .45, .4))


@event('form.piglin.midas_touch', 3, '一掌点金', 'A palm turns metal to gold', '猪灵·点金；出手前 0.2 秒起')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(1.3)
    put(x, swish(r, .28, .17, 300, 1500 * k, .8, 1.7, body=.6), 0, .9); put(x, tick(r, .07, .01, 950 * k, .8), .2, 2.0)
    put(x, steel(r, .5, 620 * k, .08, .6), .2, .4); put(x, ringing(r, .9, 990 * k, .22, (1, 1.5, 2.42), (1, .6, .4), .003), .25, .3)                 # 铁声变成金声
    return put(x, coins(r, .4, 8, 4200 * k), .28, .12)


@event('form.piglin.gold_cast', 2, '铸成金像', 'Body cast in gold', '猪灵·铸金')
def _(r, v):
    k = pick(v, 1, .92); x = silence(2.4)
    n = rustle(r, tfnoise(r, .8, lambda t, f: band(f, 300 + 500 * t, .7) * bell(t, .5, .2, .1)), 40, .7); put(x, level(n, .1), 0)                  # 金汁浇下来
    put(x, thump(r, .5, 120, 48, .14), .68, 1.0); put(x, tick(r, .08, .012, 700), .68, 1.6)                          # 一下凝住
    return room(r, put(x, copper(r, 1.6, 147 * k, .55), .68, .7))


# 行客射艺：放箭声由出手那边放，这里只管搭箭、上弦、拉开
def tighten(r, d, wood, r0, r1, bright=1.0):
    """拉弦：弓臂越来越紧的顿挫，弦上一丝往上走的细声。"""
    x = level(creak(r, d, r0, r1, [wood, wood * 2.35, wood * 4.3], .028), .08)
    return put(x, tfnoise(r, d, lambda t, f: band(f, bright * (800 + 1500 * t / d), .5) * (.25 + t / d)), 0, .3)


def nock(r, k=1.0):
    """箭尾扣上弦。"""
    x = silence(.12); put(x, tick(r, .03, .004, 2100 * k, .7), 0, 1.0); return put(x, knock(r, 900 * k, .012), .012, .4)


@event('form.wayfarer.full_draw', 2, '弓开满月', 'Bow drawn to the full moon', '行客射艺·满月拉弓')
def _(r, v):
    k = pick(v, 1, .93); x = silence(1.45)
    put(x, tighten(r, .85, 330 * k, 12, 58), 0, 1.0); return put(x, level(creak(r, .45, 20, 9, [330 * k, 800, 1450], .03), .035), .9)              # 满弓撑着，弓臂还在微响


@event('form.wayfarer.pearls', 3, '连珠搭箭', 'Arrow after arrow nocked', '行客射艺·连珠每箭拉弦')
def _(r, v):
    k = pick(v, 1, 1.12, .92); x = silence(.42); put(x, nock(r, k), 0, 1.0); return put(x, tighten(r, .26, 520 * k, 45, 110, 1.3), .06, 1.0)


@event('form.wayfarer.repeater', 3, '弩机连上', 'Repeating latch racks', '行客射艺·连弩每次上弦')
def _(r, v):
    k = pick(v, 1, 1.08, .92); x = silence(.42)
    for i in range(5):                                                        # 棘齿一溜咔咔
        put(x, tick(r, .025, .003, 2300 * k * (1 + .06 * i)), .02 + i * .045, .8)
    put(x, tick(r, .05, .007, 1200 * k), .29, 2.2); return put(x, modes(r, .12, k * np.array([410, 980, 1900]), [.025, .015, .009], [1, .7, .4]), .29, .35)


@event('form.wayfarer.gale', 3, '横弩甩身', 'Crossbow swings level', '行客射艺·横风每次上弦')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = swish(r, .42, .16, 300, 1300 * k, .8, 1.4, body=.6); s = np.std(x)
    put(x, tick(r, .04, .005, 1700 * k), .05, 6 * s); return put(x, tick(r, .05, .007, 950 * k), .29, 11 * s)


@event('form.wayfarer.kneeling', 3, '跪地稳弦', 'One knee down, string held', '行客射艺·跪射每次拉弦')
def _(r, v):
    k = pick(v, 1, .94, 1.06); x = silence(.8)
    put(x, thump(r, .16, 170, 85, .035), 0, .7); put(x, rustle(r, tick(r, .12, .03, 1500, .9)), 0, .9)              # 膝头压草
    return put(x, tighten(r, .5, 420 * k, 16, 60, .9), .16, 1.0)


@event('form.wayfarer.kneeling_again', 3, '膝不离地再上弦', 'Still kneeling, string drawn again', '行客射艺·跪射第二箭起每次拉弦')
def _(r, v):
    k = pick(v, 1, .94, 1.06); x = silence(.42); put(x, nock(r, .9 * k), 0, .8); return put(x, tighten(r, .27, 440 * k, 30, 85, .95), .05, 1.0)


@event('form.wayfarer.parthian', 2, '拧身回弓', 'Bow drawn on the turn', '行客射艺·回马转身拉弓')
def _(r, v):
    k = pick(v, 1, 1.08); x = silence(.85); y = rustle(r, tfnoise(r, .3, lambda t, f: band(f, 1300, .8) * bell(t, .08, .03, .08)), 90, .9)
    put(x, level(y, .1), 0); put(x, level(sleeve(r, .45, .2, 22, 950), .05), .05)                                   # 脚下一拧，衣摆甩开
    return put(x, tighten(r, .3, 470 * k, 40, 95, 1.1), .28, 1.0)


@event('form.wayfarer.arrow_rain', 3, '仰弓抛箭', 'Bow raised to the sky', '行客射艺·箭雨每箭拉弦')
def _(r, v):
    k = pick(v, 1, .9, 1.1); x = silence(.45); put(x, nock(r, .8 * k), 0, .8)
    put(x, tighten(r, .24, 290 * k, 35, 80, .8), .04, 1.0); return put(x, level(sleeve(r, .35, .14, 18, 1200), .03), 0)


@event('form.wayfarer.convergence', 3, '天地搭弦', 'Heaven and earth on one string', '行客射艺·天地同至拉弦')
def _(r, v):
    k = pick(v, 1, .94, 1.06); x = silence(.95); put(x, tighten(r, .36, 380 * k, 28, 72), 0, 1.0); s = x.copy()
    mix(x, hum(r, .8, lambda t: 110 * k * 2 ** (t / .8), ends(.8, .3, .35), 4), .05, .5, s)                         # 一低一高往中间合
    return mix(x, hum(r, .8, lambda t: 440 * k * 2 ** (-t / .8), ends(.8, .3, .35), 3), .05, .35, s)


@event('form.wayfarer.dry_draw', 3, '空弓拉开', 'Empty bow pulled', '行客射艺·拉空弓，拉开那一下')
def _(r, v):
    k = pick(v, 1, .93, 1.08); x = silence(1.7); put(x, tighten(r, 1.25, 360 * k, 9, 40, .9), 0, 1.0); return put(x, puff(r, .6, k, False, .5), .2, .3)


@event('form.wayfarer.dry_ease', 3, '空弓缓松', 'Empty bow eased', '行客射艺·拉空弓，慢慢松回来')
def _(r, v):
    k = pick(v, 1, .93, 1.08); x = silence(1.5); put(x, level(creak(r, .95, 34, 8, [340 * k, 800, 1450], .03), .06), 0)
    put(x, puff(r, .8, .95 * k), .25, .6); return put(x, pluck(r, .4, 92 * k, .9, .3), .97, .25)                    # 弦归位，轻轻一颤


# ---------- 替换原版借用声的补缺 ----------
@event('form.undead.bathing', 2, '尸身沐月', 'Corpse basks in moonlight', '尸行·拜月站定之后')
def _(r, v):
    k = pick(v, 1, .9); x = silence(2.4); put(x, rot(r, 1.6, 52 * k), 0, .8)
    return mix(x, hum(r, 1.8, lambda t: 220 * k * (1 + .008 * np.sin(2 * np.pi * 2.3 * t)), ends(1.8, .7, .8), 3), .3, .5, x.copy())


@event('form.undead.swallow_breath', 3, '生气入丹', 'Stolen breath swallowed', '尸行·夺气吸到嘴')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(1.0); put(x, thump(r, .2, 260 * k, 85, .05, .04), 0, 1.0); put(x, wet(r, .2, 600 * k), 0, .3)
    return put(x, rot(r, .7, 60 * k), .14, .6)


@event('form.undead.venom_set', 3, '尸毒入肉', 'Corpse venom takes', '尸行·尸毒中了')
def _(r, v):
    k = pick(v, 1, .9, 1.12); x = silence(.9); put(x, bubbles(r, .7, 60, 300 * k, 1300 * k, lambda q: (1 - q) ** 1.2), 0, .5)
    return put(x, level(tfnoise(r, .8, lambda t, f: band(f, 4300 * k, .5) * bell(t, .1, .05, .2)), .05), 0)


@event('form.undead.bronze_step', 4, '铜皮拖步', 'Bronze-skinned tread', '尸行·铜皮在身时挪步')
def _(r, v):
    k = pick(v, 1, .93, 1.07, .97); x = silence(.55); put(x, sole(r, 260), 0, 1.6); put(x, thump(r, .2, 120, 62, .05), 0, .6)
    return put(x, copper(r, .4, 138 * k, .06), .005, .45)


@event('form.door_breaker.ram_hit', 3, '合身撞实', 'Whole body slams home', '破门斩·撞门打中')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(.8); put(x, thump(r, .4, 150 * k, 50, .1), 0, 1.1); put(x, tick(r, .15, .03, 340 * k, 1.0), 0, 2.4)
    put(x, sleeve(r, .3, .05, 14, 700), 0, .4); return put(x, cracks(r, .12, 4, 1000), .015, .2)


@event('form.basic.breath', 3, '一呼一吸', 'One slow breath', '基础功法·吐纳')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(2.2); put(x, puff(r, .95, k, False, .55), 0, .7); return put(x, puff(r, 1.15, k), .98, 1.0)


@event('form.basic.breath_clear', 3, '气息一清', 'Breath runs clear', '基础功法·吐纳一轮走完')
def _(r, v):
    k = pick(v, 1, .94, 1.06); x = silence(1.2); put(x, ringing(r, 1.1, 523 * k, .3, (1, 2.0, 3.01), (1, .3, .12)), 0, .6)
    return mix(x, puff(r, .8, .9, True, .2), .05, .3, x.copy())


@event('form.basic.light_step', 3, '轻身一提', 'Body lifts light', '基础功法·轻身')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(.9); put(x, sole(r, 700), 0, .8)
    put(x, tfnoise(r, .55, lambda t, f: bell(t, .16, .06, .13) * band(f, 600 * k * 2 ** (1.4 * np.clip(t / .4, 0, 1)), .5)), 0, 1.0)
    return mix(x, ringing(r, .6, 880 * k, .14, (1, 1.5), (1, .4)), .1, .25, x.copy())


@event('form.basic.charge', 2, '沉气蓄劲', 'Breath sinks, force gathers', '基础功法·蓄力起')
def _(r, v):
    k = pick(v, 1, .93); d = 1.6; x = silence(1.7); put(x, puff(r, .8, .85 * k, False, .6), 0, .8)
    return mix(x, hum(r, d, lambda t: 73 * k * 2 ** (.8 * t / d), lambda t: (t / d) ** 1.4 * np.clip((d - t) / .08, 0, 1), 7), 0, .9, x.copy())


@event('form.basic.charge_full', 3, '劲力蓄满', 'Force brimming', '基础功法·蓄力满')
def _(r, v):
    k = pick(v, 1, .93, 1.07); x = silence(.9); put(x, thump(r, .3, 180 * k, 74, .08), 0, 1.0); put(x, tick(r, .08, .012, 600), 0, 1.0)
    return put(x, hum(r, .7, lambda t: 147 * k + 0 * t, ends(.7, .01, .6), 6), 0, .3)


@event('form.villager.golem_lift', 3, '托举千斤', 'A golem-heavy heave', '村民拳·举傀儡打中')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(1.1); put(x, puff(r, .3, .8 * k, True, .2), 0, .8); put(x, thump(r, .4, 110 * k, 46, .12), .03, 1.1)
    put(x, copper(r, .7, 116 * k, .12), .03, .45); return put(x, level(sleeve(r, .5, .15, 12, 600), .05), .05)


@event('form.villager.inch_power', 3, '寸劲迸出', 'One-inch burst', '村民拳·寸劲打中')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(.6); put(x, tick(r, .04, .004, 1500 * k, 1.0), 0, 2.6); put(x, thump(r, .3, 260 * k, 58, .06, .012), 0, 1.0)
    return put(x, tfnoise(r, .2, lambda t, f: band(f, 420, .9) * bell(t, .02, .01, .04)), 0, 1.0)


@event('form.piglin_sword.coil_cut', 3, '缠剑回割', 'Coiled blade cuts back', '猪灵剑·缠剑收势割中')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(.75); put(x, scrape(r, .3, 3200 * k, 5200 * k, 700, lambda t: bell(t, .14, .06, .06)), 0, .8)
    put(x, tfnoise(r, .22, lambda t, f: band(f, 3400 * k - 8000 * t, .6) * bell(t, .05, .015, .05)), .1, 1.5); return put(x, wet(r, .18, 1200), .16, .25)


@event('body.choke', 3, '喉头被扼', 'A choked gasp', '被掐住脖子')
def _(r, v):
    k = pick(v, 1, .86, 1.18); x = silence(.8)
    for at, d, g in ((0, .14, 1), (.2, .1, .7), (.36, .24, .9)):
        put(x, puff(r, d, k * 1.1, False, .3) * slow(r, d, 60, .9), at, g); put(x, rot(r, d, 130 * k), at, .4 * g)
    return x


@event('weapon.whetstone.done', 3, '刃口磨成', 'Edge honed true', '磨刀磨完，指弹刀身')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(1.1); put(x, scrape(r, .22, 3600, 6200, 900, lambda t: bell(t, .1, .05, .05)), 0, .5)
    return room(r, put(x, ringing(r, .8, 1175 * k, .24, (1, 2.76, 5.4), (1, .4, .2), .003), .3, .6))


@event('weapon.whetstone.slip', 3, '磨石打滑', 'Whetstone skids', '磨不动时石头滑开')
def _(r, v):
    k = pick(v, 1, .92, 1.1); x = silence(.5); put(x, scrape(r, .16, 1700 * k, 900 * k, 420, lambda t: bell(t, .04, .02, .05)), 0, 1.0)
    return put(x, pebble(r, 1200 * k), .13, .5)


@event('weapon.scabbard.surge', 2, '鞘中剑鸣', 'Sword sings in its scabbard', '剑鞘护主那一下')
def _(r, v):
    k = pick(v, 1, .93); x = silence(2.0); t = tt(1.7)
    y = ringing(r, 1.7, 587 * k, .55, (1, 2.4, 3.9), (1, .5, .25), .006) * (1 + .5 * np.sin(2 * np.pi * 13 * t) * np.exp(-t / .5))                    # 在鞘里打颤
    put(x, y, .04, .7); return room(r, put(x, knock(r, 420, .03), 0, .5))


@event('weapon.scabbard.snap', 3, '剑在鞘中断', 'Blade snaps in the scabbard', '剑鞘里的剑断掉')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(1.0); put(x, tick(r, .05, .004, 2800 * k, 1.0), 0, 2.4); put(x, steel(r, .5, 940 * k, .05, .8), 0, .8)
    put(x, thump(r, .15, 240, 120, .03), 0, .5)
    for at in (.16, .25, .31):
        put(x, steel(r, .2, 2300 * k * r.uniform(.9, 1.2), .02, .7), at, .25)
    return room(r, x)


@event('restraint.chain.fasten', 3, '锁链拴上', 'Chain made fast', '把锁链拴到桩上、方块上')
def _(r, v):
    k = pick(v, 1, .92, 1.08); x = silence(.9)
    for i in range(6):
        put(x, steel(r, .15, 1500 * k * r.uniform(.85, 1.2), .02, .6), .05 * i + r.uniform(0, .015), .4)
    put(x, tick(r, .05, .007, 1300 * k), .4, 1.8); return room(r, put(x, steel(r, .3, 760 * k, .05, .5), .4, .7))


@event('ui.incense.plant', 3, '香插入土', 'Incense set in the ground', '求签时插香')
def _(r, v):
    x = silence(.45); put(x, rustle(r, tick(r, .2, .035, pick(v, 1700, 1500, 1950), .9)), 0, 1.0); return put(x, knock(r, pick(v, 1300, 1180, 1450), .008), .03, .25)


@event('ui.lots.settle', 3, '签意已定', 'Lot accepted', '定下一签')
def _(r, v):
    k = pick(v, 1, .93, 1.07); x = silence(.6); put(x, knock(r, 480 * k, .035), 0, .7); put(x, tick(r, .05, .007, 1100 * k), 0, 1.0)
    return put(x, rustle(r, tfnoise(r, .3, lambda t, f: band(f, 2600, .7) * bell(t, .1, .04, .07))), .06, .5)


@event('ui.goal.done', 2, '一件事了结', 'A matter settled', '剧情目标达成')
def _(r, v):
    k = pick(v, 1, .944); x = silence(2.4); put(x, ringing(r, 2.2, 392 * k, .75, (1, 2.0, 2.76, 5.4), (1, .5, .3, .1), .002), 0, .6)
    return room(r, put(x, tick(r, .04, .005, 1500, .7), 0, .5))


@event('ui.goal.revealed', 2, '心里有了数', 'A new thread appears', '剧情目标刚透露')
def _(r, v):
    k = pick(v, 1, .944); x = silence(1.8)
    for at, f, g in ((0, 294, .6), (.22, 440, .45)):                          # 低低两声，后一声往上
        put(x, ringing(r, 1.4, f * k, .4, (1, 2.01, 3.0), (1, .25, .1), .002), at, g)
    return x


@event('ui.study.done', 2, '豁然贯通', 'Insight falls into place', '学会一式')
def _(r, v):
    k = pick(v, 1, .944); x = silence(2.0)
    for at, f in ((0, 440), (.12, 587), (.24, 880)):
        put(x, ringing(r, 1.6, f * k, .42, (1, 2.01, 3.02), (1, .3, .12)), at, .4)
    return put(x, puff(r, .8, 1, True, .3), .1, .12)


# ---------- 古墓机关 ----------
SLAB = np.array([1, 1.37, 1.93, 2.71, 3.6])


def slab(r, f, ring=.06, g=1.0):
    """整块石板受力：低、闷，共振收得快。"""
    return g * (modes(r, .5, f * SLAB, [ring, ring * .7, ring * .5, ring * .3, ring * .2], [1, .7, .5, .3, .2]) + 1.2 * tick(r, .5, .012, f * 3.2, 1.0))


def grind(r, dur, fc, env, rate=70, depth=1.0):
    """石头磨石头：低频带噪声，粗糙度按重尾起伏。env(t) 为力度。"""
    return rustle(r, tfnoise(r, dur, lambda t, f: (band(f, fc, .8) + .45 * band(f, fc * 5, .7)) * env(t)), rate, depth)


def rubble(r, dur, n, lo, hi, a=1.1, b=2.6):
    """碎石滚开：一颗颗石子，越往后越稀越轻。"""
    x = silence(dur + .2)
    for _ in range(n):
        k = r.beta(a, b); put(x, pebble(r, r.uniform(lo, hi)), dur * k, r.uniform(.15, .9) * (1 - .75 * k))
    return x


@event('trap.plate.click', 3, '脚下机括一响', 'Pressure plate clicks', '踩中墓砖，机关将发')
def _(r, v):
    x = silence(.32); at = pick(v, .055, .045, .065)
    put(x, slab(r, pick(v, 210, 190, 235), .025, .35), 0)                       # 砖一沉
    put(x, copper(r, .2, pick(v, 2150, 1950, 2400), .035), at, .55)             # 墙里铜机括
    put(x, tick(r, .03, .0022, 3400), at, 2.4)
    return put(x, tick(r, .02, .0015, 4600), at + .028, .9)


@event('trap.pit.creak', 3, '石板下轴承吃力', 'Pit axle groans', '翻板将翻')
def _(r, v):
    d = pick(v, .32, .36, .29)
    x = creak(r, d, pick(v, 34, 29, 40), pick(v, 52, 44, 60), [pick(v, 185, 165, 205), 390, 720], .06)
    x = lpf(x, 1100) * np.sin(np.pi * np.linspace(0, 1, len(x))) ** .5
    return put(x / (np.abs(x).max() + 1e-9), slab(r, 120, .05, .3), .02, .6)


@event('trap.pit.swing', 3, '石板翻转', 'Pit slab swings over', '翻板翻过去')
def _(r, v):
    x = silence(1.0); at = pick(v, .42, .47, .38)
    put(x, level(grind(r, at, 240, lambda t: (t / at) ** .7 * np.minimum(1, (at - t) / .03)), .10), 0)
    put(x, level(creak(r, at, 26, pick(v, 70, 62, 80), [310, 640, 1180], .05), .05), 0)       # 铁轴
    put(x, slab(r, pick(v, 105, 95, 118), .10, .9), at)
    put(x, thump(r, .35, 120, 52, .09), at, .7)
    return room(r, put(x, slab(r, pick(v, 150, 135, 165), .06, .35), at + pick(v, .13, .15, .11)), .14, .16)


@event('trap.ceiling.grit', 3, '头顶落灰', 'Grit trickles down', '塌顶将落')
def _(r, v):
    d = pick(v, .85, .95, .78)
    x = level(rustle(r, tfnoise(r, d, lambda t, f: band(f, 4300, .8) * bell(t, .22, .1, .28)), 130, 1.1), .045)
    return put(x, level(rubble(r, d - .2, pick(v, 26, 32, 22), 2600, 6200, 1.4, 1.8), .05), 0)


@event('trap.ceiling.crush', 3, '石块砸落', 'Stones crash down', '塌顶砸在地上')
def _(r, v):
    x = silence(1.75)
    for k, (t, f) in enumerate(zip(pick(v, (0, .09, .21), (0, .13, .2, .31), (0, .06, .24)), (88, 124, 104, 150))):
        g = 1 - .2 * k
        put(x, slab(r, f * r.uniform(.92, 1.08), .10, .9 * g), t)
        put(x, thump(r, .4, 135, 46, .11), t, .8 * g)
        put(x, cracks(r, .25, 9, 1500), t, .5 * g)
    put(x, level(grind(r, .9, 420, lambda t: np.exp(-t / .25)), .05), .05)
    return room(r, put(x, rubble(r, 1.35, pick(v, 34, 40, 30), 1200, 3800, 1.3, 2.0), .22, 1.1), .16, .15)


@event('trap.lever.pull', 3, '铜拉杆扳到底', 'Bronze lever drops home', '扳下墓里的拉杆')
def _(r, v):
    x = silence(.62); at = pick(v, .27, .31, .24)
    for i in range(5):                                                         # 棘齿一格格过去
        put(x, tick(r, .03, .003, 2300 + 120 * i, .7), at * (i + .4) / 5.4, .5 + .1 * i)
    put(x, copper(r, .34, pick(v, 760, 690, 830), .09), at, .8)
    put(x, tick(r, .05, .006, 1300), at, 2.4)
    return room(r, put(x, slab(r, 170, .04, .4), at))


@event('trap.lever.back', 3, '拉杆弹回', 'Lever springs back', '拉杆自己回位')
def _(r, v):
    x = silence(.46); f = pick(v, 980, 900, 1070)
    d = .24; t = tt(d)                                                         # 弹簧松开：音高往下走的细颤
    put(x, np.sin(2 * np.pi * np.cumsum(520 - 900 * t) / FS) * (1 + .6 * np.sin(2 * np.pi * 47 * t)) * np.exp(-t / .07), 0, .16)
    put(x, tick(r, .03, .003, 2600), 0, .8)
    return room(r, put(put(x, copper(r, .22, f, .05), .15, .45), tick(r, .04, .004, 1900), .15, 1.1))


@event('trap.door.sink', 2, '石门沉入地下', 'Stone door sinks away', '暗门打开')
def _(r, v):
    d = pick(v, 1.3, 1.42); x = silence(d + .45)
    put(x, slab(r, 130, .05, .4), 0)
    put(x, level(grind(r, d, pick(v, 300, 265), lambda t: np.minimum(1, t / .12) * np.minimum(1, (d - t) / .04), 42, 1.1), .24), .03)
    put(x, level(creak(r, d, 15, 24, [230, 510, 940], .09), .035), .03)          # 两边墙的涩劲
    put(x, slab(r, pick(v, 78, 72), .13, 1.0), d)
    put(x, thump(r, .4, 100, 40, .12), d, .9)
    return room(r, put(x, rubble(r, .3, 8, 2200, 4600), d + .03, .2), .18, .16)


@event('trap.disarm.work', 4, '指间拨弄铜片', 'Fiddling with bronze works', '拆机关，每 0.8 秒一次')
def _(r, v):
    d = .42; x = silence(d + .05); f = pick(v, 3100, 2750, 3500, 2900)
    for a, l in pick(v, ((0, .13), (.2, .16)), ((.02, .24),), ((0, .08), (.12, .08), (.25, .12)), ((0, .17), (.27, .09))):
        put(x, level(rustle(r, tfnoise(r, l, lambda t, g: band(g, f, .35) * np.sin(np.pi * np.clip(t / l, 0, 1))), 260, 1.1), .06), a)
        put(x, tick(r, .02, .0018, f * 1.3), a + l * .9, .55)
    return put(x, copper(r, .15, f * .8, .025), pick(v, .34, .27, .36, .18), .22)


def files():
    return [(n, i) for n, e in EVENTS.items() for i in range(e['n'])]


def path(name, i):
    return OUT / (name.replace('.', '/') + f'_{"abcdefgh"[i]}.ogg')


def render(job):
    name, i = job
    rng = np.random.default_rng(zlib.crc32(f'{name}/{i}'.encode()))
    e = EVENTS[name]
    x = e['fn'](rng, i)
    if e['loop']:                                     # 循环件：尾巴叠回开头，首尾相接
        k = int(e['loop'] * FS); w = np.linspace(0, np.pi / 2, k)
        y = hpf(x, 35)[int(.1 * FS):]; z = y[:-k].copy(); z[:k] = z[:k] * np.sin(w) + y[-k:] * np.cos(w)
        x = z * 10 ** ((-26 - loudness(z)) / 20)
    elif e['overlap']:                                # 定时接播件：首尾等功率淡入淡出，前后两次交叠时响度不塌
        k = int(e['overlap'] * FS); w = np.linspace(0, np.pi / 2, k)
        x = hpf(x, 35)[int(.1 * FS):]; x *= 10 ** ((-26 - loudness(x)) / 20)
        x[:k] *= np.sin(w); x[-k:] *= np.cos(w)
    else:
        x = finish(x, fade_out=.3 if len(x) > 2.5 * FS else .03, keep_head=name.startswith('form.'))   # 各式的声音照动作排时刻，头上不裁
    p = path(name, i)
    p.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(FS), '-ac', '1', '-i', '-', '-c:a', 'libvorbis',
                    '-q:a', '5', '-map_metadata', '-1', '-fflags', '+bitexact', '-flags:a', '+bitexact', str(p)],
                   input=x.astype('<f4').tobytes(), check=True)
    return name, i, len(x) / FS


if __name__ == '__main__':
    todo = [j for j in files() if not sys.argv[1:] or j[0].startswith(tuple(sys.argv[1:]))]
    with ProcessPoolExecutor(4) as ex:
        done = list(ex.map(render, todo))
    print(len(done), '个文件，共', round(sum(d[2] for d in done), 1), '秒')
