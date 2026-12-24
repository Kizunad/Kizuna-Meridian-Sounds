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
        x = finish(x, fade_out=.3 if len(x) > 2.5 * FS else .03)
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
