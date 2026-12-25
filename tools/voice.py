#!/usr/bin/env python3
"""人声：Qwen3-TTS VoiceDesign，音色只用文字描述。原始 wav 存 <输出目录>，已有的跳过，断了能接着跑。
用法：KZ_BG_NEED_MB=9500 kz-bg -- ~/models/tts/venv/bin/python tools/voice.py <输出目录> [事件前缀…]（实测峰值 9.4 GiB，在 WSL 编译机上跑）；TTS_TURN=<种子偏移> 出备选
入库：python3 tools/voice.py --ingest <输出目录>（系统 python，裁静音、规整响度、转 ogg；缺变体的事件整个跳过）。
峰值超过 10 GiB 自己停。"""
import os, resource, sys, threading, time, zlib
from pathlib import Path

# 事件: (中文字幕, 英文字幕, 何时播, [(音色描述, 念的字)…])；每个变体换人，不要千人一声
V = {
 'voice.hawk.grinder': ('磨刀匠吆喝', 'Knife grinder calls out', '磨刀匠走街', [
   ('六十多岁的老汉，嗓音沙哑苍老，走街串巷吆喝，拖长腔，尾音上扬', '磨剪子嘞，戗菜刀！'),
   ('五十来岁的瘦小汉子，嗓音尖亮，吆喝声拉得很长', '磨刀嘞，磨剪子！'),
   ('四十多岁的粗壮汉子，嗓音浑厚，慢悠悠地吆喝', '戗刀磨剪子嘞！')]),
 'voice.hawk.tea': ('茶摊叫卖', 'Tea seller calls out', '茶摊揽客', [
   ('十七八岁的姑娘，嗓音清脆，热情叫卖', '热茶，刚沏的热茶！'),
   ('五十多岁的大娘，嗓门敞亮，和气地招呼路人', '喝碗茶再走吧！'),
   ('二十来岁的小伙计，嗓音明快，叫卖声短促', '大碗茶，解渴嘞！')]),
 'voice.hawk.food': ('吃食叫卖', 'Food seller calls out', '包子铺、糖葫芦、小吃摊', [
   ('三十多岁的汉子，嗓音洪亮，早市上叫卖', '包子，热腾腾的肉包子！'),
   ('六十岁的老伯，嗓音苍老温厚，拖着长腔叫卖', '冰糖葫芦嘞！'),
   ('四十岁的妇人，嗓音爽利，叫卖声一口气喊完', '炊饼，新出炉的炊饼！'),
   ('十四五岁的少年，嗓音清亮，边走边喊', '瓜子花生，桂花糕！')]),
 'voice.greet.keeper': ('掌柜招呼', 'Shopkeeper greets', '进铺子', [
   ('四十多岁的男掌柜，嗓音圆润和气，热络招呼客人', '客官，里边请！'),
   ('三十多岁的老板娘，嗓音爽朗带笑', '哟，来啦，随便看看。'),
   ('六十多岁的老掌柜，嗓音低缓，斯文客气', '贵客临门，请坐。'),
   ('二十来岁的店小二，嗓音又亮又快，殷勤', '来嘞！您几位？')]),
 'voice.guard.halt': ('差人喝令', 'Guard shouts an order', '差役、捕快拦人', [
   ('三十多岁的壮年差役，嗓音粗硬低沉，厉声喝令，短促有力', '站住！'),
   ('四十多岁的捕头，嗓音沙哑威严，冷声喝问', '什么人！'),
   ('二十多岁的年轻差役，嗓音紧绷高亢，大声喝止', '不许动！'),
   ('五十岁的老差役，嗓音浑厚，不耐烦地呵斥', '让开，都让开！')]),
 'voice.crowd.cheer': ('围观叫好', 'Onlookers cheer', '擂台、卖艺', [
   ('三十岁的汉子，在人群里扯着嗓子大声喝彩', '好！好功夫！'),
   ('二十来岁的女子，惊喜地高声叫好', '好！再来一个！'),
   ('六十岁的老汉，哑着嗓子由衷喝彩', '好！'),
   ('十来岁的男孩，激动地尖声叫好', '打得好！')]),
 'voice.kid.play': ('孩童嬉闹', 'Children play', '街巷孩童', [
   ('七八岁的小男孩，童声稚嫩，兴奋地嚷嚷', '快来呀，来追我呀！'),
   ('六七岁的小女孩，童声清甜，咯咯笑着说', '嘻嘻，抓不到我！'),
   ('九岁的男孩，童声响亮，得意地喊', '我赢啦！')]),
 'voice.monk.chant': ('和尚念经', 'Monk chants', '寺庙', [
   ('五十多岁的僧人，嗓音低沉平缓，音调几乎不变，绵长地诵经', '南无阿弥陀佛，南无阿弥陀佛。'),
   ('三十岁的僧人，嗓音清朗平和，匀速诵经', '观自在菩萨，行深般若波罗蜜多时。'),
   ('七十岁的老僧，嗓音苍老低哑，缓慢诵念', '如是我闻，一时佛在舍卫国。')]),
 'voice.watch.night': ('更夫报更', 'Night watchman calls', '夜里打更', [
   ('五十多岁的更夫，嗓音苍凉，深夜里拖长腔喊', '天干物燥，小心火烛！'),
   ('六十岁的更夫，嗓音沙哑疲惫，慢慢地喊', '夜深喽，关门落锁！')]),
 'voice.fight.shout': ('出招喝声', 'Fighter shouts', '出招', [
   ('二十多岁的习武男子，从丹田发力的短促喝声，爆发力强，不像念字', '喝！'),
   ('四十多岁的武师，嗓音雄浑，沉声断喝', '哈！'),
   ('二十来岁的习武女子，清亮短促的喝声', '嘿！'),
   ('五十多岁的老拳师，沙哑的发力声', '嗨！'),
   ('十六七岁的少年，嗓音清亮，用尽全力的喝声', '呀！')]),
}


# orch 12-23：35 条要是超过 3 小时，只做这 15 条
FIRST = ('voice.fight.shout', 'voice.guard.halt', 'voice.hawk.grinder', 'voice.hawk.tea')
LIMIT_HOURS = 3
# 重录过的条目：种子往后挪几位（识别核字、量音高后挑的）
RETAKE = {'voice.guard.halt_a': 50, 'voice.guard.halt_b': 30, 'voice.fight.shout_a': 50, 'voice.fight.shout_b': 10, 'voice.fight.shout_d': 50,
          'voice.fight.shout_e': 20, 'voice.kid.play_c': 10, 'voice.hawk.food_d': 10}
CAP = 125      # 12.5 帧一秒，最长 10 秒
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'src/main/resources/assets/meridian_sounds/sounds'
EVENTS = {n: dict(zh=zh, en=en, when=when, n=len(vs), lines=vs) for n, (zh, en, when, vs) in V.items()}


def path(name, i):
    return OUT / (name.replace('.', '/') + f'_{"abcdefgh"[i]}.ogg')


def ready():
    """变体齐了的事件，catalog.py 和 demo.py 只带这些。"""
    return {n: e for n, e in EVENTS.items() if all(path(n, i).exists() for i in range(e['n']))}


def ingest(src):
    import subprocess
    import numpy as np
    from dsp import FS, finish
    names = [(n, i, src / f'{n}_{"abcdefgh"[i]}.wav') for n, i, *_ in items()]
    lost = {n for n, _, w in names if not w.exists()}      # 缺变体的事件整个不入库
    if lost:
        print('没齐、这次不入库：' + '、'.join(sorted(lost)))
    names = [x for x in names if x[0] not in lost]
    for n, i, w in names:
        x = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', str(w), '-ac', '1', '-ar', str(FS), '-f', 'f32le', '-'], capture_output=True, check=True).stdout, '<f4').astype(float)
        e = np.sqrt(np.convolve(x ** 2, np.ones(882) / 882, 'same')); on = np.nonzero(e > e.max() * .03)[0]
        x = finish(x[max(0, on[0] - 1300):on[-1] + 3500], fade_in=.01, fade_out=.06)
        if not .15 < len(x) / FS < 6:
            print('时长可疑', n, i, round(len(x) / FS, 2))
        q = path(n, i); q.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'f32le', '-ar', str(FS), '-ac', '1', '-i', '-', '-c:a', 'libvorbis', '-q:a', '4', '-map_metadata', '-1',
                        '-fflags', '+bitexact', '-flags:a', '+bitexact', str(q)], input=x.astype('<f4').tobytes(), check=True)
    print(len(names), '条入库')


def items(prefixes=()):
    for ev, (*_, vs) in V.items():
        if not prefixes or ev.startswith(tuple(prefixes)):
            for i, (who, text) in enumerate(vs):
                yield ev, i, who, text


def widen(net):
    """这类 CPU 没有 bf16 指令，半精度全靠软件模拟，慢到不能用；int8 动态量化又会让模型停不下来、越念越含糊（12-25 试过，六条全废）。
    所以逐层转 fp32，转一层就把权重文件映射进来的内存页还给系统，免得半精度和单精度两份同时占着。"""
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)

    def release():
        for line in Path('/proc/self/maps').read_text().splitlines():
            if line.endswith('.safetensors'):
                a, b = (int(v, 16) for v in line.split()[0].split('-'))
                libc.madvise(ctypes.c_void_p(a), ctypes.c_size_t(b - a), 21)      # MADV_PAGEOUT
    release()
    size = 0
    for c in net.modules():
        for q in c.parameters(recurse=False):
            q.data = q.data.float(); size += q.numel()
            if size > 5e7:
                release(); size = 0
    net.float(); release()


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    todo = [(ev, i, w, t) for ev, i, w, t in items(sys.argv[2:]) if not (out / f'{ev}_{"abcdefgh"[i]}.wav').exists()]
    todo.sort(key=lambda x: x[0] not in FIRST)
    print('要做', len(todo), flush=True)
    if not todo: return
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576

    def guard():
        while True:
            if peak() > 10:
                print(f'峰值 {peak():.1f} GiB，超过 10，停', flush=True); os._exit(9)
            time.sleep(.3)
    threading.Thread(target=guard, daemon=True).start()
    import torch, soundfile as sf
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(int(os.environ.get('TTS_THREADS', 4)))
    m = Qwen3TTSModel.from_pretrained(str(Path.home() / 'models/tts/Qwen3-TTS-12Hz-1.7B-VoiceDesign'), device_map='cpu', dtype=torch.bfloat16)
    widen(m.model.talker); widen(m.model.speech_tokenizer.model)
    print(f'载入完，峰值 {peak():.1f} GiB', flush=True)
    spent, cut = [], False
    for ev, i, who, text in todo:
        if cut and ev not in FIRST:
            break
        t = time.time(); name = f'{ev}_{"abcdefgh"[i]}'
        for turn in range(4):                      # 念到上限还没停 = 没念好，换种子重来
            torch.manual_seed(zlib.crc32(name.encode()) + turn + int(os.environ.get('TTS_TURN', RETAKE.get(name, 0))))
            w, sr = m.generate_voice_design(text=text, language='Chinese', instruct=who + '。', max_new_tokens=CAP)
            if len(w[0]) / sr < (CAP - 2) / 12.5:
                break
            print(f'{name} 第 {turn + 1} 次念到上限没停', flush=True)
        else:
            continue
        sf.write(out / f'.{name}.tmp.wav', w[0], sr); (out / f'.{name}.tmp.wav').rename(out / f'{name}.wav')
        print(f'{name} {text} {len(w[0]) / sr:.1f}s 用 {time.time() - t:.0f}s 峰值 {peak():.1f} GiB', flush=True)
        spent.append(time.time() - t)
        if len(spent) == 4:
            hours = sum(spent) / 4 * len(todo) / 3600
            cut = hours > LIMIT_HOURS
            print(f'估计全部要 {hours:.1f} 小时' + ('，只做要紧的 15 条' if cut else ''), flush=True)


if __name__ == '__main__':
    ingest(Path(sys.argv[2])) if sys.argv[1] == '--ingest' else main()
