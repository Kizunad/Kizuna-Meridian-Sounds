# 通用音效

## 怎么用

在自己的 `fabric.mod.json` 里把 `meridian_sounds` 列进 `depends`，然后按事件名引用：

- 目录和数据文件：`sound_id: "meridian_sounds:hit.parry"`。
- 自己的 `sounds.json`：`{"name": "meridian_sounds:body.bandage.wrap", "type": "event"}`，可另设音量和音高，字幕用自己的。
- 代码：`MeridianSounds.get("ui.page.turn")`。名字写错会当场报错。

一个事件有几个变体，游戏随机挑一个播，不用自己轮换。

## 命名

`类别.对象.动作`，例如 `weapon.sword.swing`、`town.door.open`。类别有：

| 类别 | 内容 |
|---|---|
| `weapon` | 挥空、出鞘入鞘、弓弩 |
| `thrown` | 四种暗器的出手、打中、落木、落石，袖箭空响 |
| `hit` | 命中、格挡、兵器相撞 |
| `voice` | 吃痛、闷哼、惨叫、咳嗽 |
| `body` | 骨折、复位、包扎、倒地、喘息 |
| `move` | 踏瓦、踏水、落地、蹬墙、滑铲、攀爬 |
| `qi` | 运功、聚气、冲穴、走火和五种属性 |
| `town` | 钟鼓梆子、门、茶酒、车马、狗 |
| `ui` | 翻书、铜钱、落印、提示、失败 |
| `wild` | 野兽、风、雷、冰、地火 |
| `restraint` | 镣铐、铁链、绳索 |
| `status` | 点穴、迟缓、中毒、眩晕 |
| `ambience` | 首尾相接的底噪，要循环播放 |

## 响度

普通声音统一到同样响，底噪轻一档。远近和场合的差别由播放时的音量决定。
