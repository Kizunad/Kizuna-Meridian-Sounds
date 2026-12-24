# 仓库协作约定

- 本仓只放 Minecraft Java 版 26.2 的声音事件、ogg、字幕和来源记录，不放玩法代码，不依赖别的 Kizuna 附属。
- `sounds.json`、语言文件、`CREDITS.md`、`meridian_sounds_events.txt` 由 `tools/catalog.py` 生成，不手改；加声音改 `tools/synth.py`（合成）、`tools/cc0.py`（素材截取）或 `tools/voice.py`（人声）。
- 只收自制合成、CC0 或公有领域素材，以及权重许可允许再分发的语音合成；每个文件都要有来源。
- 一段素材只用在一个事件里，每个事件尽量有 3 个以上变体。
- 改完跑 `python3 tools/check.py`：响度、峰值、首尾、单声道、大小。
- 简体中文沟通、文档与注释；公开标识符用英文。文档唯一编辑源为 `docs/wiki/`。
- 未获授权不提交、推送或远端建仓。许可为 PolyForm Noncommercial 1.0.0。
- 构建、测试一律走工作区的 `kz`，不直接运行 `./gradlew`。
