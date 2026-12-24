# 多语种语音数据集（AudioSpider 采集）

由 `offical_code/AudioSpider` 的多语种采集链路自动构建，共 **186 条片段 / 77.3 分钟 / 15 个语种 / 33 档公开播客**。

## 目录结构

```
data/
├── README.md                 本说明
├── all.csv                   全语种清单（Audio:FILE,Text:LABEL,language,...）
├── metadata.jsonl            全量元信息（播客、原始链接、校验方式、时间）
├── dataset_stats.csv         每语种规模统计
├── splits/                   train/val/test（尽量按播客切分，说话人不重叠）
├── _feeds/                   各语种发现的 RSS 源快照
├── lid/                      LID 微调格式（labels.json + nemo/hf/speechbrain/kaldi 清单，由 lid_build.py 生成）
└── {lang}/
    ├── audio/{lang}_XXXX.wav 16kHz 单声道 WAV 片段
    ├── {lang}.csv            该语种清单
    ├── manifest.jsonl        该语种逐条元信息（含转写文本）
    └── raw/                  每集只保留前 4 分钟的原始音频（中间产物，可删除）
```

## 语种与规模

| 语种代码 | 语言 | 片段数 | 时长(分钟) | 播客数 | 平均时长(秒) |
|---|---|---:|---:|---:|---:|
| cmn | 中文 | 12 | 5.0 | 2 | 25.0 |
| eng | 英文 | 12 | 5.0 | 2 | 25.0 |
| yue | 粤语 | 12 | 5.0 | 3 | 25.0 |
| jpn | 日文 | 12 | 5.0 | 3 | 25.0 |
| kor | 韩文 | 12 | 5.0 | 2 | 25.0 |
| vie | 越南语 | 12 | 5.0 | 2 | 25.0 |
| ind | 印尼语 | 12 | 4.9 | 2 | 24.6 |
| tha | 泰语 | 12 | 5.0 | 2 | 25.0 |
| msa | 马来语 | 17 | 7.1 | 3 | 25.0 |
| tgl | 菲律宾语 | 13 | 5.4 | 2 | 25.0 |
| ara | 阿拉伯语 | 12 | 5.0 | 2 | 25.0 |
| hin | 印地语 | 12 | 5.0 | 2 | 25.0 |
| por | 葡萄牙语 | 12 | 4.9 | 2 | 24.3 |
| nld | 荷兰语 | 12 | 5.0 | 2 | 25.0 |
| pol | 波兰语 | 12 | 5.0 | 2 | 25.0 |
| 合计 | 15 语种 | 186 | 77.3 | 33 | 24.9 |

## 采集方式

1. **发现源**：用每个语种的**母语关键词**在该语言的主要地区（如 `jp`/`kr`/`vn`/`hk`）搜索 Apple Podcasts，得到播客 RSS 地址（`multilang.py::search_apple`）。
2. **语种校验**：解析 RSS 的 `<language>` 标签并归一到 15 语种代码；标签缺失时用文字系统（假名/谚文/泰文/阿拉伯文/天城文）判断，拉丁字母语言则用 `py3langid` 做文本语种识别，校验方式记录在 `lang_verify` 字段。
3. **限量抓取**：只对每集发 `Range: bytes=0-12MB` 请求抓前 4 分钟，避免整集下载；原始片段先落 `raw/`，切片完成后可删除。
4. **切片清洗**：ffmpeg 切成 25 秒、16kHz、单声道、PCM 16bit；丢弃时长不足、音量过低（近似静音）的片段，重命名为 `{lang}_XXXX.wav`。
5. **自动转写**：本地 Whisper（large-v3-turbo）按语种强制解码，生成 `Text:LABEL`。
6. **片级复核**：转写后再用文本反向验证语种——非拉丁文字看目标文字字符占比，拉丁文字看 `py3langid` 与母语功能词，不通过的片段标记 `rejected` 并不进入清单。

## 划分方式

语种内有 3 档及以上播客时按 `feed_url` 切分（同一档播客只出现在一个集合，避免说话人泄漏）；只有 2 档播客的语种按片段切分以保证三集合齐全。当前 train 106 / val 41 / test 39 条，val 与 test 覆盖 15 个语种。

## 已知限制

- 文本标注由 ASR 自动生成，存在识别错误（当前 0 条为空文本），用于训练前建议抽样人工校对；`metadata.jsonl` 中保留了 `asr_model` 便于追溯。
- 播客为多人对话/访谈场景，片段内可能存在重叠说话人，不等同于纯净的客服单句。
- 语种校验方式分布：{'rss_tag': 182, 'han_keyword': 4}；`unverified` 表示源级语种未确认，仅靠片级转写复核把关，可在报告中如实说明。
- 音频版权归各播客作者所有，此处仅用于课程教学与研究，不得商用或再分发。

## 复现命令

```bash
cd offical_code/AudioSpider
python multilang_collect.py collect --langs all --clips 12   # 采集
python multilang_transcribe.py                              # 转写
python multilang_build.py                                   # 打包
```
