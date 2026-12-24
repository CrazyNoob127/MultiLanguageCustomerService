# 15 语种语音识别数据采集与 LID 微调 —— 复现文档

本工程从**零数据**开始，用自研爬虫采集 15 个语种的播客语音，构建语种识别（LID）数据集，
在 fairseq 0.12 上微调 wav2vec2 分类模型，并给出可用的推理入口。

- 采集：`AudioSpider/`（RSS 发现 + 头部抓取 + 切片 + Whisper 转写 + 语种复核）
- 数据集：`data/{lang}/`（原始片段）→ `data/lid_v2/`（LID 数据集包，含 4 套主流训练格式）
- 训练：`fairseq_lid/`（fairseq 0.12 + Python 3.14 兼容层 + 自写训练 driver）
- 推理：`fairseq_lid/infer_lid.py`

> 模型侧的深入说明（兼容层 5 个坑、实验设计、每类指标、混淆矩阵）在 **`fairseq_lid/README.md`**，
> 本文档是"从裸机到能识别语种"的完整复现路径。

---

## 0. 成果速览

| 项目 | 数值 |
|---|---|
| 语种数 | 15（cmn/eng/yue/jpn/kor/vie/ind/tha/msa/tgl/ara/hin/por/nld/pol） |
| 有效语音片段 | **523 条 × 25s**（约 3.6 小时），来自 **120 档节目 / 语言×节目去重** |
| 5s 子片段 | 2611 条 |
| 模型 | wav2vec2-base（`wav2vec_small.pt`）+ mean pooling + 15 类线性头，94.6M 参数 |
| 同源测试 | 5s **0.8836** / 25s 整段 **0.8816**（macro-F1 0.8857 / 0.8854） |
| 跨节目测试（未见节目/主播） | 5s 0.5637 / 25s 整段 **0.7212**（21 窗平均，实测 75/104） |
| 训练硬件 | RTX 4060 Laptop 8GB，25 epoch ≈ 22 分钟 |

---

## 1. 环境

### 1.1 解释器（重要：只用 conda 环境，不要建 venv）

```powershell
# 解释器路径（所有命令都用它）
D:\Anaconda\envs\SDXX\python.exe
```

环境实测版本：

| 组件 | 版本 |
|---|---|
| Python | 3.14.0 |
| torch | 2.15.0+cu134（CUDA 13.4，可用） |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8GB） |
| transformers | 5.26.0（Whisper 转写用） |
| soundfile / numpy | 0.14.0 / 2.5.4 |
| py3langid | 0.4.0（**必需**，文本语种复核用） |
| ffmpeg | 6.x full build（切片、重采样） |

从零重建环境（可选）：

```powershell
conda create -n SDXX python=3.14 -y
conda activate SDXX
D:\Anaconda\envs\SDXX\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu134
D:\Anaconda\envs\SDXX\python.exe -m pip install transformers soundfile numpy requests feedparser py3langid tqdm
# ffmpeg 需在 PATH 中：https://www.gyan.dev/ffmpeg/builds/
ffmpeg -version
```

### 1.2 预训练权重与模型缓存

| 文件 | 大小 | 来源 |
|---|---|---|
| `fairseq_lid/checkpoints/wav2vec_small.pt` | 950 MB | `https://dl.fbaipublicfiles.com/fairseq/wav2vec/wav2vec_small.pt` |
| `.hf_cache/hub/models--openai--whisper-large-v3-turbo/` | ~1.6 GB | Whisper 转写模型（首次运行自动下载到工程内，不占 C 盘） |

```powershell
# 权重下载（已存在则跳过）
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq_lid\checkpoints
curl.exe -L -o wav2vec_small.pt https://dl.fbaipublicfiles.com/fairseq/wav2vec/wav2vec_small.pt
```

### 1.3 磁盘与耗时

| 阶段 | 磁盘 | 耗时（实测） |
|---|---|---|
| 采集 15 语种（首轮） | `data/` ≈ 1.9 GB | 7~10 分钟（`--jobs 3`） |
| 增量补采 + 二次补采 | +0.6 GB | 12 分钟 |
| Whisper 转写（360 条新片段，cuda） | — | 7 分钟 |
| `lid_build.py --segment 5` | `data/lid_v2/` 清单 + 切片 ≈ 1.2 GB | 3 分钟 |
| 训练 25 epoch（5s，batch 16） | 每个 ckpt 361 MB | 22 分钟 |

---

## 2. 目录结构

```
offical_code/
├── AudioSpider/                     # 多语种采集与数据集构建
│   ├── config.py                    # LANGUAGES（15 语种关键词/国家）与 MULTILANG（采集参数）
│   ├── multilang.py                 # 发现/采集/切片/死域名/文本语种判定（核心库）
│   ├── multilang_collect.py         # 采集入口：discover / collect / status
│   ├── incremental_collect.py       # 增量采集：补更多节目源与主播
│   ├── multilang_transcribe.py      # Whisper 转写 + 片级语种复核
│   ├── lid_build.py                 # 构建 LID 数据集包（utt / seg5s / 4 套格式）
│   ├── discover.py / collect.py / main.py   # 上游通用爬虫（单语种、非本任务主链路）
│   └── README.md                    # 上游爬虫文档
├── data/
│   ├── {lang}/audio/*.wav           # 16kHz 单声道 25s 片段
│   ├── {lang}/raw/*                 # 每集抓到的头部原始音频（240s）
│   ├── {lang}/manifest.jsonl        # 每语种片段清单（含 text/podcast/rejected 等）
│   ├── {lang}/{lang}.csv            # AudioSpider 通用格式
│   ├── _feeds/{lang}.json           # feed 快照（可 --resume 复用）
│   ├── _feeds/dead_hosts.json       # 下载失败域名（自动累积）
│   ├── _feeds/incremental_summary.json
│   ├── lid/                         # 旧版 LID 包（186 条，仅作对照）
│   └── lid_v2/                      # 当前 LID 包（523 条）
├── data_lid_v2/                     # fairseq 格式（同源随机划分）
├── data_lid_v2_multipod/            # fairseq 格式（多节目进 train，未见节目 test）
├── data_lid_v2_podcast/             # fairseq 格式（单节目进 train，对照用）
├── fairseq/                         # fairseq 0.12 源码（仅一处新增文件，见 6.2）
└── fairseq_lid/
    ├── fairseq_bootstrap.py         # Python 3.14 + fairseq 0.12 兼容垫片
    ├── lid_common.py                # 任务/模型/loader/评估/指标
    ├── prepare_lid_data.py          # data/lid_v2 → fairseq tsv/lid/dict
    ├── train_lid.py                 # 训练 + 评估主程序
    ├── eval_ckpt.py                 # 任意 ckpt × 任意数据目录复评
    ├── make_grouped_split.py        # 单节目进 train 的节目源不相交划分
    ├── make_grouped_split_multi.py  # 多节目进 train 的划分（见 9.2）
    ├── infer_lid.py                 # 推理入口
    ├── smoke_test.py                # 20 秒自检
    ├── checkpoints/wav2vec_small.pt
    └── runs/                        # 各次训练产物
```

---

## 3. 步骤一：多语种语音采集

### 3.1 语种与采集参数

`AudioSpider/config.py` 的 `LANGUAGES` 定义 15 个语种（`zh_name` / `whisper` 代码 / 检索关键词 / 目标国家）：

| 代码 | 语种 | Whisper | 关键词示例 |
|---|---|---|---|
| cmn | 中文 | zh | 播客、新闻、有声书 |
| eng | 英文 | en | podcast、news、storytelling |
| yue | 粤语 | yue | 廣東話、粵語、香港 |
| jpn | 日文 | ja | ポッドキャスト、ニュース、ラジオ |
| kor | 韩文 | ko | 팟캐스트、뉴스、라디오 |
| vie | 越南语 | vi | podcast、tin tức、câu chuyện |
| ind | 印尼语 | id | podcast、berita、cerita |
| tha | 泰语 | th | พอดแคสต์、ข่าว、เรื่องเล่า |
| msa | 马来语 | ms | podcast、berita、cerita |
| tgl | 菲律宾语 | tl | podcast、balita、kuwento |
| ara | 阿拉伯语 | ar | بودكاست、أخبار、قصص |
| hin | 印地语 | hi | पॉडकास्ट、समाचार、कहानी |
| por | 葡萄牙语 | pt | podcast、notícias、histórias |
| nld | 荷兰语 | nl | podcast、nieuws、verhalen |
| pol | 波兰语 | pl | podcast、wiadomości、historie |

`MULTILANG`（采集参数，默认值）：

```python
{
  "clips_per_language": 12,       # 每语种有效片段目标
  "clip_seconds": 25,             # 片段时长
  "episodes_per_language": 4,     # 每语种取几集
  "max_episodes_per_podcast": 2,  # 单档节目最多取几集
  "head_seconds": 240,            # 每集只抓前 240s（Range 请求）
  "max_head_bytes": 12MB,
  "rss_probe_limit": 40,          # 每语种最多探测多少候选 RSS
  "min_episode_seconds": 120,     # 过滤太短的集
  "max_episode_seconds": 7200,
  "target_sample_rate": 16000
}
```

### 3.2 首轮采集（15 语种）

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\AudioSpider

# 1) 只发现源，快照写入 data/_feeds/{lang}.json
& "D:\Anaconda\envs\SDXX\python.exe" multilang_collect.py discover

# 2) 发现 + 抓头部 + 切片（15 语种并行 3 个）
& "D:\Anaconda\envs\SDXX\python.exe" multilang_collect.py collect --jobs 3

# 3) 查看进度
& "D:\Anaconda\envs\SDXX\python.exe" multilang_collect.py status
```

产物：`data/{lang}/audio/{lang}_0001.wav …`（16k 单声道 25s）、`raw/`（原始头部）、`manifest.jsonl`。

`manifest.jsonl` 单条记录：

```json
{"clip_id": "cmn_0003", "language": "cmn", "language_name": "中文",
 "audio": "audio/cmn_0003.wav", "duration": 25.0,
 "podcast": "…节目名…", "episode": "…单集标题…", "episode_url": "…",
 "feed_url": "…", "rss_language": "zh", "country": "CN", "keyword": "播客",
 "lang_verify": "rss_tag", "text": "…转写文本…", "detected_language": "zh"}
```

### 3.3 增量采集（扩节目源/主播，本数据集的关键一步）

首轮每语种只有 2~3 档节目，模型会学成"识别节目"。`incremental_collect.py` 的做法：
重新发现并**合并**快照（旧快照不丢）→ 新节目排前面 → 单档节目只取 1 集 → 只补差额。

```powershell
# 全量补 24 条/语种
& "D:\Anaconda\envs\SDXX\python.exe" incremental_collect.py --langs all --new-clips 24 --jobs 3

# 源太少的语种加大探测力度二次补采
& "D:\Anaconda\envs\SDXX\python.exe" incremental_collect.py --langs eng por ind hin msa `
    --new-clips 24 --max-accept 40 --max-probe 150

# 汇总在 data/_feeds/incremental_summary.json
```

增量效果：片段 186 → **523**，节目档数 33 → **120**（每语种 4~11 档）。

| 语种 | 片段/节目 | 语种 | 片段/节目 |
|---|---|---|---|
| cmn | 48 / 11 | msa | 44 / 10 |
| eng | 36 / 8 | tgl | 21 / 4 |
| yue | 34 / 9 | ara | 36 / 8 |
| jpn | 36 / 9 | hin | 30 / 7 |
| kor | 32 / 7 | por | 40 / 9 |
| vie | 36 / 8 | nld | 32 / 7 |
| ind | 29 / 7 | pol | 33 / 8 |
| tha | 36 / 8 | | |

### 3.4 采集侧的坑（都已修，复现时会遇到）

| 现象 | 原因 | 处理 |
|---|---|---|
| 某语种一条都采不到 | 音频 URL 带统计跳转前缀（podtrac/mgln/pdst/prfx.byspotify），被当"死域名"整批跳过 | `multilang.real_host()` 按 `unwrap_audio_url()` 后的真实域名判定；`incremental_collect.py` 启动时把前缀域名从 `dead_hosts.json` 放行 |
| 英语/印尼语反复失败 | `traffic.omny.fm`、`anchor.fm` 在本网络不可达（实测 TCP 超时） | 自动记入死域名并跳过，靠其它源补；必要时改 `--max-probe` 扩大候选 |
| 台湾/印尼源全被过滤 | `m.cdn.firstory.me` 曾被误判死域名，后经实测恢复 | 从 `data/_feeds/dead_hosts.json` 删掉该域名即可重试 |
| 片段被识别成外语 | 播客里有英文片头/广告 | 转写阶段的 `ACCEPT_DETECTED` + 文本复核会标 `rejected`，不计入数据集 |

---

## 4. 步骤二：Whisper 转写 + 片级语种复核

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\AudioSpider
& "D:\Anaconda\envs\SDXX\python.exe" multilang_transcribe.py --device cuda
# 指定语种 / 重转已有文本
& "D:\Anaconda\envs\SDXX\python.exe" multilang_transcribe.py --langs eng pol --device cuda --overwrite
```

流程：`detect_language`（Whisper 音频语种检测）→ 强制目标语种 `generate` → `transcript_matches` 文本复核：

- 非拉丁文字（cmn/yue/jpn/kor/tha/ara/hin）：目标文字字符数 ≥8 且占比达标（`SCRIPT_CHECK`）；
- 拉丁文字（eng/vie/ind/msa/tgl/por/nld/pol）：`py3langid` 判定 + 母语功能词兜底（`MARKER_WORDS`）；
- 不通过则写 `rejected=true` + `rejected_reason`，**不计入数据集**；已有 `text` 的片段默认跳过。

两个环境坑：

1. **cuada 上 `Input type (float) and bias type (Half) should be the same`**：模型 fp16、输入 fp32。
   已修：`inputs.to(device=device, dtype=model.dtype)`。
2. **`py3langid` 缺失 → 拉丁语种被全量误剔**：`classify_text` 返回 `(None, 0.0)`，一次误删 100+ 条。
   修复：`& "D:\Anaconda\envs\SDXX\python.exe" -m pip install py3langid`。

---

## 5. 步骤三：构建 LID 数据集包

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" lid_build.py --out ..\data\lid_v2 --segment 5 --check
```

产出（`data/lid_v2/`）：

```
manifest.csv            # 25s 整段：utt_id,wav,rel_path,language,label_id,duration,split,podcast,feed_url,text
seg5s/manifest.csv      # 5s 子片段（同一 utt 的 5 条，split 继承）
seg5s/audio/{lang}/     # 切好的 5s wav（16k 单声道）
labels.json             # 15 类 label2id / id2label
dataset_info.json       # 各 split 数量、每语种分布、切分参数
README.md               # 数据集自身说明
utt/{kaldi,hf,nemo,speechbrain}/       # 25s 整段，4 套主流训练框架格式
seg5s/{kaldi,hf,nemo,speechbrain}/     # 5s 片段，同 4 套格式
```

`utt/kaldi/{train,val,test}/` 下是 `wav.scp` / `utt2lang` / `text`，`utt/hf`、`nemo`、`speechbrain` 为各自
数据清单格式，便于把这套自采数据接到其它框架。

划分：默认按语种分层随机（`--split-mode stratified`，train 85% / valid 15% / test 15%），
每个 25s 整段切 5 条 5s（`--segment 5`）。音频不复制，清单里存绝对路径。

当前规模：523 条 25s / 2611 条 5s。

---

## 6. 步骤四：让 fairseq 0.12 在 Python 3.14 上跑起来

fairseq 0.12 原生在 3.14 上直接崩。**不改 fairseq 源码**，全部用外部垫片 `fairseq_lid/fairseq_bootstrap.py`：

| # | 崩溃点 | 垫片做法 |
|---|---|---|
| 1 | `dataclass` 可变默认值误判（`__hash__ is None` 判定） | 包装 `dataclasses.dataclass` |
| 2 | `str \| None` 被 argparse 当 `type=` 调用 | 包装 **`argparse._ActionsContainer.add_argument`**（关键：打在 `ArgumentParser` 上对 `add_argument_group` 生成的 group 无效，这是最初一直卡住的真因） |
| 3 | 旧 checkpoint 里 `ast.literal_eval` 遇 `--log-format json` 抛错 | 让 `literal_eval` 失败即原样返回 |
| 4 | Cython `data_utils_fast` 未编译（Windows 无 `cl.exe`） | 新增纯 Python 版 `fairseq/data/data_utils_fast.py`（`batch_by_size_vec/batch_by_size_fn/batch_fixed_shapes_fast`） |
| 5 | `Dictionary.load(add_special_symbols=False)` 缺 pad/eos | 子类 `LidClassificationTask` 默认加载，词典 19 项（4 特殊 + 15 语种） |

用法：所有训练/评估脚本开头 `import fairseq_bootstrap`（已内置），无需手动设置。

注意：`audio_classification` + `wav2vec_classification` 在 fairseq 0.12 主线上**没有匹配的 criterion**
（`model` 需要 `get_losses`，`cross_entropy` 不接受"单标签+eos"），官方 `fairseq-hydra-train` 跑不通。
因此改为自写 driver（`train_lid.py`）：**数据管线、任务、模型、权重加载全部用 fairseq 本体**，
CE loss 与指标自己算。

---

## 7. 步骤五：转成 fairseq 数据格式

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq_lid
& "D:\Anaconda\envs\SDXX\python.exe" prepare_lid_data.py --lid-dir ..\data\lid_v2 --out-dir ..\data_lid_v2
```

产出 `data_lid_v2/`：

| 文件 | 内容 |
|---|---|
| `train.tsv / valid.tsv / test.tsv` | 首行 = 音频根目录绝对路径；之后每行 `相对路径 \t 采样点数` |
| `*.lid` | 与 tsv **行序一一对应**的语种标签 |
| `utt_test.tsv / utt_test.lid` | 25s 整段测试集 |
| `dict.lid.txt` | 15 类，顺序 = `labels.json` 的 label2id |
| `dataset_summary.json` | 各 split 条数、分钟数、每语种分布 |

字段坑：`AudioClassificationTask.load_dataset` 用 `task_cfg.get(...)`，所以 task cfg 必须是
`OmegaConf.structured()` 后的 `DictConfig`（`lid_common.build_task_cfg` 已处理）。

---

## 8. 步骤六：训练与评估

### 8.1 训练

```powershell
# 同源划分（推荐交付）
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data ..\data_lid_v2 --run-name w2v_base_lid15_v2 `
    --epochs 25 --batch-size 16

# 跨节目划分（多节目进 train）
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data data_lid_v2_multipod --run-name w2v_lid15_v2_multipod `
    --epochs 25 --batch-size 16
```

关键参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data` | `data_lid` | `prepare_lid_data.py` 的输出目录 |
| `--ckpt` | `checkpoints/wav2vec_small.pt` | 预训练权重 |
| `--epochs` / `--batch-size` | 40 / 8 | 实测 5s 片段 batch 16 在 8GB 显存上稳定，约 37 samples/s |
| `--lr-head` / `--lr-encoder` | 4e-4 / 4e-5 | 分类头 lr 是 encoder 的 10 倍 |
| `--freeze-encoder` | 0 | 只训分类头（跨节目实验用过） |
| `--freeze-feature-extractor` | 1 | 冻结 conv 特征提取器（默认冻结） |
| `--log-every` | 10 | 每 10 step 打一行日志 |

模型结构：`Wav2VecEncoder(wav2vec_small.pt)` + `MeanPooling(256)` + 线性头（15 类），94.6M 参数，conv 层冻结。
算 loss / 预测时 `label_logits` 只取 15 个语种维度（词典里 4 个特殊符号不参与）。

### 8.2 产出（每个 run 目录）

| 文件 | 说明 |
|---|---|
| `train.log` | 完整日志：环境/数据/模型配置、每 10 step 的 loss/acc/lr、每 epoch 汇总、最终评估 + 混淆矩阵 |
| `metrics.jsonl` | 每 epoch 一行 JSON，可直接画曲线 |
| `run_config.json` | 超参、环境版本、逐 epoch 历史、最终指标 |
| `eval_test.json` / `eval_utt_test.json` | acc、macro/weighted F1、每类 P/R/F1、混淆矩阵 |
| `train_curve.png` | train vs valid 的 loss / acc 曲线 |
| `ckpt_best.pt` / `ckpt_last.pt` | 按 valid acc 的最优 / 最后一个 epoch |

### 8.3 复评（任意 ckpt × 任意数据目录）

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" eval_ckpt.py --run runs/w2v_base_lid15_v2 `
    --data data_lid_v2_multipod --splits test,utt_test
# 指定权重
& "D:\Anaconda\envs\SDXX\python.exe" eval_ckpt.py --run runs/w2v_lid15_v2_multipod `
    --data data_lid_v2_multipod --splits test,utt_test --ckpt ckpt_last.pt
```

---

## 9. 步骤七：节目源不相交的划分（跨节目能力）

### 9.1 单节目进 train（暴露数据缺陷用）

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split.py --lid-dir ..\data\lid_v2 --out-dir data_lid_v2_podcast
```
规则：每语种片段最多的 1 档节目 → train；次多节目取 2 条 utt → valid；其余 → test，脚本硬校验 podcast 零交集。

### 9.2 多节目进 train（贴近上线，`make_grouped_split_multi.py`）

```powershell
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split_multi.py --lid-dir ..\data\lid_v2 `
    --out-dir data_lid_v2_multipod --ratio 0.6 --valid-per-lang 3
```
规则：每语种按片段数排序，前 `ceil(0.6N)` 档节目全进 train，再 1 档取 3 条 utt 做 valid，其余节目全做 test；
同样硬校验 podcast 零交集。产出：train 1868 / valid 225 / test 518 条 5s，utt_test 104 条。

---

## 10. 结果

### 10.1 同源划分（`data_lid_v2`，test 378 条 5s / 76 条 25s）

| run | 训练集 | best epoch | valid | test acc | test macro-F1 | utt_test acc |
|---|---|---|---|---|---|---|
| `w2v_base_lid15`（旧数据 186 条，仅对照） | 619 条 | 19 | 0.9416 | 0.9226 | 0.9206 | 0.9677 |
| `w2v_base_lid15_v2`（增量 523 条） | 1853 条 | 18 | 0.9289 | **0.8836**（ckpt_last） | 0.8857 | **0.8816** |

**两代的 0.92 与 0.88 不能直接比**：测试集从 155 条扩到 378 条、节目从 33 档扩到 120 档，难度本身变高。

### 10.2 跨节目（同一份 `data_lid_v2_multipod` 测试集，全部是训练没见过的节目）

| 模型权重 | test（5s, n=518） | utt_test（25s, n=104） |
|---|---|---|
| `w2v_base_lid15/ckpt_best.pt`（旧数据） | 0.2375 | 0.2692 |
| `w2v_base_lid15_v2/ckpt_best.pt`（见过这些节目，仅作音频/标签自检） | 0.9459 | 0.9423 |
| `w2v_lid15_v2_podcast_headonly/ckpt_best.pt`（单节目进 train） | 0.1289 | 0.1303 |
| `w2v_lid15_v2_multipod/ckpt_last.pt`（多节目进 train） | **0.5637** | **0.5865**（窗平均推理 0.7212） |

结论：
1. 旧模型 92% 是"节目识别"副产品，换节目掉到 0.24；
2. 每语种只训 1 档节目必崩（0.13），多节目进 train 后升到 0.56；
3. 跨节目能力仍远未到可用，继续提升只能继续补源（每语种 ≥10 档节目/≥20 位主播）或换多语种预训练 LID
   （`facebook/mms-lid-126` 零样本覆盖这 15 语种）。

### 10.3 选点提醒

`ckpt_best` 按 valid acc 选。跨节目 run 的 valid 只有 225 条、且只来自 1 档节目，选点噪声很大：
`w2v_lid15_v2_multipod` 的 `ckpt_best`（epoch 7）是 0.4266，而 `ckpt_last`（epoch 25）是 0.5637。
**跨节目场景请用 `ckpt_last`。**

---

## 11. 步骤八：推理（拿新音频判语种）

```powershell
cd E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\fairseq_lid

# 单文件
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --wav "..\data\cmn\audio\cmn_0003.wav" `
    --run runs/w2v_base_lid15_v2 --ckpt ckpt_last.pt

# 目录递归 / 清单 / 输出 csv
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --wav "D:\some\audios" --topk 3 --out pred.csv
& "D:\Anaconda\envs\SDXX\python.exe" infer_lid.py --list wavs.txt --run runs/w2v_lid15_v2_multipod `
    --ckpt ckpt_last.pt --out pred.csv
```

```
cmn_0003.wav -> cmn  (1.000,  25.0s, 21 窗/一致率 1.00) | cmn=1.000  yue=0.000  eng=0.000
```

- 任意格式（wav/mp3/m4a/flac…）自动经 ffmpeg 转 16k 单声道；
- 按 5s 窗、1s 跳切分后按窗平均 softmax，绕开 5s 输入上限且更稳；
- `window_agreement` = 与最终结论一致的窗占比，可当拒识阈值（<0.6 建议判 uncertain）。

选权重：近域音频用 `runs/w2v_base_lid15_v2/ckpt_last.pt`（实测 30 条 28 对）；
没见过的主播/节目用 `runs/w2v_lid15_v2_multipod/ckpt_last.pt`（104 条 75 对）。

---

## 12. 一键复现清单

```powershell
$PY = "D:\Anaconda\envs\SDXX\python.exe"
$ROOT = "E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code"

cd $ROOT\AudioSpider
& $PY multilang_collect.py collect --jobs 3                      # 3.2 首轮采集
& $PY incremental_collect.py --langs all --new-clips 24 --jobs 3  # 3.3 增量采集
& $PY multilang_transcribe.py --device cuda                       # 4   转写
& $PY lid_build.py --out ..\data\lid_v2 --segment 5 --check       # 5   数据集包

cd $ROOT\fairseq_lid
& $PY smoke_test.py                                              # 6   环境自检（20s）
& $PY prepare_lid_data.py --lid-dir ..\data\lid_v2 --out-dir ..\data_lid_v2   # 7
& $PY train_lid.py --data ..\data_lid_v2 --run-name w2v_base_lid15_v2 --epochs 25 --batch-size 16  # 8
& $PY make_grouped_split_multi.py --lid-dir ..\data\lid_v2 --out-dir data_lid_v2_multipod --ratio 0.6
& $PY train_lid.py --data data_lid_v2_multipod --run-name w2v_lid15_v2_multipod --epochs 25 --batch-size 16
& $PY infer_lid.py --wav "..\data\cmn\audio\cmn_0003.wav" --run runs/w2v_base_lid15_v2 --ckpt ckpt_last.pt
```

顺序有依赖：`collect → transcribe → lid_build → prepare → train → eval/infer`。
`transcribe` 必须在 `lid_build` 之前（`rejected` 片段会被排除在数据集之外）。

---

## 13. 排错速查

| 报错/现象 | 原因 | 处理 |
|---|---|---|
| `__hash__ is None` / `dataclass` 报错 | Py3.14 dataclass 判定 | 确认 `import fairseq_bootstrap` 生效（在 `lid_common` 之前） |
| argparse 收到 `str \| None` 当 type | `_ActionsContainer.add_argument` 未打上补丁 | 同上；必须打在 `_ActionsContainer` 而非 `ArgumentParser` |
| `No module named 'fairseq.data.data_utils_fast'` | Cython 未编译 | 使用仓库内纯 Python 版（已就位），不要重装 fairseq |
| `Dictionary.load` 缺 pad/eos | 未用 `LidClassificationTask` | 训练/评估统一走 `lid_common.build_task` |
| `task_cfg.get` 不存在 | task cfg 不是 DictConfig | `lid_common.build_task_cfg` 已 `OmegaConf.structured` |
| Whisper 全量转写失败、dtype 报错 | fp16 模型 + fp32 输入 | 已修为 `inputs.to(dtype=model.dtype)` |
| 拉丁语种被大量剔除 | 缺 `py3langid` | `pip install py3langid` |
| 某语种采集为 0 | 音频域名被误判/不可达 | 看 `data/_feeds/dead_hosts.json`，必要时删掉对应域名重试 |
| 训练显存不足 | batch 太大 | `--batch-size 8`（或 `--freeze-encoder 1`） |
| `eval_ckpt.py` 找不到 ckpt | `--run` 需带 `runs` 前缀（如 `runs/w2v_base_lid15_v2`） | 按 8.3 示例传参 |

---

## 14. 参考

- fairseq：`fairseq/`（0.12，本仓库内）
- wav2vec 2.0：Baevski et al., *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*, NeurIPS 2020
- Whisper：Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, 2022
- 模型侧细节（兼容层、实验设计、每类指标、混淆矩阵）：`fairseq_lid/README.md`
- 上游爬虫文档：<https://github.com/yinhao0214/AudioSpider>（独立仓库，本仓库不收录）
