# LID 语种识别 + FunASR 模型路由（README 片段）

一句话：**音频先进 LID 判语种，再按语种路由到对应的 FunASR 模型，输出「语种 + 置信度 + 文本 + 模型名 + 各阶段耗时」**。

---

## 1. 文件清单

| 文件 | 作用 |
| --- | --- |
| `ai-service/configs/lid_asr.json` | **唯一配置入口**：模型路径、15 语种映射、路由表、置信度阈值、兜底语种、音频约束 |
| `ai-service/app/config.py` | 读 JSON + 环境变量覆盖，产出不可变 dataclass；提供 `to_code1 / to_code3 / route_of` |
| `ai-service/app/audio_utils.py` | 统一预处理：单声道 + 抗混叠重采样到 16 kHz + 限长 + 静音校验（三个后端共用） |
| `ai-service/app/lid/recognizer.py` | LID 推理封装，返回 `(语言代码, 置信度, top5, 窗数, 窗间一致率)`；进程内单例 |
| `ai-service/app/asr_pool.py` | FunASR 模型池：按语种取模型、校验文件、**实例缓存**、语种提示注入 |
| `ai-service/app/pipeline/lid_asr.py` | 流水线编排 + 低置信度兜底 + 结构化结果（函数接口） |
| `ai-service/app/pipeline/__main__.py` | **命令行入口**：`python -m app.pipeline` |
| `ai-service/app/asr.py` | 改造：`LocalASR` 成为门面，`language="auto"` 走 LID；Whisper 保留为兜底后端 |
| `ai-service/app/asr_api.py` | 改造：`/ai/asr/transcribe` 的 `language=auto` 真正走 LID，响应追加 `lid_*` 字段 |
| `ai-service/tests/test_lid_asr_pipeline.py` | 12 个单测：双码映射、路由覆盖、三种兜底、人工语种跳过 LID、模型缓存 |
| `ai-service/requirements.txt` | 新增 `transformers`，并注明 torch/fairseq/FunASR 的安装方式 |

`asr/` 目录名与既有 `app/asr.py` 冲突，所以 FunASR 的路由与缓存放在 `app/asr_pool.py`。

---

## 2. 安装

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
Set-Location -LiteralPath "$proj\ai-service"

# 1) 计算引擎（按本机 CUDA 选 index-url）
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
# 2) 服务依赖
python -m pip install -r requirements.txt
```

不需要 `pip install fairseq` / `pip install funasr`：两者都从 `offical_code` 源码目录引导
（`fairseq_lid/fairseq_bootstrap.py` 与 `app/asr_pool.py` 负责把源码目录塞进 `sys.path`）。

必有的模型文件：

```text
Final_exam\offical_code\
├── data_lid_v2\dict.lid.txt                 # LID 标签词典（15 类顺序）
├── FunASR\funasr\__init__.py                # FunASR 源码
└── FunAudioLLM\Fun-ASR-MLT-Nano-2512\       # 模型目录，model.pt 约 1.9 GB
    ├── model.pt  config.yaml  configuration.json  multilingual.tiktoken
    └── Qwen3-0.6B\{config.json,tokenizer.json,...}
```

模型缺失时可以用官方 SDK 补下：

```powershell
python -c "from modelscope.hub.snapshot_download import snapshot_download as d; d('FunAudioLLM/Fun-ASR-MLT-Nano-2512', local_dir=r'<上面那个目录>')"
```

---

## 3. 运行

### 3.1 命令行

```powershell
Set-Location -LiteralPath "$proj\ai-service"

# 单文件，自动判语种
python -m app.pipeline ..\docs\demo-audio\zh-tracking.wav
# 多文件 + 详细日志
python -m app.pipeline ..\docs\demo-audio\en-damage.wav ..\docs\demo-audio\zh-status.wav --verbose
# 指定语种（跳过 LID），只输出 JSON
python -m app.pipeline ..\docs\demo-audio\en-damage.wav --language en --json-only
# 换一份配置
python -m app.pipeline a.wav --config .\configs\lid_asr.json
```

不带文件名时默认转写 `docs\demo-audio` 里的中英两段示例。

### 3.2 函数接口

```python
from app.pipeline import get_pipeline

pipe = get_pipeline()                      # 进程级单例，模型只加载一次
result = pipe.transcribe("voice.wav")      # 或 transcribe_samples(samples, rate)
print(result.language, result.confidence, result.text, result.asr_model)
print(result.as_dict())                    # 可直接 json.dumps
```

### 3.3 HTTP

`POST /ai/asr/transcribe`（`file` + `language=auto`）现在会先跑 LID。响应在原有字段之外追加：

```json
{
  "text": "请问我在哪里可以查看订单的物流进度？",
  "language_hint": "auto",
  "model": "Fun-ASR-MLT-Nano-2512",
  "device": "cuda",
  "lid_language": "cmn", "lid_language_code": "zh", "lid_language_name": "中文",
  "lid_confidence": 0.9999, "lid_windows": 2, "lid_window_agreement": 1.0,
  "lid_topk": [{"language": "cmn", "probability": 0.9999}],
  "asr_backend": "funasr", "fallback_applied": false, "fallback_reason": null,
  "total_ms": 507.3
}
```

`language_hint` 仍回传**你选的值**；LID 的结论只看 `lid_*`。显式传 `zh/en/ja/...` 时跳过 LID，`lid_*` 为空。

---

## 4. 新增 / 修改语种映射

只改 `ai-service/configs/lid_asr.json` 三处，**不用动代码**：

1. `languages` 里加一条：`"xyz": {"code1": "..", "name": "..", "funasr_prompt": "..", "whisper_name": ".."}`
2. `asr.funasr.routes` 里加 `"xyz": "<模型 key>"`（指向 `asr.funasr.models` 里的某个模型）
3. 若用新模型，在 `asr.funasr.models` 里加一个条目（`path / required_files / languages`）

LID 新增语种还需要重训分类头并更新 `dict.lid.txt`，配置里的 `languages` 随之扩展即可。

临时改值不必改文件，用环境变量覆盖（优先级高于 JSON）：

| 环境变量 | 覆盖项 |
| --- | --- |
| `LID_ASR_CONFIG` | 配置文件路径 |
| `ASR_BACKEND` / `ASR_FALLBACK_BACKEND` / `ASR_DEVICE` | 主后端 / 兜底后端 / 设备 |
| `LID_CHECKPOINT` / `LID_WAV2VEC_CHECKPOINT` / `LID_DATA_DIR` | LID 权重与词典目录 |
| `LID_CONFIDENCE_THRESHOLD` / `LID_MIN_MARGIN` / `LID_MIN_WINDOW_AGREEMENT` | 兜底阈值 |
| `LID_FALLBACK_LANGUAGE` / `LID_ENABLED` | 兜底语种 / 开关 |
| `FUNASR_MODEL_PATH` | 默认 FunASR 模型目录 |
| `WHISPER_MODEL_PATH` / `WHISPER_MODEL_NAME` | Whisper 兜底权重 |

---

## 5. 兜底与异常

| 场景 | 行为 |
| --- | --- |
| `confidence < 0.6` | WARNING，回退 `cmn(zh)`，`fallback_applied=true`，`fallback_reason` 写原因 |
| 第一名只领先第二名 `< 0.15` | 同上（避免「勉强选一个」） |
| 窗间一致率 `< 0.5` | 同上（音频里语种混杂） |
| 路由模型缺文件 / 推理报错 | 若 `asr.fallback_backend=whisper` 则降级并 WARNING；否则抛错 |
| 某语种不在模型的 `languages` 里 | 不传语种提示，交给模型自动判别，并记 WARNING |
| 音频为空 / 静音 / 超 30 秒 / 格式不支持 | 读取阶段即报错（API 返回 422，识别失败返回 503） |

---

## 6. 已知限制（重要）

- **LID 精度受域影响很大**：`fairseq_lid/README.md` 已记录，同节目源测试 92%，换成未见节目源会大幅下跌。
  实测 15 语种播客片段基本正确，但 FunASR 自带的 `ja.mp3` 被判成 `yue(0.73)`、`ko.mp3` 判成 `cmn(0.86)`。
  也就是说 **LID 会偶尔判错，而 ASR 仍可能识别正确**（Fun-ASR 有很强的自动语种能力）。
  生产环境建议：先看 `lid_confidence`，低于阈值就走兜底或让用户手选语种。
- **没有「每语种一个专用 FunASR 模型」**：本地只有一个 31 语种的多语种模型 `Fun-ASR-MLT-Nano-2512`，
  所以路由表 15 个语种**全部指向它**，靠 `language` 提示区分（官方 prompt 模板 `语音转写成{language}`）。
  这是当前唯一可行且效果可接受的方案；换成 paraformer-zh / SenseVoiceSmall 等专用模型时，
  只需在配置里新增模型条目并改 `routes`，代码不用动。
- **只有离线整段识别**（≤30 秒），流式未实现。
- 首次调用慢：LID + FunASR 权重合计约 2.3 GB，冷启动 30～40 秒；之后单次 0.5～1.2 秒。

---

## 7. 验收记录（本机实测，RTX 4060 Laptop / CUDA）

| 音频 | LID | 置信度 | 识别文本 | 耗时 |
| --- | --- | --- | --- | --- |
| `zh-tracking.wav` | `cmn` → `zh` | 0.9999 | 请问我在哪里可以查看订单的物流进度？ | 507 ms（首轮含加载 32 s） |
| `en-damage.wav` | `eng` → `en` | 1.0000 | How do I request a refund for a damaged item? | 553 ms |
| `zh.mp3` | `cmn` → `zh` | 0.9999 | 菜飯時間早上九點至下午五點。 | 37.6 s（含加载） |
| `en.mp3` | `eng` → `en` | 1.0000 | The tribal chieftain called for the boy… | 978 ms |
| `yue.mp3` | `yue` → `yue` | 0.9997 | 呢幾個字都表逹唔到我想講嘅意思 | 666 ms |
| `ja.mp3` | ❌ `yue`（模型误判） | 0.7288 | うちの中学は弁当制で…（文本正确） | 1.2 s |
| `ko.mp3` | ❌ `cmn`（模型误判） | 0.8648 | 조금만 생각을 하면서 살면 훨씬 편할 거야.（文本正确） | 0.9 s |

- 模型复用：上表第 2 行起 `load_ms=0`，说明权重只加载一次。
- 单测：`python -m unittest discover -s tests -p "test_*.py"` → 51 passed。

**低置信度兜底的真实触发**（把 `zh-tracking.wav` 与 `en-damage.wav` 每 2 秒交替拼成 9.2 秒混剪 `mixed_alt_zh_en.wav`）：

```text
WARNING app.pipeline.lid_asr: LID 结果不可信（置信度 0.594 < 阈值 0.600，识别为 cmn），已回退到兜底语种 cmn
[交替混剪] cmn/zh conf=0.5935 agree=0.667 windows=6 fallback=True reason=置信度 0.594 < 阈值 0.600
    model=Fun-ASR-MLT-Nano-2512 lid=12113.8ms asr=23687.0ms   text=请问我在哪里？
```

说明两个要点：① 兜底是**按置信度/领先裕度/窗间一致率三项分别判定**的，混剪音频切出 6 个窗后 `agree=0.667`、`conf=0.5935` 同时压线，触发回退并打 WARNING；② 若音频短于一个窗（5 秒以内），只会有 1 个窗、`agree=1.0`，此时不会因为"混剪"而兜底——这是窗口机制的固有行为，不是缺陷。

