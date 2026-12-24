# 多语言智能语音客服系统 · 项目总览

> 本文件是**总览型 README**：项目说明、复现流程、模型训练、推理代码、训练日志位置、启动程序位置各一节，按「我要做什么」查表即可。
> 原有 [README.md](README.md) 是面向零基础使用者的安装/排错手册，内容仍然有效，两者互补；更细的流水线说明见 [docs/lid-asr-pipeline.md](docs/lid-asr-pipeline.md)，LID 训练实验全记录见 [fairseq_lid/README.md](fairseq_lid/README.md)。

| 文档 | 讲什么 | 什么时候看 |
| --- | --- | --- |
| **README-项目总览.md（本文件）** | 全景：说明 / 复现 / 训练 / 推理 / 日志 / 启动 | 第一次接手、答辩、交付评审 |
| [README.md](README.md) | 五个软件逐个安装、逐步验证、报错对照表 | 换一台新电脑从零装 |
| [docs/lid-asr-pipeline.md](docs/lid-asr-pipeline.md) | LID + FunASR 路由的文件清单、配置项、兜底规则、实测记录 | 改语种映射、调阈值 |
| [fairseq_lid/README.md](fairseq_lid/README.md) | 四组 LID 训练实验、混淆矩阵、跨节目源结论 | 讲模型为什么这么选 |
| [data/README.md](data/README.md) · [AudioSpider](https://github.com/yinhao0214/AudioSpider) | 数据集结构、采集链路（AudioSpider 是独立仓库，本仓库不收录） | 换数据、补语种 |

---

## 1. 项目说明

### 1.1 一句话

对着网页说一句话（中/英/日/粤…共 15 语种），系统**先做语种识别（LID），再按语种路由到对应的 FunASR 模型**转成文字，你核对后发送，本地大模型用你选的语言给出客服答复，对话存进本机数据库。除首次下载依赖和模型外，识别与生成都不联网。

### 1.2 五个本机服务

| 部件 | 端口 | 职责 | 谁启动它 |
| --- | --- | --- | --- |
| MySQL 8 | 3306 | 会话与聊天消息 | Windows 服务 `MySQL80` |
| Ollama | 11434 | 跑 `qwen3:4b` 生成回复 | 系统托盘常驻进程 |
| **FastAPI（Python）** | 8000 | **LID 语种识别 → FunASR 路由转写**；意图识别、业务指引检索、调 Ollama | 启动器 / 终端 A |
| Spring Boot（Java 21） | 8080 | 给网页提供 `/api`，读写数据库，转发给 Python | 启动器 / 终端 B |
| Vue 前端 | 5173 | 网页工作台（录音、上传、聊天） | 启动器 / 终端 C |

### 1.3 端到端数据流

```text
浏览器录音/上传
   ↓  Spring Boot(8080)  /api/asr/transcribe
FastAPI(8000)  /ai/asr/transcribe   language=auto
   ↓
统一预处理：单声道 + 抗混叠重采样到 16 kHz + ≤30s + 静音校验
   ↓
LID 语种识别（自训 wav2vec2，15 类，5s 窗 / 1s 跳，窗平均）
   ↓ (语言码, 置信度, top5, 窗数, 窗间一致率)
语种映射  内部 ISO-639-3 → 对外双码(zh/en/ja…) → FunASR 语种提示（集中配置）
   ↓ 低置信度 / 领先不足 / 窗间打架 → 回退兜底语种(默认中文) 并打 WARNING
FunASR 模型路由（模型池按语种取模型，实例缓存复用）
   ↓
Fun-ASR-MLT-Nano-2512 识别 → 文本 + 模型名 + 各阶段耗时
   ↓
文字回填输入框 → 你核对后发送 → 意图识别 + 业务指引 → Ollama 流式回复 → MySQL(3306)
```

### 1.4 能做什么 / 不能做什么

能做到：

- 15 语种闭集语种识别（cmn/eng/yue/jpn/kor/vie/ind/tha/msa/tgl/ara/hin/por/nld/pol），输出置信度与 top5。
- 按语种路由到对应 ASR 模型；某一语种没有专用模型时走默认路由（当前 `mlt-nano` 覆盖全部 15 类）。
- 低置信度自动兜底 + 告警日志；模型实例复用，单次调用耗时可观测。
- 七类意图识别、多语业务指引检索、覆盖 LID 15 类的界面语种与流式回复（词条与提示模板按 8 语维护，其余回退英文）。

做不到（避免误判为故障）：

- 没有语音播报，回复只有文字。
- 业务指引是演示文案，**不能查真实订单**，也不能改订单。
- 每次录音/上传 **≤30 秒、≤10 MiB**，格式限 WAV/MP3（接口层另有 FLAC/OGG 白名单）。
- **只支持离线整段识别，没有流式识别**；流式回复是文本层的能力，与 ASR 无关。
- 没有登录和权限，只适合本机使用，别录真实姓名、订单号、密码、验证码。

### 1.5 技术栈（本机实测版本）

| 层 | 组件 | 版本 |
| --- | --- | --- |
| 语音识别 | FunASR 源码 `offical_code\FunASR` | 1.4.30 |
| 语音识别 | Fun-ASR-MLT-Nano-2512（31 语种） | `model.pt` ≈1.9 GB |
| 语种识别 | fairseq 源码 `offical_code\fairseq` + `wav2vec_small.pt` | fairseq 0.12，94.6M 参数 |
| 语种识别 | 自训权重 `models\w2v_base_lid15_v2\ckpt_best.pt` | epoch 18，valid acc 0.9289 |
| 兜底 ASR | whisper-large-v3-turbo | 1.51 GB |
| Python | conda 环境 `SDXX` | 3.14.0 / torch 2.15.0+cu134 / CUDA 13.4（RTX 4060 Laptop 8 GB） |
| 回复模型 | Ollama + qwen3:4b | 2.5 GB |
| 后端 | Spring Boot 4.2.0 / JDK 21 / MySQL 8 | 8080 |
| 前端 | Vue 3.5 + Vite 8 + Element Plus + Pinia | 5173 |

---

## 2. 目录结构与关键位置速查

```text
MultiLanguageCustomerService\
├── 启动客服.cmd / 退出客服.cmd          # ★ 启动/停止入口（双击即可）
├── scripts\Start-Services.ps1           # ★ 启动脚本本体（五服务编排）
├── scripts\Stop-Services.ps1            #   停止脚本（按端口核对身份后停）
├── README.md                            # 新手安装手册（原文档）
├── README-项目总览.md                    # 本文件
├── ai-service\                          # Python 服务（FastAPI, 8000）
│   ├── configs\lid_asr.json             # ★ LID+ASR 唯一配置（路径/映射/阈值/兜底）
│   ├── app\
│   │   ├── main.py                      # 健康检查、/ai/chat、/ai/chat/stream
│   │   ├── asr.py                       # ★ LocalASR 门面；language=auto 走 LID；也可命令行单独跑
│   │   ├── asr_api.py                   # ★ /ai/asr/transcribe（上传转写）
│   │   ├── asr_pool.py                  # ★ FunASR 模型池（路由 + 实例缓存）
│   │   ├── lid\recognizer.py            # ★ LID 推理封装（进程内单例）
│   │   ├── pipeline\lid_asr.py          # ★ 流水线编排 + 兜底 + 结构化结果
│   │   ├── pipeline\__main__.py         # ★ 命令行入口 python -m app.pipeline
│   │   ├── audio_utils.py               #   统一预处理（单声道/重采样/限长/静音）
│   │   ├── intent.py / knowledge.py      #   意图规则 / 业务指引（8 语词条，15 语回退英文）
│   │   └── config.py                    #   配置加载（JSON + 环境变量覆盖）
│   ├── tests\                           # 单元测试（unittest，51 个）
│   └── requirements.txt
├── fairseq_lid\                         # ★ LID 训练与推理代码 + 训练产物
│   ├── train_lid.py                     # ★ 训练入口
│   ├── eval_ckpt.py                     #   任意 ckpt × 任意数据目录复评
│   ├── infer_lid.py                     #   原始 LID 推理脚本（15 类）
│   ├── lid_common.py                    #   任务/模型/数据/指标公共实现
│   ├── fairseq_bootstrap.py             #   Python 3.14 × fairseq 0.12 兼容垫片
│   ├── prepare_lid_data.py / augment_lid_data.py / make_grouped_split*.py
│   ├── checkpoints\wav2vec_small.pt      #   wav2vec2 预训练权重（906 MB）
│   ├── data_lid\ data_lid_aug\ data_lid_podcast\ data_lid_v2_multipod\ …  # fairseq 格式划分
│   └── runs\                            # ★ 训练产物与日志（见第 6 节）
├── models\w2v_base_lid15_v2\            # ★ 交付的 LID 权重 + 它的完整训练日志
├── data\                                # 数据集原件（15 语种音频、清单、统计）
├── AudioSpider\                         # 采集与数据构建（RSS 发现/下载/切分/转写/LID 打包）；独立仓库 yinhao0214/AudioSpider，本仓库不收录
├── backend\customer-service-backend\    # Java 服务（8080，mvnw 免装 Maven）
├── frontend\                            # 网页（5173）
├── database\init.sql                    # 只建库，表由 JPA 生成
├── docs\                                # demo-audio 演示音频、records 联调记录、lid-asr-pipeline.md、document 报告（docx 不入库）
└── collection\                          # 自采语音登记模板与说明
```

项目**外部**但运行时必需（必须与 `Projects` 同级）：

```text
Final_exam\offical_code\
├── fairseq\                             # fairseq 0.12 源码（fairseq_bootstrap.py 里硬编码该路径）
├── FunASR\                              # FunASR 源码 1.4.30
├── FunAudioLLM\Fun-ASR-MLT-Nano-2512\   # FunASR 语音模型（model.pt 1.88 GB）
└── data_lid_v2\                         # fairseq 格式的 LID 训练清单（tsv/lid/dict）
```

> `offical_code` 这个拼写错误是**故意的**：代码按这个名字找目录，改名必须同步改代码。

---

## 3. 复现流程（从零到跑通）

### 3.1 前置条件

- Windows 10/11 64 位；内存 ≥16 GB；空闲磁盘 ≥15 GB（模型约 5 GB，Python/Node/Maven 依赖约 6 GB）。
- 有 NVIDIA 显卡可装 CUDA 版 torch（快 10 倍以上）；纯 CPU 也能跑，首次加载与推理明显慢。
- 需要安装：JDK 21、MySQL 8、Miniconda、Node.js 22 LTS、Ollama（逐个安装与验证命令见 [README.md 第 2 章](README.md)）。

### 3.2 摆放目录（这一步错，后面全错）

1. 项目放在 `...\Final_exam\Projects\MultiLanguageCustomerService`；
2. `offical_code` 必须放在 `...\Final_exam\` 下，**与 `Projects` 同级**。

原因：`ai-service\app\asr.py` 用 `Path(__file__).resolve().parents[4] / "offical_code"` 定位语音资源（从 `asr.py` 上退 4 层）。自检：

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
Test-Path -LiteralPath (Join-Path (Split-Path -Parent (Split-Path -Parent $proj)) 'offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512\model.pt')  # 期望 True
Test-Path -LiteralPath "$proj\fairseq_lid\checkpoints\wav2vec_small.pt"   # 期望 True
Test-Path -LiteralPath "$proj\models\w2v_base_lid15_v2\ckpt_best.pt"      # 期望 True
```

### 3.3 Python 环境与依赖

```powershell
conda create -n SDXX python=3.14 -y
conda activate SDXX
python -m pip install -U pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126   # CPU 机器换成 /cpu
Set-Location -LiteralPath "$proj\ai-service"
python -m pip install -r requirements.txt
```

**不需要** `pip install fairseq` / `pip install funasr`：两者都从 `offical_code` 源码引导（`fairseq_lid\fairseq_bootstrap.py`、`app\asr_pool.py` 负责把源码目录塞进 `sys.path`）。`omegaconf` 由 fairseq 带入，`py3langid` 仅数据采集侧需要。

### 3.4 权重四件套

| 权重 | 位置 | 用途 | 缺失后果 |
| --- | --- | --- | --- |
| LID 自训权重 | `models\w2v_base_lid15_v2\ckpt_best.pt`（360 MB） | 语种识别 | `language=auto` 直接报错 |
| wav2vec2 预训练 | `fairseq_lid\checkpoints\wav2vec_small.pt`（906 MB） | 构造 LID 模型骨架（**必须显式指定**） | LID 加载失败 |
| FunASR MLT 模型 | `offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512\`（`model.pt` 1.88 GB） | 主 ASR 后端 | 自动降级到 Whisper 并记录原因 |
| Whisper 权重 | `C:\Users\<你>\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo` | 兜底 ASR | 兜底也失败，接口返回 503 |

补 FunASR 权重（`model.pt` 是 1.88 GB，下载中断会留下只有 100 多 MB 的 `.incomplete`，`torch.load` 会报 `failed finding central directory`）：

```powershell
python -c "from modelscope.hub.snapshot_download import snapshot_download as d; d('FunAudioLLM/Fun-ASR-MLT-Nano-2512', local_dir=r'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512')"
```

Whisper：

```powershell
$env:HF_ENDPOINT = 'https://hf-mirror.com'   # 国内网络必要时
hf download openai/whisper-large-v3-turbo
```

### 3.5 数据库与前端依赖

```powershell
Get-Service MySQL80                                          # 需 Running
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -u root -p --execute="source database/init.sql"
# 首次建表：让 JPA 生成表，跑一次后 Ctrl+C
Set-Location -LiteralPath "$proj\backend\customer-service-backend"
$env:SPRING_JPA_HIBERNATE_DDL_AUTO = 'update'; .\mvnw.cmd spring-boot:run

Set-Location -LiteralPath "$proj\frontend"; npm.cmd ci
```

数据库账号密码改 [application.yml](backend/customer-service-backend/src/main/resources/application.yml) 的 `spring.datasource.username/password`。

### 3.6 启动

双击 **[启动客服.cmd](启动客服.cmd)**，等五个 `就绪` 出现，浏览器自动打开 <http://127.0.0.1:5173/>。细节与参数见第 7 节。

### 3.7 验收（四条，逐条过）

```powershell
# ① 服务健康
Invoke-RestMethod 'http://127.0.0.1:8000/ai/health'
Invoke-RestMethod 'http://127.0.0.1:8080/api/system/health'

# ② LID + FunASR 流水线（在 ai-service 目录，自动判语种）
Set-Location -LiteralPath "$proj\ai-service"
python -m app.pipeline ..\docs\demo-audio\zh-tracking.wav
python -m app.pipeline ..\docs\demo-audio\en-damage.wav --verbose

# ③ 走 HTTP 接口（服务已启动）
curl.exe -sS -F "file=@..\docs\demo-audio\zh-tracking.wav" -F "language=auto" "http://127.0.0.1:8000/ai/asr/transcribe"

# ④ 单元测试（51 个）
python -m unittest discover -s tests -p "test_*.py"
```

期望：`zh-tracking.wav` → `cmn/zh conf≈0.9999`，文本「请问我在哪里可以查看订单的物流进度？」；`en-damage.wav` → `eng/en conf=1.0`。首次调用会加载约 2.3 GB 权重（30～40 s），之后单次 0.5～1.2 s。

### 3.8 复现三个必踩的坑（已在新代码里规避）

1. **ckpt 内的路径全部失效**：`ckpt_best.pt` 里存的 `args.ckpt` 指向 `offical_code\fairseq_lid\checkpoints\wav2vec_small.pt`、`args.data` 指向 `../data_lid_v2`（相对 cwd）。`app\lid\recognizer.py` 在加载时用配置里的 `wav2vec_checkpoint` / `data_dir` **覆盖**这两项，所以流水线能跑；而 `fairseq_lid\infer_lid.py` 仍直接读 ckpt 内的 `args`，**单独跑会报路径不存在**（见 5.2 替代做法）。
2. **fairseq tsv 首行是绝对音频根目录**：现在 `offical_code\data_lid_v2\train.tsv` 首行还写着 `.../offical_code/data/lid_v2/seg5s/audio`，而音频已随数据集迁到项目内 `data\lid_v2`。**重训前必须重跑 `prepare_lid_data.py` 重新生成**（见 4.3）。
3. **LID 精度依赖重采样质量**：早期用 `np.interp` 直接降采样（无抗混叠），同一个韩语音频判定从 `ara 0.64` 变成 `cmn 0.86`。现在全线改用 `audio_utils.resample`（torchaudio 多相滤波，缺失才退回线性插值）。

---

## 4. 模型训练（LID 语种识别）

> 训练实验的完整记录（四组对比、混淆矩阵、为什么跨节目源会崩）在 [fairseq_lid/README.md](fairseq_lid/README.md)。本节只讲「怎么重跑出当前交付的这份权重」。

### 4.1 数据链路（五步）

| 步 | 脚本 | 输入 → 输出 |
| --- | --- | --- |
| ① 采集 | `AudioSpider\multilang_collect.py` / `incremental_collect.py` | RSS 播客 → `data\{lang}\audio\*.wav`（16 kHz 单声道）+ `manifest.jsonl` |
| ② 转写复核 | `AudioSpider\multilang_transcribe.py` | 片段 → 文本（Whisper），片级语种复核，剔除非目标语种 |
| ③ 打包 LID 数据集 | `AudioSpider\lid_build.py --out ..\data\lid_v2 --segment 5` | → `data\lid_v2\`（`labels.json`、`manifest.csv`、`seg5s\{audio,kaldi,hf,nemo,speechbrain}`、`utt\`） |
| ④ 转 fairseq 格式 | `fairseq_lid\prepare_lid_data.py` | → `data_lid_v2\`（`train/valid/test/utt_test.tsv + .lid`、`dict.lid.txt`、`dataset_summary.json`） |
| ⑤ 训练 | `fairseq_lid\train_lid.py` | → `runs\{run-name}\`（权重 + 日志 + 指标） |

数据集规模（`data\lid_v2\dataset_info.json` 实测）：

| 项 | 数值 |
| --- | --- |
| 25s 整段 | 523 条 / 217.5 分钟 / 15 语种 / 120 档播客 |
| 5s 片段 | 2611 条 |
| 划分（片段） | train 1853 / valid 380 / test 378；utt_test 76 |
| 每语种片段 | 21～48 条（tgl 最少 21，cmn 最多 48） |

标签词典顺序（即分类头输出顺序）：`cmn eng yue jpn kor vie ind tha msa tgl ara hin por nld pol`。

### 4.2 训练环境与兼容层

环境：conda `SDXX`（Python 3.14.0 / torch 2.15.0+cu134 / RTX 4060 Laptop 8 GB），fairseq 0.12 **源码**在 `offical_code\fairseq`，不装 pip 包。

fairseq 0.12 原生跑不了 Python 3.14，`fairseq_lid\fairseq_bootstrap.py` 用四个外部垫片解决（不改 fairseq 源码）：

| # | 报错 | 垫片做法 |
| --- | --- | --- |
| 1 | `mutable default <class 'CommonConfig'>` | 包装 `dataclasses.dataclass`，类创建后补 `__hash__` |
| 2 | `str \| None is not callable` | 包装 `argparse._ActionsContainer.add_argument`，取唯一非 None 类型（必须打在内建类上） |
| 3 | `malformed node or string ... Name(id='json')` | `ast.literal_eval` 失败时原样返回 |
| 4 | `ImportError: data_utils_fast` | 补纯 Python 版 `fairseq/data/data_utils_fast.py` |

另有第 5 个业务侧修正：标签词典改用带 specials 的方式加载（`len(dict)=19`，标签 id = 4 + label2id），算 loss/预测只取 15 个语种维度，等价于 15 分类头。

### 4.3 训练命令（复现当前交付权重）

当前交付的 `models\w2v_base_lid15_v2\ckpt_best.pt` 对应 run `w2v_base_lid15_v2`：25 epoch、batch 16、同源分层划分、best = epoch 18。

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
Set-Location -LiteralPath "$proj\fairseq_lid"

# ① 重新生成 fairseq 格式清单（音频根目录会按当前实际位置写入 tsv 首行，必须先跑）
& "D:\Anaconda\envs\SDXX\python.exe" prepare_lid_data.py --lid-dir ..\data\lid_v2 --out-dir .\data_lid_v2

# ② 训练（约 23 分钟 / 25 epoch，单卡 8 GB 足够）
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_v2 --run-name w2v_base_lid15_v2 --epochs 25 --batch-size 16
```

产物落在 `fairseq_lid\runs\w2v_base_lid15_v2\`。**注意**：`--run-name` 与已有 run 同名会写进同一个目录，想保留旧结果就换个名字（如 `w2v_base_lid15_v2_retry`），并把新权重路径写进 `ai-service\configs\lid_asr.json` 的 `lid.checkpoint`。

其余三组实验（用于对比论证，不是交付权重）：

```powershell
# 实验二：25s 整段滑窗扩增训练集（619 → 1979 条）
& "D:\Anaconda\envs\SDXX\python.exe" augment_lid_data.py
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_aug --run-name w2v_base_lid15_aug --epochs 20 --lr-head 5e-4 --dropout 0.2

# 实验三：节目源不相交划分（验证「模型在认节目而不是认语言」）
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split.py --lid-dir ..\data\lid_v2 --out-dir data_lid_v2_podcast
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_v2_podcast --run-name w2v_lid15_v2_podcast --epochs 15 --freeze-encoder 1

# 实验四：多节目进 train、未见节目做 test（更贴近上线）
& "D:\Anaconda\envs\SDXX\python.exe" make_grouped_split_multi.py --lid-dir ..\data\lid_v2 --out-dir data_lid_v2_multipod --ratio 0.6 --valid-per-lang 3
& "D:\Anaconda\envs\SDXX\python.exe" train_lid.py --data .\data_lid_v2_multipod --run-name w2v_lid15_v2_multipod --epochs 25
```

### 4.4 模型与超参（`run_config.json` 实测值）

| 项 | 值 |
| --- | --- |
| 任务 / 模型 | `audio_classification` / `wav2vec_classification`：`Wav2VecEncoder(wav2vec_small.pt)` + `MeanPoolingFast(latent=256)` + 线性头 |
| 参数量 | 94.6M（conv feature extractor 冻结：`freeze_feature_extractor=1`） |
| 输入 | 5 s @16 kHz = 80000 采样点 → 约 249 帧 encoder 输出，时间维平均池化 |
| 损失 | CrossEntropy（15 类） |
| 优化器 | AdamW，head lr 1e-3 / encoder lr 1e-4，weight_decay 0.01，warmup 10% + cosine，clip 1.0 |
| batch / epoch | 16（按 80000×16 tokens 组批）/ 25 轮、约 2900 step |
| dropout | 0.1（encoder attention & 残差） |
| 选点 | 每轮在 valid 上评估，保存 acc 最高的 `ckpt_best.pt`，同时保留 `ckpt_last.pt` |
| 随机种子 | 42 |

### 4.5 结果（实测，可复现）

| run | 训练数据 | best epoch | valid acc | test acc | test macro-F1 | utt_test（25s） |
| --- | --- | --- | --- | --- | --- | --- |
| `w2v_base_lid15_v2`（**交付**，同源划分） | 1853 条 | 18 | 0.9289 | 0.8810 | 0.8832 | 0.8816 |
| `w2v_lid15_v2_multipod`（未见节目，`ckpt_last`） | 1868 条 | 25 | 0.4889 | 0.5637 | — | 0.5865 |
| `w2v_base_lid15`（旧基线，33 档播客） | 619 条 | 19 | 0.9416 | 0.9226 | 0.9206 | 0.9677 |

必须一起讲的三句话，否则数字会被误读：

1. **同源指标（88%～92%）不等于可用精度**：train/test 来自同一批播客，改成节目源不相交后同架构模型掉到 11%～13%（15 类随机猜是 6.7%）。模型学到的最强特征是录音设备、房间混响、主播音色这类**与语言无关的域特征**。
2. **补数据方向对但还不够**：每语种节目从 2～3 档补到 4～11 档后，跨节目 acc 从 0.1134 升到 0.5637（5 s）/0.5865（25 s）。
3. **两代的 0.92 与 0.88 不能直接比**：v2 的测试集从 155 条扩到 378 条、覆盖更多节目，难度本就更高。交付选 v2 是因为它覆盖 120 档播客、泛化面更宽。

### 4.6 复评与自检

```powershell
Set-Location -LiteralPath "$proj\fairseq_lid"
# 20 秒自检：任务/数据集/模型/前向是否通
& "D:\Anaconda\envs\SDXX\python.exe" smoke_test.py
# 任意 ckpt × 任意数据目录 × 任意 split 复评
& "D:\Anaconda\envs\SDXX\python.exe" eval_ckpt.py --run runs\w2v_lid15_v2_multipod --ckpt ckpt_last.pt --data data_lid_v2_multipod --splits valid,test,utt_test
& "D:\Anaconda\envs\SDXX\python.exe" eval_ckpt.py --run ..\models\w2v_base_lid15_v2 --data data_lid_v2 --splits test,utt_test
```

---

## 5. 推理代码

### 5.1 四层结构（看图选入口）

| 层 | 文件 | 职责 | 什么时候用 |
| --- | --- | --- | --- |
| ① 原始推理 | `fairseq_lid\infer_lid.py` | 15 类 LID，窗切分 + 窗平均 + top5 + 窗间一致率 | 读源码/讲算法；直接跑需按 5.2 先修 ckpt 内路径 |
| ② 服务封装 | `ai-service\app\lid\recognizer.py` | 加上「覆盖 ckpt 内失效路径」、进程内单例、加锁、音频解码兜底 | 代码里调 LID |
| ③ 模型池 | `ai-service\app\asr_pool.py` | FunASR 模型按 `(路径, 设备)` 缓存，校验必需文件，注入语种提示 | 只管 ASR 侧 |
| ④ 流水线与接口 | `pipeline\lid_asr.py`、`__main__.py`、`asr.py`、`asr_api.py` | 预处理 → LID → 映射 → 路由 → 识别 → 兜底 → 结构化输出 | 端到端 / 命令行 / HTTP |

### 5.2 命令行

```powershell
Set-Location -LiteralPath "$proj\ai-service"

# 端到端（自动判语种）——推荐入口
python -m app.pipeline ..\docs\demo-audio\zh-tracking.wav
python -m app.pipeline ..\docs\demo-audio\en-damage.wav --verbose      # 带详细日志
python -m app.pipeline a.wav --language en --json-only                  # 指定语种、跳过 LID、只出 JSON
python -m app.pipeline a.wav --config .\configs\lid_asr.json            # 换配置

# 只看识别（不判语种，Whisper/FunASR 按 ASR_BACKEND 决定）
python -m app.asr --language zh --device cpu ..\docs\demo-audio\zh-tracking.wav
# 示例音频在 FunASR 模型目录里（offical_code\example 已不存在，**不带文件名会直接报错**）
python -m app.asr --language ja "..\..\offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512\example\ja.mp3"
```

> **`fairseq_lid\infer_lid.py` 目前不能直接运行**：它把 ckpt 里存的 `args.data` / `args.ckpt` 当真实路径用，而全部 ckpt（含交付的 `models\w2v_base_lid15_v2\ckpt_best.pt` 和 `runs\*`）这两项都指向已搬迁的旧位置（`offical_code\fairseq_lid\...`），一跑就报路径不存在。
> 补救三条，任选：
> 1. **推荐**：单文件测 LID 直接用 `python -m app.pipeline`，`app\lid\recognizer.py` 已用配置项覆盖这两个参数；
> 2. 重训一次（新 ckpt 会写入当时有效的相对/绝对路径），再用 `infer_lid.py`；
> 3. 给 `lid_common.load_lid_model` 加两个覆盖参数（与 `app\lid\recognizer.py` 里 `_load()` 的做法一致）。

### 5.3 函数接口

```python
from app.pipeline import get_pipeline

pipe = get_pipeline()                     # 进程级单例，模型只加载一次
r = pipe.transcribe("voice.wav")          # 或 transcribe_samples(samples, sample_rate)
print(r.language, r.language_code, r.confidence, r.text, r.asr_model)
print(r.to_api_dict())                    # 可直接 json.dumps；含 lid_*/asr_*/耗时字段
```

返回的 `PipelineResult` 字段：`language`（639-3）、`language_code`（zh/en/…）、`language_name`、`confidence`、`text`、`asr_model`、`asr_backend`、`fallback_applied`、`fallback_reason`、`audio_seconds`、`lid_ms`、`asr_ms`、`total_ms`、`load_ms`、`device`、`lid_topk`、`lid_windows`、`lid_window_agreement`。

### 5.4 HTTP

`POST /ai/asr/transcribe`（表单 `file` + `language`）。`language=auto` 时先跑 LID：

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

`language_hint` 只回传你传的值，**语种结论看 `lid_*`**；显式传 `zh/en/ja/...` 时跳过 LID，`lid_*` 为空。异常映射：格式/时长/静音问题 → 422，模型不可用 → 503。

### 5.5 配置（`ai-service\configs\lid_asr.json`）

| 段 | 关键项 | 当前值 |
| --- | --- | --- |
| `audio` | 目标采样率 / 上限时长 | 16000 / 30 s |
| `lid` | 权重、预训练权重、词典目录、代码目录 | `models/w2v_base_lid15_v2/ckpt_best.pt`、`fairseq_lid/checkpoints/wav2vec_small.pt`、`../../offical_code/data_lid_v2`、`fairseq_lid` |
| `lid` | 切窗 / 阈值 | 窗 5 s、跳 1 s；`confidence_threshold=0.6`、`min_margin=0.15`、`min_window_agreement=0.5` |
| `lid` | 兜底 | `fallback_language="cmn"`、`enabled=true` |
| `asr` | 后端 / 降级 / 路由 | `funasr` / `whisper` / 15 类全指 `mlt-nano` |
| `languages` | 15 条双码映射 | `cmn→zh`、`eng→en`、`yue→yue`、`jpn→ja`、`kor→ko`、`vie→vi`、`ind→id`、`tha→th`、`msa→ms`、`tgl→tl`、`ara→ar`、`hin→hi`、`por→pt`、`nld→nl`、`pol→pl` |

**内部保留 ISO-639-3，对外只暴露双码**，映射表集中在这一份 JSON（`app/config.py` 的 `to_code1()/to_code3()/route_of()`）。改阈值、换权重、加语种都不动代码；也可用环境变量临时覆盖（`LID_CONFIDENCE_THRESHOLD`、`LID_CHECKPOINT`、`ASR_BACKEND`、`FUNASR_MODEL_PATH` 等，全表见 [docs/lid-asr-pipeline.md](docs/lid-asr-pipeline.md) 第 4 节）。

新增语种改三处：`languages` 加一条双码与 FunASR 中文提示、`asr.funasr.routes` 加一条路由、必要时 `asr.funasr.models` 加模型条目。

### 5.6 兜底与降级（三条独立判定）

| 触发条件 | 行为 |
| --- | --- |
| 置信度 < `confidence_threshold` | 回退兜底语种，`fallback_reason=置信度 x < 阈值 y`，打 WARNING |
| 第一名与第二名概率差 < `min_margin` | 同上，`fallback_reason=领先不足` |
| 窗间一致率 < `min_window_agreement` | 同上，`fallback_reason=窗间结果不一致` |
| FunASR 权重缺失 / 加载失败 | 降级到 Whisper，`fallback_reason` 记录原因；两者都不可用 → 503 |
| 音频解码失败 / 空音频 / 全静音 | 422，不进入模型 |

实测触发样例（中英每 2 秒交替拼成 9.2 秒混剪）：

```text
WARNING app.pipeline.lid_asr: LID 结果不可信（置信度 0.594 < 阈值 0.600，识别为 cmn），已回退到兜底语种 cmn
[混剪] cmn/zh conf=0.5935 agree=0.667 windows=6 fallback=True reason=置信度 0.594 < 阈值 0.600
```

---

## 6. 训练日志与产物位置

### 6.1 LID 训练日志（两个位置，内容同源）

| 位置 | 内容 | 说明 |
| --- | --- | --- |
| **`models\w2v_base_lid15_v2\`** | `train.log`、`metrics.jsonl`、`run_config.json`、`eval_test.json`、`eval_utt_test.json`、`train_curve.png`、`ckpt_best.pt`、`ckpt_last.pt`、`eval_data_*_test.json` | **交付权重的 run 目录**（配置里 LID 读的就是这里），最先看这个 |
| `fairseq_lid\runs\{w2v_base_lid15, w2v_base_lid15_aug, w2v_base_lid15_podcast, w2v_base_lid15_podcast_headonly, w2v_lid15_v2_multipod, w2v_lid15_v2_podcast_headonly}\` | 同上结构（部分 run 无 `run_config.json`，因为它中途中止） | 三组对比实验的产物 |
| `fairseq_lid\runs\*.log` | `console_w2v_base_lid15.log`、`w2v_base_lid15_v2_console.log` 等 | 训练时控制台的原始输出 |

各文件含义：

| 文件 | 含义 |
| --- | --- |
| `train.log` | 完整日志：环境/数据/模型配置、每 10 step 的 loss/acc/lr、每 epoch 汇总、最终评估与混淆矩阵（可直接当训练过程证据） |
| `metrics.jsonl` | 每 epoch 一行 JSON（train/valid loss+acc、学习率、耗时），画曲线用 |
| `run_config.json` | 超参、环境版本、逐 epoch 历史、最终指标摘要 |
| `eval_test.json` / `eval_utt_test.json` | 5 s 片段 / 25 s 整段的 acc、macro/weighted F1、每类 P/R/F1、混淆矩阵 |
| `train_curve.png` | loss / accuracy 曲线（train vs valid） |
| `ckpt_best.pt` / `ckpt_last.pt` | 按 valid acc 选出的最优权重 / 最后一轮权重（跨节目实验应以 last 为准） |

看日志的最小命令：

```powershell
Get-Content -LiteralPath "$proj\models\w2v_base_lid15_v2\train.log" -Tail 40          # 末尾是最终评估
Get-Content -LiteralPath "$proj\models\w2v_base_lid15_v2\train.log" | Select-String "== epoch"   # 每轮汇总
```

### 6.2 运行日志（服务侧）

| 日志 | 位置 |
| --- | --- |
| 一键启动的五个进程日志 | `%LOCALAPPDATA%\MultiLanguageCustomerService\logs\<启动时间戳>-{ai,backend,frontend,ollama}.{out,err}.log` |
| 语音问题第一现场 | 上面的 `-ai.err.log`，**第一条 Traceback 通常就是根因** |
| 流水线兜底/告警 | 同上（`WARNING app.pipeline.lid_asr: ...`）；命令行模式直接打到终端 |

### 6.3 数据与联调记录

- 数据集统计：`data\dataset_stats.csv`、`data\lid_v2\dataset_info.json`、各 run 的 `dataset_summary.json`。
- 演示音频与转写基线：`docs\demo-audio\{zh-tracking.wav, en-damage.wav, zh-status.wav, transcripts.json}`。
- 各阶段联调记录：`docs\records\step*.json`（意图、知识库、ASR、语音链路、错误场景、语种切换等，共 35 份）。
- 语音链路全景图：`docs\records\voice-chain-20261218-202931.png`。

---

## 7. 启动程序位置

### 7.1 双击入口（日常）

| 文件 | 作用 |
| --- | --- |
| **[启动客服.cmd](启动客服.cmd)** | 启动入口，转调 `scripts\Start-Services.ps1`（用 Windows PowerShell 5.1 执行） |
| **[退出客服.cmd](退出客服.cmd)** | 停止入口，转调 `scripts\Stop-Services.ps1`，按端口找进程并**先核对身份**再停 |
| `scripts\Start-Services.ps1` | **启动脚本本体**：按 `[1/5]…[5/5]` 顺序拉起 MySQL、Ollama、FastAPI、Spring Boot、Vue，逐个做就绪探测 |
| `scripts\Stop-Services.ps1` | 停止顺序：Vue → Spring Boot → FastAPI（释放显存）→ Ollama → MySQL80 |

### 7.2 启动脚本参数（换电脑必改前四个）

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `-PythonHome` | `D:\Anaconda\envs\SDXX` | conda 环境根目录（内含 `python.exe`） |
| `-WhisperModelPath` | `C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo` | Whisper 权重目录 |
| `-MySqlService` | `MySQL80` | MySQL 的 Windows 服务名 |
| `-AsrBackend` | `funasr` | 语音后端：`funasr`（默认，走 LID 路由）/ `whisper` |
| `-NoBrowser` | 关 | 启动后不自动开浏览器 |

```powershell
Set-Location -LiteralPath $proj
.\启动客服.cmd -AsrBackend funasr -NoBrowser
.\退出客服.cmd -Preview      # 只打印将停的进程
.\退出客服.cmd -ProjectOnly  # 只停前端/Java/Python，保留 Ollama 与 MySQL
```

脚本在启动 FastAPI 时会注入 `ASR_BACKEND`、`WHISPER_MODEL_PATH`、`OLLAMA_BASE_URL`、`OLLAMA_MODEL`（默认 `qwen3:4b`），并以 `--workers 1` 启动（每个 worker 都会各加载一份权重，勿改）。

### 7.3 手动启动（排错用，四个终端）

```powershell
# 终端 0：先确认基础设施
Get-Service MySQL80
Invoke-RestMethod 'http://127.0.0.1:11434/api/tags'

# 终端 A：Python AI 服务（8000）
Set-Location -LiteralPath "$proj\ai-service"
$sdxx = 'D:\Anaconda\envs\SDXX'
$env:Path = "$sdxx;$sdxx\Library\bin;$sdxx\Scripts;$env:Path"
$env:ASR_BACKEND = 'funasr'; $env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'; $env:OLLAMA_MODEL = 'qwen3:4b'
& "$sdxx\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1

# 终端 B：Java 后端（8080）
Set-Location -LiteralPath "$proj\backend\customer-service-backend"
$env:AI_BASE_URL = 'http://127.0.0.1:8000'; .\mvnw.cmd spring-boot:run

# 终端 C：网页（5173）
Set-Location -LiteralPath "$proj\frontend"; npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

---

## 8. 验收记录（本机实测，RTX 4060 Laptop / CUDA）

| 验收项 | 结果 |
| --- | --- |
| LID + 置信度 + 文本 | `zh-tracking.wav` → `cmn/zh conf=0.9999`「请问我在哪里可以查看订单的物流进度？」 |
| 按语种路由 | `yue.mp3→yue(0.9996)`、`en.mp3→eng(1.0)`、`zh-tracking→cmn`、`en-damage→eng`，15 类全指 `mlt-nano` |
| 低置信度兜底 + 日志 | 中英 2 s 交替混剪（9.2 s、6 窗）→ `fallback=True`，WARNING 日志可见 |
| 不重复加载 | 同一进程第 2 条起 `load_ms=0`，单次 0.5～1.2 s |
| 耗时可观测 | 每次结果含 `lid_ms / asr_ms / total_ms / load_ms / device` |
| 单元测试 | `unittest discover -s tests -p "test_*.py"` → **51 passed** |
| HTTP 链路 | `POST /ai/asr/transcribe`（`language=auto`）→ `lid_language=cmn`、`asr_backend=funasr`、`total_ms≈507`；`language=ja` 跳过 LID |

---

## 9. 已知限制

1. **LID 会误判个别语种的真实录音**：`ja.mp3`→`yue(0.73)`、`ko.mp3`→`cmn(0.86)`，但 FunASR 产出文本正确。根因是训练数据的节目/主播多样性不足（见 4.5）。生产建议：先看 `lid_confidence`，压线时让用户手选语种。
2. **短于 5 秒的音频切不出多个窗**，`window_agreement` 恒为 1.0，「窗间打架」这条兜底判据对它不生效（这是窗口机制的固有行为）。
3. **只做离线整段识别（≤30 s），没有流式 ASR**。若要做流式：LID 侧推进滑窗、FunASR 侧改 `chunk_size`，路由与配置层不用重写。
4. **15 类是闭集**，没有 "other/未知语种" 拒识；遇到 15 类之外的语种会被强行归到最近的一类。
5. **单实例串行**：ASR 在同一把锁内复用一份权重，多人同时上传会排队。
6. `fairseq_lid\infer_lid.py` 直接读取 ckpt 内的旧路径（已全部失效），当前**只能**通过 `python -m app.pipeline` 做单文件 LID；要恢复 `infer_lid.py` 见 5.2 的三种补救办法。`python -m app.asr` 不带音频文件也会报错（`offical_code\example` 已不存在）。
7. 无账号体系、数据库明文，**不要录入真实个人信息**。

---

## 10. 常用命令速查

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'

# 启动 / 停止
& "$proj\启动客服.cmd"; & "$proj\退出客服.cmd" -ProjectOnly

# 端到端转写（自动判语种）
Set-Location -LiteralPath "$proj\ai-service"; python -m app.pipeline ..\docs\demo-audio\zh-tracking.wav

# 单测
python -m unittest discover -s tests -p "test_*.py"

# 重训 LID（先重生成清单）
Set-Location -LiteralPath "$proj\fairseq_lid"
python prepare_lid_data.py --lid-dir ..\data\lid_v2 --out-dir .\data_lid_v2
python train_lid.py --data .\data_lid_v2 --run-name w2v_base_lid15_v2 --epochs 25 --batch-size 16

# 看训练日志 / 服务日志
Get-Content -LiteralPath "$proj\models\w2v_base_lid15_v2\train.log" -Tail 40
explorer "$env:LOCALAPPDATA\MultiLanguageCustomerService\logs"
```
