# 多语言智能语音客服系统

对着网页说一句话（中、英、日、粤等 15 个语种），系统在**本机**先做**语种识别（LID）**，再按语种路由到对应的 FunASR 模型转成文字；你核对后发送，本地大模型用你选的语言给出客服答复，对话同时存进本机数据库。除首次下载依赖和模型外，识别与生成都不需要联网。

- 语音识别：**wav2vec2 LID（15 类）+ FunASR `Fun-ASR-MLT-Nano-2512` 路由**为主链路，Whisper large-v3-turbo 作兜底
- 文字回复：本机 **Ollama + qwen3:4b**
- 网页：Vue 3 + Vite；业务后端：Spring Boot（Java 21）；数据库：MySQL 8
- 全景说明（采集、训练、权重与日志位置）见 **[README-项目总览.md](README-项目总览.md)**；流水线细节见 [docs/lid-asr-pipeline.md](docs/lid-asr-pipeline.md)

> **这份文档写给第一次接触本项目、也不熟悉 Python / Java / 数据库的人。**
> 请按 **第 2 章 → 第 3 章 → 第 4 章 → 第 5 章** 的顺序做，每一步都写了"输入什么命令"和"应该看到什么"。命令里的路径请换成你自己电脑上的实际位置。

**阅读导航**

| 你的情况 | 从哪开始 |
| --- | --- |
| 这台电脑已经配好环境，我只想看看效果 | [第 5.1 节 一键启动](#51-一键启动双击-cmd) |
| 换了一台新电脑，要从零装 | [第 2 章](#2-第一步安装五个软件) → [第 3 章](#3-第二步把文件放到正确的位置) → [第 4 章](#4-第三步第一次配置) |
| 启动报错 / 网页用不了 | [第 8 章 排错](#8-出问题了怎么办) |
| 想换成自己的模型 | [第 9 章 更换模型](#9-更换模型) |
| 想调接口、改代码 | [第 11 章 接口速查](#11-接口与语种速查) |

---

## 1. 先看懂它由什么组成

系统由 **5 个本机服务**拼成，缺一个就用不了。理解这张表，后面所有报错你都能自己定位。

| 部件 | 端口 | 它负责什么 | 谁把它启动起来 | 它没起来会怎样 |
| --- | --- | --- | --- | --- |
| **MySQL 8** | 3306 | 保存会话和聊天消息 | Windows 服务 `MySQL80` | Java 后端启动失败，网页打不开数据 |
| **Ollama** | 11434 | 运行 `qwen3:4b`，生成客服回复 | 安装后自动驻留的系统托盘程序 | 能识别语音，但发送消息后没有回复 |
| **FastAPI（Python）** | 8000 | 加载语音模型转写；判断意图、检索业务指引；调用 Ollama | 启动器或终端 A | 录音/上传直接报错，聊天也失败 |
| **Spring Boot（Java）** | 8080 | 给网页提供 `/api` 接口，读写数据库，转发给 Python | 启动器或终端 B | 网页能打开但一片空白、提示连接中断 |
| **Vue 前端** | 5173 | 网页界面本身 | 启动器或终端 C | 浏览器里没有页面 |

数据流是这样的：

```text
浏览器录音或上传 → Spring Boot(8080) → FastAPI(8000) → 本地 Whisper / FunASR → 文字回填到输入框
你核对后点发送    → Spring Boot(8080) → 意图识别 + 检索本地业务指引 → Ollama(11434) → 流式文字回复
                                    └→ MySQL(3306) 保存会话和消息，刷新后还能看到
```

**它做不到什么**（避免误判为故障）：

- 没有语音播报，回复只有文字。
- 业务指引是演示文案，**不能查真实订单**，也不能改订单。
- 每次录音/上传只能 **30 秒以内、10 MiB 以内**，格式限 WAV/MP3。
- 没有登录和权限，只适合在自己电脑上用，别录真实姓名、订单号、密码、验证码。

---

## 2. 第一步：安装五个软件

### 2.1 对电脑的要求

- Windows 10 / 11，64 位
- 内存 **16 GB 以上**（语音模型加载约占 1.5 GB，另加模型推理和 Java）
- 空闲磁盘 **12 GB 以上**（Python 环境约 4 GB、Whisper 权重 1.5 GB、qwen3:4b 2.5 GB、Maven 与 npm 依赖约 1 GB）
- 有 NVIDIA 显卡可选装 CUDA 版 PyTorch，识别会快很多；没有显卡也能跑 CPU，速度慢一些
- 首次安装需要联网

### 2.2 逐个安装，装完马上验证

按顺序装，每装一个就用"验证命令"确认一次，不要全装完再一起测。

| # | 软件 | 用来干什么 | 版本要求 | 下载地址 | 验证命令 | 应该看到 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **JDK 21** | 编译运行 Java 后端 | 必须 21（不能低于） | [Eclipse Temurin 21](https://adoptium.net/temurin/releases/?version=21) 或 [Microsoft OpenJDK 21](https://learn.microsoft.com/java/openjdk/download) | `java -version` | 第一行含 `21` |
| 2 | **MySQL 8.0** | 存会话数据 | 8.0 或 8.4 | [MySQL Community Server](https://dev.mysql.com/downloads/mysql/) | `Get-Service MySQL80` | `Status` 为 `Running` |
| 3 | **Miniconda** | 建独立的 Python 环境 | 任意较新版本 | [Miniconda](https://docs.conda.io/en/latest/miniconda.html) | `conda --version` | 打印出版本号 |
| 4 | **Node.js 22 LTS** | 构建网页 | `^20.19.0` 或 `>=22.12.0` | [Node.js](https://nodejs.org/zh-cn)（选 LTS） | `node -v`；`npm -v` | 例：`v22.23.2`、`10.9.8` |
| 5 | **Ollama** | 跑本地大模型 | 最新版 | [Ollama](https://ollama.com/download) | `ollama list` | 打印表头 `NAME  ID  SIZE  MODIFIED` |

安装时的三个注意点：

1. **JDK 装好后要确认 `JAVA_HOME`**。在 PowerShell 里执行 `$env:JAVA_HOME`，应该有值且指向 JDK 21 安装目录。Windows 上在"系统属性 → 环境变量"里设置，设完必须**重开终端**才生效。
2. **MySQL 安装时会让设置 root 密码，请记住它**，第 4.6 节要用。安装向导里"Windows Service"名字默认是 `MySQL80`，保持默认即可。
3. **Node.js 装完要重开终端**，否则 `node` 命令找不到。

### 2.3 本项目实际验证过的版本组合（参考）

如果你在别处卡住，可以先对齐这套版本（这是作者机器上跑通的一套）：

| 组件 | 版本 |
| --- | --- |
| 操作系统 | Windows 11，Python 3.14.0 |
| JDK | 21.0.11 |
| Node.js / npm | 22.23.2 / 10.9.8 |
| Python 关键包 | torch 2.15.0、torchaudio 2.11.1、transformers 5.26.0、fastapi 0.168.1、uvicorn 0.58.0、pydantic 2.14.4、funasr 1.4.29、huggingface_hub 2.5.0 |
| MySQL | 8.0，Windows 服务名 `MySQL80` |
| 模型 | whisper-large-v3-turbo（1.51 GB）、qwen3:4b（2.5 GB） |

Python 建议用 **3.14**（与验证环境一致）。如果装依赖时反复报"找不到匹配的版本"，把 `python=3.14` 改成 `python=3.12` 重建环境再试。

---

## 3. 第二步：把文件放到正确的位置

### 3.1 运行本项目需要三样东西

| 需要的东西 | 现在在哪里 | 说明 |
| --- | --- | --- |
| ① 本项目代码 | `...\Final_exam\Projects\MultiLanguageCustomerService` | 就是你看的这个目录 |
| ② 语音识别源码与 FunASR 模型 | `...\Final_exam\offical_code` | 注意目录名就是 **`offical_code`**（拼写错误但代码依赖它），里面有 `FunASR-main`、`FunAudioLLM\Fun-ASR-MLT-Nano-2512`、`example` 示例音频 |
| ③ Whisper 语音权重 | 自己下载，默认放 `C:\Users\<你的用户名>\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo` | 见 4.3 |
| ④ 回复模型 qwen3:4b | 由 Ollama 管理 | 见 4.4 |

### 3.2 正确的目录结构

`offical_code` 必须和 `Projects` **在同一个父目录下**，保持这样的相对关系：

```text
Final_exam\
├── offical_code\                          ← 必须存在，且与 Projects 同级
│   ├── FunASR-main\FunASR-main\            ← FunASR 源码（压缩包解压后常有两层，setup.py 在内层）
│   ├── FunAudioLLM\Fun-ASR-MLT-Nano-2512\  ← FunASR 语音模型（含 model.pt、Qwen3-0.6B）
│   └── example\                            ← zh.mp3、en.mp3、ja.mp3 等示例音频
└── Projects\
    └── MultiLanguageCustomerService\       ← 项目根目录，即本文件所在目录
        ├── ai-service\                     ← Python：语音识别、意图、知识库、回复
        ├── backend\customer-service-backend\ ← Java：接口、数据库、转发
        ├── frontend\                        ← 网页：录音、聊天、15 语界面（LID 15 类）
        ├── scripts\                         ← 启动、退出脚本
        ├── database\init.sql                ← 建库脚本
        ├── docs\                            ← 演示音频、联调记录
        └── collection\                      ← 自采语音登记说明与模板
```

### 3.3 从 GitHub 获取代码

仓库地址：<https://github.com/CrazyNoob127/MultiLanguageCustomerService>

```powershell
git clone https://github.com/CrazyNoob127/MultiLanguageCustomerService.git
```

克隆下来的是本项目主体（不含 `offical_code` 语音资源、模型权重、课程报告和 `.rar` 打包文件）。所以克隆后仍要按 3.2 的结构，把 `offical_code` 放到**克隆目录的上一级**；如果没有这份资源，FunASR 后端不可用，系统会自动降级到 Whisper（前提是 4.3 的权重已下好），中文链路照样能跑。

### 3.4 为什么必须这样摆（重要）

[ai-service/app/asr.py](ai-service/app/asr.py) 第一行资源定位是这样的：

```python
RESOURCES = Path(__file__).resolve().parents[4] / "offical_code"
```

`parents[4]` 表示从 `ai-service/app/asr.py` 往上退 4 层：`app → ai-service → MultiLanguageCustomerService → Projects → Final_exam`，再进 `offical_code`。所以：

- 只要 `offical_code` 和 `Projects` 并列，复制到任何盘符都能跑；
- 如果你把项目单独拷到 `D:\我的项目\`（上面没有 `offical_code`），语音识别一定报"找不到文件"；
- 遇到这种情况，把 `asr.py` 里的这一行改成你的实际路径，例如 `RESOURCES = Path(r"D:\speech\offical_code")`。

### 3.5 放好后自检（复制到 PowerShell 执行，三条都应是 True）

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
Test-Path -LiteralPath "$proj\ai-service\app\asr.py"
Test-Path -LiteralPath (Join-Path (Split-Path -Parent (Split-Path -Parent $proj)) 'offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512\model.pt')
Test-Path -LiteralPath "$proj\frontend\package.json"
```

---

## 4. 第三步：第一次配置

以下命令都在 **PowerShell** 中执行。打开方式：在资源管理器里进入项目文件夹，地址栏输入 `powershell` 回车；或按住 Shift 右键 → "在终端中打开"。

> 后面用 `$proj` 代表"项目根目录"。**每开一个新终端先执行这两行**（第一行把路径换成你的实际位置），后面所有命令都靠它定位文件。

```powershell
$proj = 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
Set-Location -LiteralPath $proj
```

### 4.1 创建 Python 环境

```powershell
conda create -n SDXX python=3.14 -y
conda activate SDXX
python -m pip install -U pip
```

验证：

```powershell
python --version
where.exe python
```

期望：`Python 3.14.x`，且 `python` 路径在 `...\envs\SDXX\python.exe`。

**记下这个路径**，第 5 章启动 FastAPI 时要用（启动脚本里叫 `PythonHome`，是不带 `\python.exe` 的那一层目录）。

> `conda activate` 报"无法识别的命令"？执行一次 `conda init powershell`，然后**关闭并重开**终端。

### 4.2 安装 Python 依赖

先装 PyTorch（语音识别的计算引擎）。**二选一**：

```powershell
# 方案 A：只用 CPU（最简单，速度慢些）
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# 方案 B：有 NVIDIA 显卡，用 CUDA 版（先到 https://pytorch.org/get-started/locally/ 选对应 CUDA 版本的命令）
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
```

再装服务依赖、Whisper 依赖、FunASR 源码：

```powershell
python -m pip install -r .\ai-service\requirements.txt
python -m pip install transformers
python -m pip install -e .\offical_code\FunASR-main\FunASR-main
```

三点说明：

- `requirements.txt` 只含 Web 服务和音频读写依赖，**`transformers` 需要单独装**（Whisper 识别靠它），代码里没有自动安装。
- FunASR 的 `setup.py` 在**内层**目录（解压后常见 `offical_code\FunASR-main\FunASR-main\setup.py`）。如果你那里的目录只有一层，就去掉末尾重复的一层。
- 当前**默认后端就是 FunASR**（`configs\lid_asr.json` 里 `asr.backend=funasr`），所以这一步建议装通。装不上也不会直接崩：运行时会自动降级到 Whisper，并把原因写进响应的 `fallbackReason`（`asr.py` 还会把 FunASR 源码目录塞进 `sys.path` 兜底）。

验证：

```powershell
python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available()); print(transformers.__version__)"
```

期望：打印两个版本号，`True`/`False` 表示有没有识别到 CUDA。

### 4.3 下载 Whisper 语音模型（约 1.5 GB，兜底用）

```powershell
python -m pip install -U huggingface_hub
hf download openai/whisper-large-v3-turbo
```

- 国内网络下载不动时，先设镜像再重试：
  ```powershell
  $env:HF_ENDPOINT = 'https://hf-mirror.com'
  hf download openai/whisper-large-v3-turbo
  ```
- 默认缓存目录：`C:\Users\<你的用户名>\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo`（1.5 GB 左右）。
- 你也可以加 `--local-dir D:\models\whisper-large-v3-turbo` 存到别处，启动时用 `-WhisperModelPath` 指过去（见 5.1）。
- 代码既能识别"缓存根目录"，也能识别里面的 `snapshots\<版本号>` 子目录，两种都行。

模型完整性：目录里必须有 `config.json`、`generation_config.json`、`preprocessor_config.json`、`tokenizer.json`、`model.safetensors`。

> Whisper 的路径要按自己的用户名改：配置文件里的默认值是作者机器上的缓存目录。启动时传 `-WhisperModelPath`（脚本会写成环境变量 `WHISPER_MODEL_PATH`），或直接改 `ai-service\configs\lid_asr.json` 的 `asr.whisper.model_path`。

#### 4.3.1 语种识别（LID）权重：仓库里没有，缺了也能跑

LID 用的是本项目自训的 wav2vec2 15 语种模型，配置项 `lid.checkpoint`，默认找 `models\w2v_base_lid15_v2\ckpt_best.pt`；另外还需要 fairseq 的 wav2vec 预训练权重 `lid.wav2vec_checkpoint`（默认 `fairseq_lid\checkpoints\wav2vec_small.pt`）。这两类文件都在 `.gitignore` 里，**没有随仓库分发**：

| 你的情况 | 结果 |
| --- | --- |
| 没有 LID 权重 | 加载失败会被捕获并记进 `fallbackReason`，**整段音频按兜底语种 `cmn`（中文）转写**，识别 → 回填 → 回复 → 入库全程正常 |
| 有自己训练好的权重 | 放到 `models\w2v_base_lid15_v2\` 下，或用 `$env:LID_CHECKPOINT='...\ckpt_last.pt'` 指过去；交付建议用 `ckpt_last.pt`，理由见 [fairseq_lid/README.md](fairseq_lid/README.md) |
| 想显式跳过 LID | 启动前 `$env:LID_ENABLED='false'`，日志打印「LID 已禁用（lid.enabled=false）」 |
| 想完全不用 LID/FunASR | `-AsrBackend whisper`，按你选的 `language` 直接调 Whisper |

也就是说：**这台电脑上就算一个模型权重都没有，系统仍能跑通中文链路**，只是没有 15 语种自动判别。

### 4.4 拉取回复模型（约 2.5 GB）

确保 Ollama 已在运行（开始菜单打开一次即可，之后托盘常驻）：

```powershell
ollama pull qwen3:4b
ollama list
```

期望 `ollama list` 出现 `qwen3:4b`。**标签必须完全是 `qwen3:4b`**，代码按这个名字匹配；换标签就要同时改启动参数（见 9.3）。

### 4.5 创建数据库

先确认 MySQL 服务在运行：

```powershell
Get-Service MySQL80
```

若 `Status` 是 `Stopped`，用**管理员** PowerShell 执行 `Start-Service MySQL80`。

然后在项目根目录执行建库脚本（`mysql.exe` 换成本机实际路径；提示 `Enter password:` 时输入第 2 章设置的 root 密码）：

```powershell
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -u root -p --execute="source database/init.sql"
```

期望：最后一行打印 `customer_service`（脚本末尾有 `SELECT DATABASE();`）。

> 找不到 `mysql.exe`？在开始菜单搜索"MySQL Command Line Client"用它执行也可以；或者用 MySQL Workbench 打开 `database/init.sql` 点执行。脚本只做一件事：`CREATE DATABASE IF NOT EXISTS customer_service`。

### 4.6 告诉 Java 后端数据库账号密码

打开 [application.yml](backend/customer-service-backend/src/main/resources/application.yml)，把这两行改成你自己的 MySQL 账号密码：

```yaml
  datasource:
    url: jdbc:mysql://localhost:3306/customer_service?useUnicode=true&characterEncoding=utf8&serverTimezone=Asia/Shanghai
    username: root          # ← 改成你的账号
    password: 123456        # ← 改成你的密码
```

> 仓库里的默认值是 `root` / `123456`（作者的本地库）。**换成自己的密码后不要把文件提交给别人。**

不想改文件也可以：在同一终端里先设环境变量，再启动（Java 会优先读环境变量）：

```powershell
$env:SPRING_DATASOURCE_USERNAME = 'root'
$env:SPRING_DATASOURCE_PASSWORD = '你的密码'
```

### 4.7 安装前端依赖（第一次约 1～3 分钟）

```powershell
Set-Location -LiteralPath "$proj\frontend"
npm.cmd ci
```

期望：最后出现 `added N packages`，并生成 `frontend\node_modules` 目录。

> 报 `npm error ... package-lock.json` 与 `package.json` 不一致时，改用 `npm.cmd install`。

### 4.8 第一次启动 Java 后端，让它自动建表（只需做一次）

数据库里现在是**空的**，没有任何表。表由 Java 的 JPA 自动创建，所以第一次必须用 `update` 模式启动一次；之后再启动就固定用 `validate`（只校验不建表）。

```powershell
Set-Location -LiteralPath "$proj\backend\customer-service-backend"
$env:SPRING_JPA_HIBERNATE_DDL_AUTO = 'update'
.\mvnw.cmd spring-boot:run
```

- 第一次会下载 Maven 依赖，**可能要 3～10 分钟**，看到大量 `Downloading from central` 是正常的。
- 判定成功的标志：日志里出现 `Started CustomerServiceBackendApplication` 和 `Tomcat started on port 8080`。
- 成功后按 **Ctrl + C** 停掉（这一步只是为了建表）。

验证表已创建（输入密码后执行 `show tables;`）：

```powershell
& 'D:\MySQL\MySQL Server 8.0\bin\mysql.exe' -u root -p customer_service --execute="show tables;"
```

期望看到 `chat_message` 和 `conversation` 两张表。

> 以后如果改了 Java 实体类（加了字段），再用 `update` 启动一次即可；平时用 `validate` 更安全。

---

## 5. 第四步：启动系统

### 5.1 一键启动（双击 .cmd）

在资源管理器里双击项目根目录的 **[启动客服.cmd](启动客服.cmd)**。脚本会依次检查并启动 5 个部件，全部就绪后自动打开浏览器 <http://127.0.0.1:5173/>。

窗口里会依次出现（左边是进度，右边是结果）：

```text
[1/5] MySQL
  就绪  3306
[2/5] Ollama
  就绪  11434
[3/5] FastAPI / whisper
  就绪  8000
  本地回复模型 qwen3:4b
[4/5] Spring Boot（首次准备 Maven 依赖可能需要几分钟）
  就绪  8080
[5/5] Vue 工作台
  就绪  5173
工作台已就绪  http://127.0.0.1:5173/
```

几个要点：

1. **已经开着的服务会被复用**，不会重复启动。MySQL 处于停止状态时，Windows 可能弹窗要求管理员授权，点"是"。
2. **关掉那个黑窗口不会停服务**，它们都在后台继续跑。
3. 启动器只检查"服务能不能访问"，**不会加载语音权重**。语音模型在第一次录音/上传时才加载（首次约 8～15 秒），所以第一个请求慢是正常的。
4. 启动成功**不代表语音一定可用**——Whisper 路径写错时服务照样显示就绪，要按第 6 章实测一次。

#### 换一台电脑，必须改这几个默认值

启动脚本 [scripts/Start-Services.ps1](scripts/Start-Services.ps1) 开头四个默认值是作者机器的路径，**在别的电脑上一定要覆盖**：

| 参数 | 脚本默认值 | 含义 |
| --- | --- | --- |
| `-PythonHome` | `D:\Anaconda\envs\SDXX` | 你的 conda 环境根目录（里面有 `python.exe`） |
| `-WhisperModelPath` | `C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo` | Whisper 权重目录 |
| `-MySqlService` | `MySQL80` | Windows 里 MySQL 的服务名 |
| `-AsrBackend` | `funasr` | 语音后端：`funasr`（默认，走 LID + 路由）或 `whisper` |

**平时用双击**（这种方式不能带参数）。**要带参数就在 PowerShell 里调用 .cmd**，参数会原样传给脚本：

```powershell
Set-Location -LiteralPath $proj

.\启动客服.cmd `
  -PythonHome 'C:\Users\你的用户名\miniconda3\envs\SDXX' `
  -WhisperModelPath 'C:\Users\你的用户名\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo' `
  -MySqlService 'MySQL80'
```

其他可选参数：

| 命令 | 作用 |
| --- | --- |
| `.\启动客服.cmd -NoBrowser` | 启动但不自动开浏览器 |
| `.\启动客服.cmd -AsrBackend whisper` | 切回纯 Whisper 后端（不用 LID、不用 FunASR，排错时最省事） |
| `$env:OLLAMA_MODEL='qwen3:8b'; .\启动客服.cmd` | 换回复模型：先设环境变量，再调用启动器 |

> 换过模型或改过代码后，要先按第 7 章停掉旧服务，再重新启动，否则启动器会复用旧进程、改动不生效。

### 5.2 手动启动（四个终端，排查问题用）

一键启动失败时，拆成 4 个终端分别启动，能立刻看出是哪一环出错。**每个终端都先进入项目根目录**：

```powershell
Set-Location -LiteralPath $proj
```

#### 终端 0：确认 MySQL 和 Ollama 已就绪

```powershell
Get-Service -Name MySQL80
Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' | Select-Object -ExpandProperty models | Select-Object name
```

第一条 `Status` 应为 `Running`（不是就用管理员终端 `Start-Service MySQL80`）。第二条应列出 `qwen3:4b`。
MySQL 服务名不同的电脑，用 `Get-Service -Name '*mysql*'` 查真实名字。

#### 终端 A：启动语音与 AI 服务（FastAPI，端口 8000）

```powershell
Set-Location -LiteralPath "$proj\ai-service"
$sdxx = 'D:\Anaconda\envs\SDXX'          # ← 换成 4.1 里 where.exe 查到的环境根目录
$env:Path = "$sdxx;$sdxx\Library\bin;$sdxx\Scripts;$env:Path"
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPATH = $null
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:ASR_BACKEND = 'whisper'
$env:WHISPER_MODEL_PATH = 'C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo'   # ← 换成你的路径
& "$sdxx\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

出现 `Application startup complete.` 表示成功，此时可以打开 <http://127.0.0.1:8000/docs> 看接口文档。
**`--workers 1` 不要改**：每个进程都会各自加载一份 1.5 GB 权重。

#### 终端 B：启动 Java 后端（端口 8080）

```powershell
Set-Location -LiteralPath "$proj\backend\customer-service-backend"
$env:SERVER_ADDRESS = '127.0.0.1'
$env:SPRING_JPA_HIBERNATE_DDL_AUTO = 'validate'    # 表已建好；若还是空库，这里改成 update
$env:AI_BASE_URL = 'http://127.0.0.1:8000'
.\mvnw.cmd spring-boot:run
```

日志出现 `Started CustomerServiceBackendApplication` 即成功。

#### 终端 C：启动网页（端口 5173）

```powershell
Set-Location -LiteralPath "$proj\frontend"
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

浏览器访问 **<http://127.0.0.1:5173/>**。

- 请**严格用 `127.0.0.1:5173` 或 `localhost:5173`**：Java 只允许这两个来源的跨域请求，换端口（如 5174）会报跨域错误。
- 没有 Node.js 时，也可以先用有 Node 的机器执行 `npm.cmd run build` 得到 `frontend\dist`，再在**已激活 `SDXX` 环境**的终端里用静态页面启动（仓库不收录 `dist`，因为它是构建产物）：
  ```powershell
  Set-Location -LiteralPath "$proj\frontend"
  python -m http.server 5173 --bind 127.0.0.1 --directory dist
  ```
- 改了前端源码后，静态页面要重新 `npm.cmd run build` 才生效。

### 5.3 怎么判定"全部启动成功"

逐个打开或请求下面 5 个地址，全部符合才算成功：

| 检查地址 | 应该看到 |
| --- | --- |
| <http://127.0.0.1:8000/ai/health> | `"service":"Python AI Service"`、`"status":"UP"` |
| <http://127.0.0.1:8000/ai/model/health> | `"status":"UP"`、`"model":"qwen3:4b"`；若是 `MODEL_NOT_FOUND`，看返回里的 `available_models` 是否有别的标签 |
| <http://127.0.0.1:8080/api/system/health> | `"service":"Java Backend"`、`"status":"UP"` |
| <http://127.0.0.1:8080/actuator/health> | `"status":"UP"`（含数据库连通性） |
| <http://127.0.0.1:5173/> | 页面标题 `智能客服工作台` |

端口被陌生程序占用时，先查是谁：

```powershell
Get-NetTCPConnection -State Listen -LocalPort 5173,8080,8000,11434,3306 |
    Select-Object LocalAddress,LocalPort,OwningProcess
```

---

## 6. 验收：确认语音链路真的能跑

### 6.1 只想验证语音识别（不启动数据库和 Java 也能做）

在已激活 `SDXX` 环境的终端里，进入 `ai-service` 目录执行：

```powershell
Set-Location -LiteralPath "$proj\ai-service"
$env:ASR_BACKEND = 'whisper'     # 本节想先验证"最朴素的识别"；去掉这一行就是默认的 FunASR 后端
python -m app.asr --language zh --device cpu ..\docs\demo-audio\zh-tracking.wav
```

本机 CPU 实测输出（Whisper 后端；数字每次不同，文字应一致；加载权重时有几行进度条和 transformers 警告，可以忽略）：

```json
{
  "model": "whisper-large-v3-turbo",
  "device": "cpu",
  "load_ms": 10189.1,
  "results": [
    {
      "file": "zh-tracking.wav",
      "text": "请问,我在哪里可以查看订单的物流进度?",
      "language_hint": "zh",
      "audio_seconds": 5.493,
      "transcribe_ms": 5721.1
    }
  ]
}
```

- 标点可能是半角逗号，属正常现象。
- `--device cpu` 只对这次调用有效，可用来区分"是 GPU 问题还是模型问题"。
- 省略音频文件名直接 `python -m app.asr`，会依次转写 `offical_code\example` 下的中、英、日示例。
- 显存紧张时先停掉终端 A 再跑这条命令，否则两份模型会抢显存。

### 6.2 直连接口验证（服务已在运行）

```powershell
Set-Location -LiteralPath $proj
curl.exe -sS -F "file=@docs/demo-audio/zh-tracking.wav" -F "language=zh" "http://127.0.0.1:8080/api/asr/transcribe"
```

经 Java 转发后的返回（下面这份是**用 `-AsrBackend whisper` 启动**、手选 `language=zh` 的结果，所以没有 `lid*` 字段；默认 funasr 启动时的返回带 LID 字段，见第 13 章）：

```json
{"text":"请问,我在哪里可以查看订单的物流进度?","languageHint":"zh","audioSeconds":5.493,"transcribeMs":5721.1,"loadMs":10189.1,"model":"whisper-large-v3-turbo","device":"cpu","lidLanguage":null,"lidLanguageCode":null,"lidLanguageName":null,"lidConfidence":null,"lidWindowAgreement":null,"asrBackend":"whisper","fallbackApplied":false,"fallbackReason":null}
```

把 `-F "language=zh"` 换成 `-F "language=auto"`，语种由 LID 判断，返回里就带上识别出的语种：

```json
{"text":"请问我在哪里可以查看订单的物流进度？","languageHint":"auto","model":"Fun-ASR-MLT-Nano-2512","device":"cuda","lidLanguage":"cmn","lidLanguageCode":"zh","lidLanguageName":"中文","lidConfidence":0.9999,"lidWindowAgreement":1.0,"asrBackend":"funasr","fallbackApplied":false,"fallbackReason":null}
```

| 关注字段 | 含义 |
| --- | --- |
| `text` | 识别文字，应表达"请问我在哪里可以查看订单的物流进度" |
| `model` | 当前模型名，Whisper 为 `whisper-large-v3-turbo` |
| `device` | `cuda` 或 `cpu` |
| `loadMs` | 首次调用包含加载权重的时间；再次请求通常为 `0` |
| `transcribeMs` | 纯推理耗时 |
| `lidLanguage` / `lidLanguageCode` / `lidLanguageName` | **识别出的语种**（ISO-639-3 / 两位代码 / 中文名），只有 `language=auto` 才有 |
| `lidConfidence` / `lidWindowAgreement` | LID 置信度与多窗口一致率 |
| `fallbackApplied` / `fallbackReason` | 置信度不足时是否回退到兜底语种及原因 |

`languageHint` 只是回传你选的值，语种结论看 `lid*`；显式传 `zh`/`en`/`ja` 时会跳过 LID，`lid*` 为空。

需要绕过 Java 排查时，把地址换成 `http://127.0.0.1:8000/ai/asr/transcribe`，Python 原生字段是下划线式（`load_ms`、`transcribe_ms`、`language_hint`）。

> 演示前建议先发一次这个请求**预热**，避免现场第一次识别等 10 秒。此请求只转写，不发聊天消息。

### 6.3 网页完整演示

1. 打开 <http://127.0.0.1:5173/>，点左侧"新建会话"。右上角选"界面与回复语言"（八种可选），输入框上方选"识别语种"。
2. 允许浏览器使用麦克风，点"开始录音"，说完点停止；或直接点"上传音频"选下面的示例文件。
3. 核对输入框里的文字（这就是识别结果，可手动改）。选"自动识别"时，文字上方会标注**识别出的语种**（名称 + 代码 + 置信度，例如"识别出的语种 日本語 ja 97%"）；置信度不足回退兜底语种时会额外提示。点"发送消息"或按 `Ctrl + Enter`。
4. 确认回复逐字出现；刷新页面后重新打开该会话，检查问题和回复都在（说明写进了 MySQL）。
5. 鼠标移到右侧历史会话上，点垃圾桶并在弹窗确认，即可删除该会话及其全部消息。

| 演示音频 | 建议识别语种 | 内容 | 预期业务主题 |
| --- | --- | --- | --- |
| [zh-tracking.wav](docs/demo-audio/zh-tracking.wav) | 中文 | 请问我在哪里可以查看订单的物流进度？ | 物流查询 |
| [en-damage.wav](docs/demo-audio/en-damage.wav) | 英语 | How do I request a refund for a damaged item? | 损坏商品退款 |
| [zh-status.wav](docs/demo-audio/zh-status.wav) | 中文 | 我的退款什么时候可以到账？ | 退款进度 |

> 上表文字是 FunASR 的转写记录；用 Whisper 时措辞和标点可能略有差异，只要意思一致就正常。

上传限制：WAV 或 MP3、单/双声道、常见采样率（推荐 16 kHz）、单段 ≤ 30 秒、≤ 10 MiB。服务端会自动合并声道并按需重采样到 16 kHz。

---

## 7. 停止与重启

### 7.1 一键退出

等录音、转写和回复结束后，双击 **[退出客服.cmd](退出客服.cmd)**。脚本会按端口找到进程，**先核对身份**再停止：Vue → Spring Boot → FastAPI（释放显存）→ Ollama → MySQL80。

```powershell
Set-Location -LiteralPath $proj
.\退出客服.cmd -Preview        # 只打印要停的进程，不动手
.\退出客服.cmd -ProjectOnly    # 只停前端、Java、Python，保留 Ollama 和 MySQL
.\退出客服.cmd                 # 五项全停
```

> **注意：默认退出会连你原先就在用的 Ollama 托盘程序和 MySQL80 一起停掉**，其他依赖它们的软件会断开。核对不上的进程不会被动，脚本会打印"未通过客服项目身份检查，已保留原进程"。

### 7.2 手动启动的停止顺序

在终端 C、B、A 依次按 `Ctrl + C`（先停前端，最后停 Python）。数据库和 Ollama 可以继续留着。

### 7.3 日志在哪

一键启动的后台日志在：

```text
%LOCALAPPDATA%\MultiLanguageCustomerService\logs
```

文件名形如 `<启动时间戳>-ai.err.log`、`-backend.out.log`、`-frontend.err.log`、`-ollama.err.log`。**`ai.err.log` 是排查语音问题第一要看的地方**（第一条 Traceback 通常就是根因）。

资源管理器地址栏直接粘贴 `%LOCALAPPDATA%\MultiLanguageCustomerService\logs` 即可打开。

---

## 8. 出问题了怎么办

### 8.1 先看这张表

| 现象 | 最可能的原因 | 怎么办 |
| --- | --- | --- |
| 启动窗口提示 `找不到 ...\python.exe，请设置 PythonHome` | conda 环境路径不对 | 用 `where.exe python` 查真实路径，按 5.1 传 `-PythonHome` |
| `找不到 MySQL 服务 MySQL80` | 服务名不同 | `Get-Service -Name '*mysql*'` 查名字，传 `-MySqlService 你的名字` |
| 弹窗要求管理员授权 | 启动/停止 Windows 服务需要提权 | 点"是"；拒绝的话手动用管理员终端 `Start-Service MySQL80` |
| `找不到 Ollama，请先安装 Ollama 或将其加入 PATH` | 未安装或未加入 PATH | 装 Ollama 或用完整路径启动 `ollama serve` |
| 黄色警告"回复模型 qwen3:4b 不可用" | 模型没拉取或标签不同 | `ollama pull qwen3:4b`，再 `ollama list` 核对 |
| Spring Boot 未就绪 / 日志里 `Access denied for user` | 数据库账号密码不对 | 改 [application.yml](backend/customer-service-backend/src/main/resources/application.yml) 或设 `SPRING_DATASOURCE_*`（见 4.6） |
| 日志里 `Unknown database 'customer_service'` | 没建库 | 执行 4.5 的 `init.sql` |
| 日志里 `Schema-validation: missing table [chat_message]` | 空库却用了 `validate` | 按 4.8 先用 `update` 启动一次建表 |
| 页面提示跨域 / 数据加载失败 | 网页地址不是约定的两个 | 必须用 `http://127.0.0.1:5173/` 或 `http://localhost:5173/` |
| 录音/上传报 503，但文字聊天正常 | 语音模型路径或文件不全 | 看 `ai.err.log` 第一条异常，对照 6.1 单独转写测试 |
| 上传报 422 | 音频格式不支持、超过 30 秒、静音、采样率异常 | 换 16 kHz 单声道 WAV 重试 |
| 上传报 413 | 文件超 10 MiB | 压缩或裁剪后再传 |
| 麦克风用不了 / 提示"当前页面无法录音" | 浏览器只允许 `localhost` 或 HTTPS 录音 | 用 `127.0.0.1:5173` 打开，并在浏览器里允许麦克风 |
| 识别很慢 | CPU 推理，或显存被两份模型占用 | `device` 是否 `cuda`；停掉命令行那份模型；演示前预热 |
| 回复超时 | 首次生成慢或模型过大 | Java 读超时 190 秒、前端 205 秒；换小模型或调 `AI_READ_TIMEOUT`（两边要同时调） |
| 发送后报"AI 服务暂时不可用" | FastAPI 没起来 / Java 连不上 | 检查 8000 端口与 `AI_BASE_URL`（默认 `http://127.0.0.1:8000`） |

### 8.2 按报错原文对照

| 日志里的原文 | 含义与处理 |
| --- | --- |
| `找不到 Whisper 模型快照，请检查 WHISPER_MODEL_PATH` | 路径下没有 `config.json` 或 `snapshots\<rev>\config.json`，重新下载或用 `-WhisperModelPath` 指向正确目录 |
| `Whisper 模型文件不完整，缺少：xxx` | 该文件没下完，重跑 `hf download` |
| `CUDA 不可用，请选择 cpu 或 auto` | 装了 CPU 版 torch 却指定了 `--device cuda`，改用 `auto` |
| `缺少本地语音识别文件 ...` | 用了 FunASR 后端但 `offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512` 缺文件 |
| `请上传 WAV 或 MP3 音频` / `录音不能超过 30 秒` | 音频不合规，属正常校验提示 |
| `Invalid customer reply` / `未能生成完整答复` | Ollama 输出不是约定的 JSON 或结构被截断，换回 `qwen3:4b` 重试 |
| `端口 xxx 已在使用` | 上一轮服务没退干净，先按第 7 章退出 |

---

## 9. 更换模型

语音模型和回复模型是两套，互不影响。

### 9.1 换 Whisper 的存放位置

不用改代码，启动时指定即可：

```powershell
$env:WHISPER_MODEL_PATH = 'D:\models\whisper-large-v3-turbo'
```

或一键启动传参：`.\启动客服.cmd -WhisperModelPath 'D:\models\whisper-large-v3-turbo'`。

### 9.2 切换 / 更换 FunASR 模型

1. 确认走 FunASR：默认就是（`configs\lid_asr.json` 的 `asr.backend=funasr`），也可显式 `-AsrBackend funasr`；切回 Whisper 用 `-AsrBackend whisper` 或 `$env:ASR_BACKEND='whisper'`。
2. 模型目录下必须有这些文件，缺一个就启动失败：

```text
Fun-ASR-MLT-Nano-2512\
├── configuration.json
├── config.yaml
├── model.pt
├── multilingual.tiktoken
└── Qwen3-0.6B\
    ├── config.json
    └── tokenizer.json
```

3. 换成自己微调的模型时，把完整导出包放在 `offical_code\FunAudioLLM\` 下与基线并列，然后改 [ai-service/configs/lid_asr.json](ai-service/configs/lid_asr.json) 里对应路由的 `path`（想让部分语种走微调模型，就在 `models` 里加一项、在 `routes` 里指过去，代码不用改）：

```json
"models": {
  "mlt-nano": { "path": "../../offical_code/FunAudioLLM/Fun-ASR-MLT-Nano-2512-ft-v1", "...": "..." }
}
```

4. 只想校验权重是不是你要的那份：

```powershell
Set-Location -LiteralPath $proj
Get-FileHash -Algorithm SHA256 -Path '..\..\offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512*\model.pt' |
    Format-List Path,Hash
```

5. 回退时把路径改回 `Fun-ASR-MLT-Nano-2512`，**并重启终端 A**——接口进程会缓存已加载的识别器，刷新浏览器不会换模型。

> **注意**：`Fun-ASR-MLT-Nano-2512\Qwen3-0.6B\` 是这个语音模型自带的分词器目录，必须跟着模型一起保留，不能删。

### 9.3 换回复模型

```powershell
ollama list                                   # 看已有哪些
ollama pull qwen3:8b                          # 需要更大的就拉
$env:OLLAMA_MODEL = 'qwen3:8b'; .\启动客服.cmd  # 一键启动时生效
```

手动启动则改终端 A 里的 `$env:OLLAMA_MODEL`。换完打开 <http://127.0.0.1:8000/ai/model/health> 确认 `status` 为 `UP`，再实际发一轮问题。

代码对 Ollama 的调用依赖这些参数：[main.py](ai-service/app/main.py) 使用 `/api/chat`、`think: false`、只含 `answer` 字段的 JSON 结构化输出，并做流式解析。新模型若不支持结构化输出，会报 `Invalid customer reply`，此时换回 `qwen3:4b`。

模型文件或推理接口架构变化（不是同一套加载方式）时，需要改 [asr.py](ai-service/app/asr.py)：`LocalASR.__init__` 的必需文件检查、`transcribe_samples` 的采样率/输入形状/输出解析；同时保持 `text`、`language_hint`、`audio_seconds`、`transcribe_ms`、`device` 这几个字段不变，否则 [asr_api.py](ai-service/app/asr_api.py)、[AiService.java](backend/customer-service-backend/src/main/java/com/customer/service/service/AiService.java) 和前端都会报错。

---

## 10. 目录结构

```text
MultiLanguageCustomerService\
├── ai-service\                        # Python 服务（FastAPI，8000）
│   ├── app\
│   │   ├── main.py                    # 健康检查、聊天/流式聊天、Ollama 调用
│   │   ├── asr.py                     # 识别封装（Whisper / FunASR），可命令行单独运行
│   │   ├── asr_api.py                 # /ai/asr/transcribe 上传转写接口
│   │   ├── asr_pool.py                # FunASR 模型池：按语种路由 + 实例缓存
│   │   ├── audio_utils.py             # 统一预处理（单声道 / 16 kHz / 限长 / 静音检查）
│   │   ├── config.py                  # 配置加载（JSON + 环境变量覆盖）
│   │   ├── lid\recognizer.py          # LID 推理封装（进程内单例）
│   │   ├── pipeline\                  # LID → 语种映射 → FunASR 路由编排；python -m app.pipeline
│   │   ├── intent.py                  # 七类意图的规则基线（八语）
│   │   ├── knowledge.py               # 业务指引与检索（8 语词条，15 语清单回退英文）
│   │   └── collection.py              # 自采语音清单检查工具
│   ├── configs\lid_asr.json           # LID 与路由的唯一配置（模型路径、15 语映射、阈值、兜底）
│   ├── tests\                         # 单元测试（unittest）
│   └── requirements.txt
├── backend\customer-service-backend\  # Java 服务（Spring Boot 4 / JDK 21，8080）
│   ├── src\main\java\...\controller\  # ChatController、AsrController、SystemController
│   ├── src\main\resources\application.yml   # 端口、数据库、AI 地址与超时
│   ├── mvnw.cmd                        # Maven Wrapper，无需另装 Maven
│   └── pom.xml
├── frontend\                          # 网页（Vue 3 + Vite + Element Plus，5173）
│   ├── src\App.vue                     # 主界面、录音、会话列表
│   ├── src\api\chat.js                 # 后端地址 http://127.0.0.1:8080/api
│   ├── src\uiLanguage.js               # 八种界面语言登记表
│   ├── src\locales\                    # 词条（zh/en/ja/ko/es/fr/de/ru.js；识别语种清单为 LID 15 类）
│   └── dist\                           # 执行 npm run build 后生成（构建产物，仓库不收录）
├── fairseq_lid\                        # LID 训练/推理代码与实验记录（checkpoints、runs、data_lid_aug 不入库）
│   ├── train_lid.py / eval_ckpt.py / infer_lid.py / prepare_lid_data.py
│   ├── fairseq_bootstrap.py            # Python 3.14 × fairseq 0.12 兼容垫片
│   └── README.md                       # 四组训练实验与结论
├── data\                               # 15 语种数据集（音频与清单不入库，仅 README.md 随仓库分发）
├── docs\                               # demo-audio 演示音频、records 联调记录、lid-asr-pipeline.md、document 报告
├── scripts\Start-Services.ps1          # 一键启动脚本
├── scripts\Stop-Services.ps1           # 一键退出脚本
├── 启动客服.cmd / 退出客服.cmd          # 双击入口，转调上面的 ps1
├── database\init.sql                   # 只创建库，表由 JPA 生成
├── collection\                          # 自采语音登记模板与说明
├── models\w2v_base_lid15_v2\            # 交付的 LID 权重目录（体积大，不入库，按文档本地放置）
├── AudioSpider\                         # 采集链路，独立仓库（yinhao0214/AudioSpider），本仓库不收录
├── README-项目总览.md                   # 全景说明：复现、训练、推理、日志位置
└── README.md                            # 本文件：零基础安装与排错手册
```

`docs\document\` 里是课程报告，`*.rar` / `*.docx` 是打包备份，**运行系统用不到**，都已在 `.gitignore` 中排除。

---

## 11. 接口与语种速查

浏览器只访问 Java 的 `/api`；Python 的 `/ai` 用于模型推理和独立调试。两层字段命名不同：网页发 `replyLanguage`，Python 收 `reply_language`。

| 请求 | 用途 | 备注 |
| --- | --- | --- |
| `POST /api/asr/transcribe` | 上传表单字段 `file`、`language`，返回识别文本与耗时 | 返回驼峰字段 `languageHint` 等 |
| `GET /api/chat/conversations` | 会话列表 | |
| `POST /api/chat/conversations` | 新建会话 | |
| `GET /api/chat/conversations/{id}/messages` | 读取历史消息 | |
| `DELETE /api/chat/conversations/{id}` | 删除会话及其全部消息 | 成功 204，不存在 404 |
| `POST /api/chat/conversations/{id}/messages` | 发送消息，等完整回复 | 请求体 `{content, replyLanguage}` |
| `POST /api/chat/conversations/{id}/messages/stream` | SSE 增量回复 | 事件 `delta` / `done` / `error` |
| `GET /ai/health`、`GET /ai/model/health` | 服务与回复模型状态 | |
| `POST /ai/intent` | 只看意图分类结果 | 便于标注与评估 |
| `POST /ai/knowledge/search` | 只看命中的业务指引 | 不传语种时返回中文 |
| `POST /ai/chat`、`POST /ai/chat/stream` | 回复（整段 / 流式） | |
| `POST /ai/asr/transcribe` | 同 Java 的转写，绕过 Java 用 | 下划线字段 |

**七类意图**（[intent.py](ai-service/app/intent.py)）：`tracking` 物流查询、`damaged_item` 商品损坏、`refund_request` 申请退款、`refund_status` 退款进度、`return_item` 退货、`history_recall` 回忆前文、`unknown` 无法归类。

**八种语种**同一套代码贯穿前端词条、Java 校验、意图规则、知识条目，新增语种这四处要同时补齐：

| 代码 | 界面名称 | 界面词条 | 意图规则 | 知识条目 | 识别语种提示 |
| --- | --- | --- | --- | --- | --- |
| `zh` | 简体中文 | 有 | 有 | 有 | 有 |
| `en` | English | 有 | 有 | 有 | 有 |
| `ja` | 日本語 | 有 | 有 | 有 | 有 |
| `ko` | 한국어 | 有 | 有 | 有 | 无提示，自动判别 |
| `es` | Español | 有 | 有 | 有 | 无提示，自动判别 |
| `fr` | Français | 有 | 有 | 有 | 无提示，自动判别 |
| `de` | Deutsch | 有 | 有 | 有 | 无提示，自动判别 |
| `ru` | Русский | 有 | 有 | 有 | 无提示，自动判别 |

`auto`、`zh`、`en`、`ja`、`ko`、`es`、`fr`、`de`、`ru` 都是合法的识别语种取值。响应里的 `languageHint` 只是**回传你选的值**，不是独立的语种判别结果。Whisper 后端支持这八种显式提示；FunASR 只对中/英/日给显式提示，其余语种走自动识别。

界面词条在 [src/locales](frontend/src/locales) 下按语种分文件，新增语言加一个文件并在 [index.js](frontend/src/locales/index.js)、[uiLanguage.js](frontend/src/uiLanguage.js) 登记。

---

## 12. 数据、隐私与已知限制

- **演示音频**在 [docs/demo-audio](docs/demo-audio)，转写基线记录在同目录 `transcripts.json`；`docs\records\` 里是各阶段联调记录（含一条完整语音链路的时间线与截图），可作为别人复现时的对照。
- **数据来源**：训练/评测用的公开语音数据来自 ModelScope 公开数据集，各语种各取 100 条、按 9:1 划分训练与测试。本仓库还带一份自采 15 语种数据集说明（186 条片段 / 77.3 分钟 / 33 档播客），见 [data/README.md](data/README.md)；音频本体不入库。Fairseq / FunASR / Whisper 三个方向的微调仅用于实验展示，**实际运行不使用微调模型**（LID 用的 `models\w2v_base_lid15_v2` 是交付权重，需自行放置）。
- **自采数据**：如需自己录音，按 [collection/README.md](collection/README.md) 建 `collection/private/manifest.csv`，务必先取得授权、脱敏，原始授权书不要放进项目。
- **隐私**：系统只在本机跑，但没有账号体系，数据库也是明文。**不要录入真实姓名、订单号、手机号、密码或验证码**。
- **并发**：语音识别在同一把锁内串行复用一份权重，多人同时上传会排队。
- **已知小问题**：`ai-service\tests` 里的测试可按文件单独运行，例如：
  ```powershell
  Set-Location -LiteralPath "$proj\ai-service"
  python -m unittest tests/test_intent.py tests/test_knowledge.py
  ```
  （`test_asr_api.py` 在 pydantic 2.14 下曾有两个用例因测试桩没给模型名字符串而失败，已在 `asr_api.py` 里做字符串强转修掉，现在 `discover` 全绿。）

---

## 13. 语种识别（LID）+ FunASR 模型路由（新增）

现在上传音频不必再手动选语种：`language=auto` 会**先做语种识别，再按语种路由到对应的 FunASR 模型**，返回结构和耗时都能看到。

```text
音频 → 统一 16 kHz 单声道 → LID（15 类，5s 窗/1s 跳）→ 语种映射 → FunASR 模型路由 → 识别文本
                                        ↓ 低置信度
                                   兜底到中文并打 WARNING
```

常用命令（在 `ai-service` 目录下）：

```powershell
python -m app.pipeline ..\docs\demo-audio\zh-tracking.wav          # 自动判语种
python -m app.pipeline ..\docs\demo-audio\en-damage.wav --verbose  # 带详细日志
python -m app.pipeline a.wav --language en --json-only             # 指定语种、只出 JSON
```

- 配置只有一个文件：`ai-service\configs\lid_asr.json`（模型路径、15 语种映射、路由表、阈值、兜底语种），也能用环境变量覆盖。
- 主后端是 FunASR `Fun-ASR-MLT-Nano-2512`（31 语种，覆盖 LID 全部 15 类），Whisper 保留为兜底。
- 本地已补下 `model.pt`（约 1.9 GB，此前只有 107 MB 的未完成文件）；模型缺失时会自动降级到 Whisper 并记录原因。
- 单次调用 0.5～1.2 秒（冷启动约 30～40 秒），模型实例缓存复用，`load_ms=0` 表示命中缓存。

细节（文件清单、配置项、新增语种、兜底规则、已知精度限制）见 **[docs/lid-asr-pipeline.md](docs/lid-asr-pipeline.md)**。

