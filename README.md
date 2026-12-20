# 多语言智能语音客服系统

**MultiLanguageCustomerService** 是一个以本地 FunASR 短语音识别为核心的课程项目。用户可以用中文、英语或日语录音，或上传音频，核对转写文字后再发送。客服模块按问题检索本地业务指引，由 Ollama 中的 Qwen3-4B 生成文字回复。识别语种与回复语言可以分别选择。

[一键启动](#一键启动) · [一键退出](#一键退出) · [手动启动](#本机启动) · [首次配置](#首次配置) · [验证语音链路](#验证语音链路) · [更换本地语音模型](#更换本地语音模型) · [常见问题](#常见问题) · [实验与记录](#实验与记录)

| 使用目的 | 从哪里开始 |
| --- | --- |
| 服务已经运行，想直接体验 | 打开 [智能客服工作台](http://127.0.0.1:5173/)，上传 [中文物流录音](docs/demo-audio/zh-tracking.wav) |
| 重启电脑后恢复演示 | 双击项目根目录的 [启动客服.cmd](启动客服.cmd) |
| 结束演示，关停五项服务 | 双击项目根目录的 [退出客服.cmd](退出客服.cmd) |
| 只跑语音识别 | 使用 [单独转写](#单独转写)，无需启动数据库和客服模块 |
| 在另一台电脑部署 | 先查阅 [首次配置](#首次配置)，带齐项目外的源码和模型资源 |

## 一键启动

在 Windows 文件资源管理器中打开本项目，双击 **[启动客服.cmd](启动客服.cmd)**。等待五项检查完成，默认浏览器会打开 [智能客服工作台](http://127.0.0.1:5173/)。使用这个地址可以避开本机 IPv6 的同端口网页。

1. 启动器依次检查 MySQL、Ollama、FastAPI、Spring Boot 和 Vue，复用已有服务。MySQL80 停止时，Windows 可能要求管理员授权。
2. 后台使用本机 SDXX 环境和项目 Maven Wrapper，优先用 Vite 启动网页。缺少 Vite 或 Node.js 时尝试使用已构建的 `frontend/dist`。关闭启动窗口后服务继续运行。
3. 进入页面后上传示例或录音。FunASR 首次收到音频时才加载权重。启动器只检查服务和回复模型可用性，不会自动录音、发消息或下载语音权重。

首次在新电脑上运行，请先完成 [环境配置和建表](#首次配置)。启动器采用 `validate` 模式核对已有表结构。脚本默认使用 `D:\Anaconda\envs\SDXX` 和 `MySQL80`。若本机不同，修改 [PowerShell 启动脚本](scripts/Start-Services.ps1) 开头的 `PythonHome` 和 `MySqlService` 默认值。更换模型或修改代码后，需要先停止相应旧服务，再双击启动，避免复用旧进程。

如启动失败，保留窗口里的报错提示。在资源管理器地址栏输入 `%LOCALAPPDATA%\MultiLanguageCustomerService\logs`，按时间找到对应服务的 `.out.log` 和 `.err.log`。已运行的服务沿用原来的日志。排查后可重新双击启动。

从项目根目录运行以下命令可启动服务并跳过自动打开浏览器。

```powershell
.\启动客服.cmd -NoBrowser
```

## 一键退出

等录音、转写和回复结束，再双击 **[退出客服.cmd](退出客服.cmd)**。脚本依次停止 Vue、Spring Boot、FastAPI（释放 FunASR 占用的资源）、Ollama 和 MySQL80。浏览器标签页可自行关闭。

**默认退出也会关闭原先就在运行的 Ollama 托盘程序和 MySQL80。** 其他依赖它们的应用会断开连接。Windows 可能要求授权停止 MySQL80，拒绝后请查看窗口中的提示。已有聊天记录和模型文件会保留。

在项目根目录打开 PowerShell，可按需选择以下命令。

| 命令 | 作用 |
| --- | --- |
| `.\退出客服.cmd -Preview` | 只列出识别到的服务及进程编号，不关停 |
| `.\退出客服.cmd -ProjectOnly` | 只关前端、Java 和 Python，保留共享的 Ollama 与 MySQL |
| `.\退出客服.cmd` | 与双击相同，关停全部五项服务 |

[退出脚本](scripts/Stop-Services.ps1) 会核对端口、进程和服务身份。已经停止的服务会跳过，无法确认归属时保留进程并提示。若电脑上的 MySQL 服务名不同，请同步修改启动和退出脚本中的 `MySqlService`。下次使用时再次双击 [启动客服.cmd](启动客服.cmd)。

## 项目结构

```text
浏览器录音或上传 → Spring Boot → FastAPI → 本地 FunASR → 文字回填到输入框
用户核对并发送   → Spring Boot → 意图识别与知识检索 → Ollama → 流式文字回复
                         └──→ MySQL 保存会话和消息，供刷新后查看
```

语音在录音结束或文件上传后整段识别，流式显示的是客服回复。当前页面没有语音播报功能。业务指引为演示内容，系统无法查询或修改真实订单。建议仅在本机使用，避免录入真实个人资料、密码或验证码。

```text
Final_exam/
├── offical_code/                        # 实际目录名保留了这个拼写
│   ├── FunASR-main/funasr/              # 本地识别框架
│   ├── FunAudioLLM/
│   │   └── Fun-ASR-MLT-Nano-2512/       # 当前语音模型
│   └── example/                          # zh.mp3、en.mp3、ja.mp3 等
└── Projects/
    └── MultiLanguageCustomerService/     # 项目根目录，即本文件所在目录
        ├── ai-service/                   # FastAPI、语音识别、意图、知识库与回复
        ├── backend/customer-service-backend/  # Spring Boot、数据库访问与接口转发
        ├── frontend/                     # Vue 3、Vite、录音与聊天界面
        ├── database/init.sql             # 创建 customer_service 数据库
        ├── collection/                   # 自采语音登记说明和模板
        ├── docs/                         # 联调记录、截图与合成演示音频
        └── models/                       # 预留目录，当前加载器不从此处读取
```

[语音加载代码](ai-service/app/asr.py) 由文件位置向上定位到 `Final_exam`，再读取 `offical_code`。复制项目时保留上面的相对位置。若必须另放资源，修改 `RESOURCES` 为实际资源根目录，例如 `Path(r"D:\speech\offical_code")`。

## 本机启动

以下命令适用于 Windows PowerShell。**每个新终端先进入项目根目录**，换电脑后按实际位置替换路径。已在运行的服务可直接复用。首次搭建请先完成 [首次配置](#首次配置)。

```powershell
Set-Location -LiteralPath 'E:\DOCUMENT\shcool_class\SDXX_theory_class\Final_exam\Projects\MultiLanguageCustomerService'
```

### 1. 确认 MySQL 和 Ollama

```powershell
Get-Service -Name MySQL80
Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' | Select-Object -ExpandProperty models | Select-Object name
```

本机数据库服务名为 `MySQL80`。若已停止，在管理员 PowerShell 运行 `Start-Service -Name MySQL80`。其他电脑可用 `Get-Service -Name '*mysql*'` 查实际名称。若 11434 无响应，先从开始菜单打开 Ollama，再确认列表有 `qwen3:4b`。缺少模型时见 [首次配置](#首次配置)。

### 2. 终端 A 启动语音与客服服务

```powershell
Set-Location .\ai-service
$sdxx = 'D:\Anaconda\envs\SDXX'
$env:Path = "$sdxx;$sdxx\Library\bin;$sdxx\Scripts;$env:Path"
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONPATH = $null
$env:NO_PROXY = 'localhost,127.0.0.1,::1'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = 'qwen3:4b'
& "$sdxx\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

换环境时修改 `$sdxx`。保持单进程，避免每个进程各自加载一份权重。等待 `Application startup complete`，此时可以访问 [接口文档](http://127.0.0.1:8000/docs)。FunASR 在第一次收到有效音频时加载，后续请求复用。

### 3. 终端 B 启动 Java 后端

```powershell
Set-Location .\backend\customer-service-backend
$env:SERVER_ADDRESS = '127.0.0.1'
$env:SPRING_JPA_HIBERNATE_DDL_AUTO = 'validate'
.\mvnw.cmd spring-boot:run
```

本机已有表结构，`validate` 只核对表结构。**空库首次启动**请将上面的 `'validate'` 改成 `'update'` 让 JPA 建表。若数据库账号不同，请先在同一终端设置 [数据库连接](#数据库连接)。等 [后端健康检查](http://127.0.0.1:8080/actuator/health) 返回 `UP` 后再打开页面。

### 4. 终端 C 启动网页

```powershell
Set-Location .\frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

访问 **[http://127.0.0.1:5173/](http://127.0.0.1:5173/)**。Java 同时允许来自 `http://localhost:5173` 的网页请求。端口占用时先检查已有页面，避免自动换到 5174 后出现跨域错误。

如需使用已构建页面，可在 `frontend` 目录执行 `npm.cmd run build` 后运行 `python -m http.server 5173 --bind 127.0.0.1 --directory dist`。两种前端启动方式任选一种。修改前端源码后，静态页面需要重新构建。

**停止与重启**　对以上前台启动的服务，依次在 C、B、A 按 `Ctrl+C`。修改语音模型路径或 Ollama 配置时，只需重启 A。若服务由其他窗口或后台进程启动，可用下列命令查所属进程，在任务管理器核对进程路径与命令行后，只停止本项目对应的进程。

```powershell
Get-NetTCPConnection -State Listen -LocalPort 5173,8080,8000,11434,3306 |
    Select-Object LocalAddress,LocalPort,OwningProcess
```

## 首次配置

| 组件 | 项目依据与准备工作 |
| --- | --- |
| Java | [pom.xml](backend/customer-service-backend/pom.xml) 指定 JDK 21。设置 `JAVA_HOME` 并使用随项目提供的 `mvnw.cmd` |
| MySQL | 本机使用 MySQL 8，端口 3306，库名 `customer_service` |
| Python | 本机使用 Conda 环境 `SDXX`，Python 3.14、FunASR 1.4.29。语音模型支持自动选择 CUDA 或 CPU |
| 前端 | 本机 Node.js 26.3.0。当前 Vite 的 Node 版本范围为 `^20.19.0` 或 `>=22.12.0`，依赖见 [package.json](frontend/package.json) |
| Ollama | 本机使用 `qwen3:4b` 生成客服回复。只做语音识别时可跳过 |

安装依赖、首次下载 Maven 组件和获取缺失的模型可能需要联网。备齐依赖与本地权重后，语音推理使用本地路径。下列安装操作只用于新环境，已运行正常的 `SDXX` 环境可以跳过。

### Python 和前端依赖

在配置了 Conda 的 PowerShell 中，从项目根目录执行。以下以 CPU 环境为例。若要用 NVIDIA GPU，请将安装 `torch torchaudio` 的一行换成适配本机驱动的同一套 CUDA 版安装命令，避免混装不同构建。

```powershell
conda create -n SDXX python=3.14
conda activate SDXX
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r .\ai-service\requirements.txt
python -m pip install -e ..\..\offical_code\FunASR-main
python -c "import sys, torch, torchaudio; print(sys.executable); print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
Set-Location .\frontend
npm.cmd ci
```

[requirements.txt](ai-service/requirements.txt) 只覆盖服务和基础音频依赖。还需准备本地 FunASR 源码、语音权重、PyTorch 和 torchaudio。新环境的 Python 包未全部锁定版本，安装后请用下方示例确认能识别音频。终端 A 的 `$sdxx` 应填写上面输出的 `python.exe` 所在目录。

### 数据库连接

先启动 MySQL。从项目根目录运行以下命令，按提示输入有建库权限的账号密码。

```powershell
mysql.exe -u root -p --execute="source database/init.sql"
```

[初始化脚本](database/init.sql) 只创建数据库。空库的 `conversation` 和 `chat_message` 表由终端 B 首次以 `update` 启动时创建。已有重要数据时，先备份再变更表结构。

[application.yml](backend/customer-service-backend/src/main/resources/application.yml) 包含本地连接配置。使用自己的数据库时，在终端 B 启动之前运行下列命令，输入有该库权限的账号。不要把真实密码写进 README 或提交到仓库。共享项目之前，请清理配置文件中已有的本机凭据。

```powershell
$cred = Get-Credential -Message '输入本机 MySQL 账号和密码'
$env:SPRING_DATASOURCE_USERNAME = $cred.UserName
$env:SPRING_DATASOURCE_PASSWORD = $cred.GetNetworkCredential().Password
$env:SPRING_DATASOURCE_URL = 'jdbc:mysql://localhost:3306/customer_service?useUnicode=true&characterEncoding=utf8&serverTimezone=Asia/Shanghai'
```

### 准备本地回复模型

在已安装 Ollama 的终端中执行。若 `ollama.exe` 已在 PATH 中，可直接使用 `ollama list`。仅当缺少该标签且允许联网时执行下载命令。

```powershell
$ollama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
& $ollama list
# 缺少模型时取消下一行注释
# & $ollama pull qwen3:4b
```

## 验证语音链路

### 单独转写

只需要配置好的 Python 环境和本地语音资源。在已激活 `SDXX` 的终端中，从项目根目录执行。命令行会单独加载模型，显存紧张时请先停止终端 A，或直接使用下一节的 HTTP 接口。

```powershell
Set-Location .\ai-service
python -m app.asr --language zh --device auto ..\docs\demo-audio\zh-tracking.wav
```

输出中查看 `model`、`device`、`load_ms` 和 `results[0].text`。省略音频文件并使用 `python -m app.asr` 可依次转写 `offical_code/example` 下的中、英、日示例。`--device cpu` 可用于排查 GPU 问题，该参数只作用于这次命令行调用。

### 检查服务与实际转写

在新终端进入项目根目录，按顺序检查。前两项分别确认 Python 服务和 Ollama 回复模型，**都不会加载 FunASR**。

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/ai/health'
Invoke-RestMethod 'http://127.0.0.1:8000/ai/model/health'
Invoke-RestMethod 'http://127.0.0.1:8080/actuator/health' | Select-Object status

curl.exe -sS -F "file=@docs/demo-audio/zh-tracking.wav" -F "language=zh" "http://127.0.0.1:8080/api/asr/transcribe"
```

| 检查位置 | 如何判断 |
| --- | --- |
| Python 和 Java | 两个服务的 `status` 均为 `UP` |
| Ollama | 查看响应体中的 `status` 和 `model`。若为 `MODEL_NOT_FOUND`，按 `available_models` 核对标签 |
| 语音接口 | `text` 应表达“请问我在哪里可以查看订单的物流进度？”，`model` 为当前模型目录名，`device` 为 `cuda` 或 `cpu` |
| 加载时间 | 首次调用的 `loadMs` 包含权重加载时间。再次请求通常为 0，单次推理看 `transcribeMs` |

本机曾测得首次加载约 110 秒。演示前可以先发一次上面的音频请求预热。此请求只转写音频，不发送聊天消息。若需要绕过 Java 定位问题，将最后一行地址换成 `http://127.0.0.1:8000/ai/asr/transcribe`，Python 原始字段为 `load_ms`、`transcribe_ms` 和 `language_hint`。

### 网页演示

1. 打开 [工作台](http://127.0.0.1:5173/)，新建会话。右上角选择“界面与回复语言”，输入框旁选择“识别语种”。
2. 允许浏览器使用麦克风，点击“开始录音”，说完后停止。也可直接选择下表中的文件。
3. 核对输入框中的识别文本。测试原始识别效果时保留原文，并记录错字。点击“发送消息”或按 `Ctrl+Enter`。
4. 确认回复逐步显示。刷新后重新打开该会话，检查问题和回复是否完整。

| 演示音频 | 识别语种 | 回复语言示例 | 预期业务主题 |
| --- | --- | --- | --- |
| [物流进度](docs/demo-audio/zh-tracking.wav) | 中文 | 中文 | 查询订单物流 |
| [商品损坏](docs/demo-audio/en-damage.wav) | 英语 | 英语 | 损坏商品的退款与售后 |
| [退款到账](docs/demo-audio/zh-status.wav) | 中文 | 日语 | 查询退款进度 |

上传支持 WAV、MP3，单声道或双声道，每段不超过 30 秒、10 MiB。建议用 16 kHz 单声道 WAV。服务端会合并声道并按需重采样至 16 kHz。`auto`、`zh`、`en`、`ja` 是识别提示，响应中的 `languageHint` 回传所选值，不能作为独立语种分类的结果。

## 更换本地语音模型

语音模型与回复模型分别管理。`Fun-ASR-MLT-Nano-2512/Qwen3-0.6B/` 是当前语音模型依赖的配置和分词器目录，须随语音模型保留。Ollama 中的 `qwen3:4b` 负责客服回答，本项目不对它微调。

### 同一架构的微调模型

以下以未来导出的 `Fun-ASR-MLT-Nano-2512-ft-v1` 为例。这个目录名仅作示范，当前基线仍为 `Fun-ASR-MLT-Nano-2512`。

1. **保留原模型**。在 `offical_code/FunAudioLLM/` 下新建与基线并列的版本目录，放入可信来源、可独立推理的完整导出包。保留配套的配置、词表和所有依赖。若训练只输出增量权重、LoRA 适配器或训练状态，须先按该训练流程合并或导出，不能直接改名为 `model.pt`。
2. **检查文件与引用**。当前 [LocalASR](ai-service/app/asr.py) 初始化前至少检查以下文件。确认 `configuration.json` 的 `file_path_metas` 与实际文件名一致，`config.yaml` 与模型架构、词表匹配。文件存在只表示通过路径检查。

```text
Fun-ASR-MLT-Nano-2512-ft-v1/
├── configuration.json
├── config.yaml
├── model.pt
├── multilingual.tiktoken
└── Qwen3-0.6B/
    ├── config.json
    └── tokenizer.json
```

3. **切换路径**。先停止终端 A，在 [ai-service/app/asr.py](ai-service/app/asr.py) 顶部找到 `MODEL = ...`，只替换这一行，保留原来的 `RESOURCES` 和 `FUNASR`。

```python
MODEL = RESOURCES / "FunAudioLLM" / "Fun-ASR-MLT-Nano-2512-ft-v1"
```

4. **核对权重并验证**。可在项目根目录执行下列命令，记录两个权重文件的 SHA-256，和导出时的记录核对。再按 [单独转写](#单独转写) 用同一段音频检查模型输出，并查看是否有权重缺失或形状不匹配的警告。

```powershell
Get-FileHash -Algorithm SHA256 -Path '..\..\offical_code\FunAudioLLM\Fun-ASR-MLT-Nano-2512*\model.pt' |
    Format-List Path,Hash
```

5. **重启并验收**。重新启动终端 A，重复 [服务与转写检查](#检查服务与实际转写)。确认 `model` 显示新目录名，`text` 有效，网页输入框收到相同内容，发送和刷新正常。目录名来自 `MODEL.name`，权重版本以文件哈希和导出记录为准。
6. **需要回退时**，把路径恢复为下方原值，再重启终端 A 并复测相同音频。运行中的 [语音接口](ai-service/app/asr_api.py) 会缓存识别器，只刷新浏览器无法切换权重。

```python
MODEL = RESOURCES / "FunAudioLLM" / "Fun-ASR-MLT-Nano-2512"
```

当前代码直接读取 `MODEL` 常量，尚未提供 `ASR_MODEL_PATH` 环境变量。修改 `OLLAMA_MODEL` 不会改变语音模型。

### 更换为其他架构

模型文件布局或推理接口变化时，需要适配 [asr.py](ai-service/app/asr.py)。建议先完成以下三项，再接回网页。

- 在 `LocalASR.__init__` 更新必需文件检查、模型初始化、设备与精度参数。保持本地加载，避免依赖运行时下载。
- 在 `transcribe_samples` 按新模型要求调整采样率、语种参数、输入形状及输出解析。当前实现使用 `generate(...)` 并读取 `result[0]["text"]`。
- 保留 `text`、`language_hint`、`audio_seconds`、`transcribe_ms` 和识别器的 `device`。接口层补齐 `load_ms`、`model`。若扩展语种，同步调整 [Python 接口](ai-service/app/asr_api.py)、[Java 校验](backend/customer-service-backend/src/main/java/com/customer/service/service/AiService.java) 和 [前端语种选择](frontend/src/components/VoiceInput.vue)。

### 可选更换客服回复模型

用 `ollama list` 找到已安装模型的完整名称和标签，在终端 A 启动命令中替换 `$env:OLLAMA_MODEL = 'qwen3:4b'` 的值，再启动 Python 服务。默认地址为 `http://127.0.0.1:11434`。查看 [回复模型状态](http://127.0.0.1:8000/ai/model/health)，并实际发送一轮问题。

[回复生成代码](ai-service/app/main.py) 使用 Ollama `/api/chat`、`think: false` 和只包含 `answer` 的 JSON 结构化输出，还会处理流式响应。换模型后须确认这些参数受支持，能正常完成三语回复。若失败，恢复 `qwen3:4b` 并重启 A。

## 常见问题

| 现象 | 优先检查 |
| --- | --- |
| 端口占用，页面提示跨域 | 查看端口所属进程。确保网页地址为 `http://127.0.0.1:5173/`，[前端请求地址](frontend/src/api/chat.js) 默认为 `http://127.0.0.1:8080/api` |
| Java 启动时提示数据库不存在或缺表 | 确认连接的是正确的 MySQL 实例和库。空库先运行初始化脚本，再以 `update` 建表 |
| 语音接口报 503，文字聊天正常 | 查看终端 A 的第一条异常。核对 `offical_code` 拼写、权重文件、本地框架路径和当前 Python 环境 |
| 语音识别超时 | 先向 8000 端口直传一段短音频预热。Java 默认读取超时 190 秒，前端上传超时 205 秒。调整 `AI_READ_TIMEOUT` 时同时核对前端超时 |
| 识别慢或显存不足 | 查看 `device`，避免同时启动多份服务和命令行模型。可先用 `--device cpu` 单独转写，区分模型与 GPU 问题 |
| 麦克风无法使用或上传报 413、422 | 允许浏览器和系统麦克风权限。用示例音频排查，检查文件实际格式、时长、大小、采样率和是否静音 |
| 转写正常但发送失败 | 检查 Ollama 服务、标签和回复格式。若 Java 连不上 Python，核对后端的 `AI_BASE_URL`，默认值是 `http://127.0.0.1:8000` |

## 业务接口与意图规则

浏览器调用 Java 的 `/api` 接口。Python 的 `/ai` 接口用于模型推理和独立调试。两层的字段命名不同，网页发送 `replyLanguage`，Python 接收 `reply_language`。

| 请求 | 用途 |
| --- | --- |
| `POST /api/asr/transcribe` | 上传表单字段 `file` 和 `language`，返回识别文本和耗时 |
| `GET /api/chat/conversations`、`POST /api/chat/conversations` | 读取会话列表、创建会话 |
| `GET /api/chat/conversations/{id}/messages` | 读取历史消息 |
| `POST /api/chat/conversations/{id}/messages` | 发送消息并等待完整回复 |
| `POST /api/chat/conversations/{id}/messages/stream` | 以 SSE 方式接收增量回复 |

### 第 10.1 步 · 多语言意图识别

Python 服务提供独立的 `POST /ai/intent` 接口。它接收文本或语音转写结果，使用中、英、日三语规则预测一个主要意图。调用该接口不会请求大模型或写入聊天记录。

请求示例

```json
{
  "message": "那要多久？",
  "history": [
    {"role": "user", "content": "How do I request a refund?"},
    {"role": "assistant", "content": "Open the order details to request a refund."}
  ]
}
```

预期结果

```json
{"intent": "refund_status", "source": "history", "method": "rules_v1"}
```

| 意图 | 含义 |
| --- | --- |
| history_recall | 询问自己之前提到的内容 |
| refund_status | 查询退款进度或到账时间 |
| return_item | 询问退货、寄回商品 |
| damaged_item | 商品损坏售后，包括因损坏申请退款 |
| refund_request | 申请退款 |
| tracking | 物流、配送或发货查询 |
| unknown | 规则未能判断 |

多条规则同时命中时，按表格从上到下优先匹配。来源 `current` 表示当前问题已明确意图，`history` 表示简短追问借用了上一轮用户问题，`fallback` 表示未识别。可选字段 `reply_language` 不参与分类。

这是初始规则基线。人工编写的测试样例仅用于检查功能，自采语料和微调前后对比评测需单独准备。

### 第 10.2 步 · 三语业务知识检索

`POST /ai/knowledge/search` 接收与意图识别接口相同的请求。可选的 `reply_language` 决定返回哪种语言的知识条目，支持 `zh`、`en`、`ja`，省略时默认中文。只在这个检索接口使用该默认值。

服务根据主要意图查找对应的物流、商品损坏、退款申请、退款进度或退货指引。结果中的 `classification` 保留意图和判断依据，`article` 提供条目编号、语言、正文和来源。历史回忆和未知问题返回 `article: null`。

条目来源标记为 `project_demo`，由项目原有客服提示扩写成演示内容，不代表真实平台规则，也不计入自采数据。

### 第 10.3 步 · 聊天回复使用业务知识

`POST /ai/chat` 和 `POST /ai/chat/stream` 在本地调用同一套意图识别和检索逻辑。两者只将当前命中的一条业务指引加入模型的系统提示。历史回忆和未知问题不附加业务条目。用户原文和会话历史仍按原有角色发送。

界面指定的 `reply_language` 同时决定指引和回复的语言。旧客户端省略这个字段时，服务根据当前问题中的日语假名、汉字和英文字母估计指引语种，保留原有的自动回复语言指令。短句、混合语种或全汉字日语可能导致估计偏差。

2026-12-18 使用本地 Qwen3 4B 完成 [30 个问答用例](docs/step10-3-model-20261218-140737.json) 和 [四轮浏览器联调](docs/step10-3-web-20261218-162858.json)。这些人工设计的用例用于功能回归，不能替代独立评测集。浏览器测试使用项目示例音频，转写后补充了自提点和到达时间。

## 实验与记录

2026-12-18 的 [语音联调报告](docs/voice-chain-20261218-202931.json) 记录了 24 项检查和 3 轮对话，含浏览器录音、文件上传、原始转写、知识命中、流式显示、刷新恢复与 MySQL 逐条核对。测试使用虚拟麦克风与合成音频，三轮转写约为 1.48～2.50 秒。日语示例另做了 [独立转写](docs/demo-audio/transcripts.json)。这些结果仅代表该次运行，未覆盖真人麦克风和复杂噪声场景。

[查看工作台截图](docs/voice-chain-20261218-202931.png) · [查看演示音频](docs/demo-audio/)

### 第 11 步 · 自采语音与标注

由使用者按 [采集说明](collection/README.md) 复制 [登记表模板](collection/manifest.template.csv)，在取得授权、完成脱敏后登记真实录音。保留人工逐字校对的参考转写，区分原始录音、合成音频、公开样本与扩写数据。登记检查工具只读取指定的本地登记表和关联音频，不连接聊天数据库。该阶段的采集与检查待自行执行。

### 第 12 步 · FunASR 微调与对比

由使用者自行完成训练和评测。先为录音补充匿名说话人编号，按说话人、会话和原始样本分组划分训练、验证、测试集，保留独立测试集。记录基线模型、权重哈希、设备、语种提示和文本规范化方式。完成微调并导出兼容模型后，按 [更换本地语音模型](#更换本地语音模型) 切换，在同一批音频和相同条件下比较。

| 比较项 | 记录方式 |
| --- | --- |
| 中文、日语识别 | 分语种统计字符错误率 CER，按字符计算替换、删除和插入总数除以参考字符总数 |
| 英语识别 | 统计词错误率 WER，按单词计算替换、删除和插入总数除以参考单词总数 |
| 推理速度 | 分别报告冷启动和预热后转写耗时，可用转写秒数除以音频秒数得到实时率 RTF |
| 业务影响 | 对比物流、退款、商品损坏等关键词的误识别和意图命中情况，保持知识库与回复模型不变 |

评测使用用户编辑前的原始识别结果。现有联调报告只能证明示例流程可用，未给出微调增益或独立测试集准确率。
