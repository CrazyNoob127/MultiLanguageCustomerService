# Windows PowerShell 5.1. Only the MySQL service start may need elevation.
[CmdletBinding()]
param(
    [switch]$NoBrowser,
    [string]$PythonHome = 'D:\Anaconda\envs\SDXX',
    [ValidateSet('whisper', 'funasr')]
    [string]$AsrBackend = 'whisper',
    [string]$WhisperModelPath = 'C:\Users\ZLY\.cache\huggingface\hub\models--openai--whisper-large-v3-turbo',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')]
    [string]$MySqlService = 'MySQL80'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$logDir = Join-Path $env:LOCALAPPDATA 'MultiLanguageCustomerService\logs'
$runId = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$python = Join-Path $PythonHome 'python.exe'
$webUrl = 'http://127.0.0.1:5173/'
$mutex = [System.Threading.Mutex]::new($false, 'Local\MultiLanguageCustomerService-Startup')
$locked = $false
$http = $null

function Test-LocalPort([int]$Port) {
    $client = [System.Net.Sockets.TcpClient]::new()
    try {
        $task = $client.ConnectAsync('127.0.0.1', $Port)
        return ($task.Wait(1200) -and $client.Connected)
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

function Get-LocalText([string]$Url) {
    return $http.GetStringAsync($Url).GetAwaiter().GetResult()
}

function Start-LocalProcess([string]$Name, [string]$File, [string]$Arguments, [string]$Folder) {
    $prefix = Join-Path $logDir "$runId-$Name"
    $options = @{
        FilePath = $File
        ArgumentList = $Arguments
        WorkingDirectory = $Folder
        WindowStyle = 'Hidden'
        RedirectStandardOutput = "$prefix.out.log"
        RedirectStandardError = "$prefix.err.log"
        PassThru = $true
    }
    $child = Start-Process @options
    Write-Host "  已启动进程 $($child.Id)，日志 $prefix.*.log"
    return $child
}

function Start-ProjectComponent {
    param([string]$Name, [int]$Port, [scriptblock]$Ready, [scriptblock]$Launch, [int]$Seconds)
    Write-Host $Name -ForegroundColor Cyan
    $child = $null
    if (Test-LocalPort $Port) {
        Write-Host "  端口 $Port 已在使用，正在确认现有服务。"
        $Seconds = 15
    } else {
        $child = & $Launch
    }
    $deadline = [DateTime]::UtcNow.AddSeconds($Seconds)
    $detail = '返回的内容与本项目不匹配'
    do {
        try {
            if (& $Ready) {
                Write-Host "  就绪  $Port" -ForegroundColor Green
                return
            }
            $detail = '返回的内容与本项目不匹配'
        } catch {
            $detail = $_.Exception.Message
        }
        if ($null -ne $child -and $child.HasExited) {
            throw "$Name 进程已退出，退出码 $($child.ExitCode)。请检查对应日志。"
        }
        Start-Sleep -Milliseconds 750
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "$Name 未就绪。请检查端口 $Port 所属进程及日志。$detail"
}

function Start-Database {
    $service = Get-Service -Name $MySqlService -ErrorAction SilentlyContinue
    if (!$service) { throw "找不到 MySQL 服务 $MySqlService，请核对服务名。" }
    if ($service.Status -eq 'Stopped') {
        try {
            Start-Service -Name $MySqlService
        } catch {
            Write-Host "  启动 $MySqlService 需要管理员权限，请确认 Windows 提示。"
            $command = "Start-Service -Name '$MySqlService' -ErrorAction Stop"
            $elevated = Start-Process -FilePath "$PSHOME\powershell.exe" -Verb RunAs -WindowStyle Hidden -Wait -PassThru -ArgumentList "-NoProfile -Command $command"
            if ($elevated.ExitCode -ne 0) { throw "启动 $MySqlService 失败，请检查 Windows 服务。" }
        }
    }
    $service.WaitForStatus('Running', [TimeSpan]::FromSeconds(30))
}

try {
    try { $locked = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (!$locked) {
        Write-Host '已有启动窗口正在工作，请等待它完成。'
        exit 0
    }
    Add-Type -AssemblyName System.Net.Http
    $handler = New-Object System.Net.Http.HttpClientHandler
    $handler.UseProxy = $false
    $handler.AllowAutoRedirect = $false
    $http = [System.Net.Http.HttpClient]::new($handler)
    $http.Timeout = [TimeSpan]::FromSeconds(7)
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    Write-Host "多语言智能语音客服    日志目录 $logDir"

    Start-ProjectComponent '[1/5] MySQL' 3306 {
        Test-LocalPort 3306
    } {
        Start-Database
    } 30

    Start-ProjectComponent '[2/5] Ollama' 11434 {
        $tags = Get-LocalText 'http://127.0.0.1:11434/api/tags' | ConvertFrom-Json
        $null -ne $tags.PSObject.Properties['models']
    } {
        $exe = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
        if (!(Test-Path -LiteralPath $exe)) {
            $exe = (Get-Command ollama.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
        }
        if (!$exe) { throw '找不到 Ollama，请先安装 Ollama 或将其加入 PATH。' }
        $env:OLLAMA_HOST = '127.0.0.1:11434'
        Start-LocalProcess 'ollama' $exe 'serve' $root
    } 45

    Start-ProjectComponent "[3/5] FastAPI / $AsrBackend" 8000 {
        $health = Get-LocalText 'http://127.0.0.1:8000/ai/health' | ConvertFrom-Json
        $health.status -eq 'UP' -and $health.service -eq 'Python AI Service'
    } {
        if (!(Test-Path -LiteralPath $python)) { throw "找不到 $python，请设置 PythonHome。" }
        $env:PYTHONNOUSERSITE = '1'
        $env:PYTHONPATH = $null
        $env:NO_PROXY = 'localhost,127.0.0.1,::1'
        $env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
        $env:ASR_BACKEND = $AsrBackend
        $env:WHISPER_MODEL_PATH = $WhisperModelPath
        if (!$env:OLLAMA_MODEL) { $env:OLLAMA_MODEL = 'qwen3:4b' }
        $oldPath = $env:Path
        try {
            $env:Path = "$PythonHome;$PythonHome\Library\bin;$PythonHome\Scripts;$oldPath"
            Start-LocalProcess 'ai' $python '-u -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1' (Join-Path $root 'ai-service')
        } finally {
            $env:Path = $oldPath
        }
    } 60
    $model = Get-LocalText 'http://127.0.0.1:8000/ai/model/health' | ConvertFrom-Json
    if ($model.status -ne 'UP') {
        Write-Warning "回复模型 $($model.model) 不可用，请检查 ollama list。可继续使用语音识别。"
    } else {
        Write-Host "  本地回复模型 $($model.model)"
    }

    Start-ProjectComponent '[4/5] Spring Boot（首次准备 Maven 依赖可能需要几分钟）' 8080 {
        $api = Get-LocalText 'http://127.0.0.1:8080/api/system/health' | ConvertFrom-Json
        $db = Get-LocalText 'http://127.0.0.1:8080/actuator/health' | ConvertFrom-Json
        $api.service -eq 'Java Backend' -and $api.status -eq 'UP' -and $db.status -eq 'UP'
    } {
        $backend = Join-Path $root 'backend\customer-service-backend'
        if (!(Test-Path -LiteralPath "$backend\mvnw.cmd")) { throw '找不到后端 Maven 启动文件 mvnw.cmd。' }
        $env:SERVER_ADDRESS = '127.0.0.1'
        $env:SPRING_JPA_HIBERNATE_DDL_AUTO = 'validate'
        $env:AI_BASE_URL = 'http://127.0.0.1:8000'
        Start-LocalProcess 'backend' $env:ComSpec '/d /c mvnw.cmd spring-boot:run' $backend
    } 240

    Start-ProjectComponent '[5/5] Vue 工作台' 5173 {
        (Get-LocalText $webUrl) -match '<title>智能客服工作台</title>'
    } {
        $frontend = Join-Path $root 'frontend'
        $node = Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($node -and (Test-Path -LiteralPath "$frontend\node_modules\vite\bin\vite.js")) {
            Start-LocalProcess 'frontend' $node.Source 'node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort' $frontend
        } elseif ((Test-Path -LiteralPath "$frontend\dist\index.html") -and (Test-Path -LiteralPath $python)) {
            Write-Host '  使用已有的 dist 静态页面。'
            Start-LocalProcess 'frontend' $python '-m http.server 5173 --bind 127.0.0.1 --directory dist' $frontend
        } else {
            throw '未找到可用前端，请安装 Node.js 并在 frontend 运行 npm.cmd ci。'
        }
    } 60

    Write-Host "工作台已就绪  $webUrl" -ForegroundColor Green
    Write-Host "$AsrBackend 在首次录音或上传后加载。关闭此窗口不会停止后台服务。"
    if (!$NoBrowser) {
        try { Start-Process -FilePath $webUrl }
        catch { throw "系统无法自动打开浏览器，请手动访问 $webUrl" }
    }
    if ($model.status -ne 'UP') { exit 2 }
} catch {
    Write-Host "启动未完成  $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "请查看 $logDir 中本次启动的日志 $runId-*.log"
    Write-Host '已运行的服务会保留。排查后可再次双击启动。'
    exit 1
} finally {
    if ($http) { $http.Dispose() }
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
