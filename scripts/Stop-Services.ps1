[CmdletBinding()]
param(
    [switch]$Preview,
    [switch]$ProjectOnly,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')]
    [string]$MySqlService = 'MySQL80'
)

$ErrorActionPreference = 'Stop'
$mutex = [System.Threading.Mutex]::new($false, 'Local\MultiLanguageCustomerService-Startup')
$locked = $false
$http = $null
$failed = $false

# Windows can report the dual-stack MySQL listener only as ::.
# Never match an unrelated application on the IPv6 loopback ::1.
function Get-LocalListener([int]$Port) {
    $addresses = @('127.0.0.1','0.0.0.0')
    if ($Port -eq 3306) { $addresses += '::' }
    $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction Stop |
        Where-Object { $_.LocalPort -eq $Port -and $_.LocalAddress -in $addresses } |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if (!$listeners.Count) { return }
    if ($listeners.Count -ne 1) { throw "端口 $Port 有多个监听进程，已跳过。" }
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listeners[0])"
    if (!$owner) { throw "无法确认端口 $Port 的进程。" }
    return $owner
}

function Get-ServiceText([string]$Url) {
    return $http.GetStringAsync($Url).GetAwaiter().GetResult()
}

function Stop-IdentifiedProcess($Info) {
    $process = Get-Process -Id $Info.ProcessId -ErrorAction SilentlyContinue
    if (!$process) { return }
    # Keep a handle to the verified instance, even if its PID is later recycled.
    $null = $process.Handle
    if ([Math]::Abs($process.StartTime.ToFileTimeUtc() - $Info.CreationDate.ToFileTimeUtc()) -ge 10) {
        throw "进程 $($Info.ProcessId) 的启动时间已变化，已跳过。"
    }
    Write-Host "  $($Info.Name)   PID $($Info.ProcessId)"
    if ($Preview) { return }
    if ($process.HasExited) { return }
    if ($process.CloseMainWindow() -and $process.WaitForExit(3000)) { return }
    if (!$process.HasExited) { $process.Kill() }
    if (!$process.WaitForExit(8000)) { throw "进程 $($Info.ProcessId) 未退出。" }
}

function Stop-ProjectListener($Owner, [int]$Port) {
    $cmd = $Owner.CommandLine
    $valid = $false
    switch ($Port) {
        5173 {
            $vite = $Owner.Name -eq 'node.exe' -and $cmd -match 'vite[\\/]bin[\\/]vite\.js\b'
            $static = $Owner.Name -eq 'python.exe' -and $cmd -match '\s-m\s+http\.server\s+5173\b'
            $valid = ($vite -or $static) -and
                (Get-ServiceText 'http://127.0.0.1:5173/') -match '<title>智能客服工作台</title>'
        }
        8080 {
            $valid = $Owner.Name -eq 'java.exe' -and
                $cmd -match '\bcom\.customer\.service\.CustomerServiceBackendApplication\b' -and
                (Get-ServiceText 'http://127.0.0.1:8080/api/system/health' | ConvertFrom-Json).service -eq 'Java Backend'
        }
        8000 {
            $valid = $Owner.Name -in @('python.exe','uvicorn.exe') -and
                $cmd -match 'uvicorn(?:\.exe")?\s+app\.main:app\b' -and
                (Get-ServiceText 'http://127.0.0.1:8000/ai/health' | ConvertFrom-Json).service -eq 'Python AI Service'
        }
    }
    if (!$valid) { throw "端口 $Port 未通过客服项目身份检查，保留原进程。" }
    Stop-IdentifiedProcess $Owner
}

function Stop-LocalOllama($Owner) {
    if ($Owner.Name -ne 'ollama.exe' -or $Owner.CommandLine -notmatch '\sserve(\s|$)' -or !$Owner.ExecutablePath) {
        throw '11434 的进程不是可识别的 Ollama 服务，已跳过。'
    }
    $tags = Get-ServiceText 'http://127.0.0.1:11434/api/tags' | ConvertFrom-Json
    if (!$tags.PSObject.Properties['models']) { throw 'Ollama 接口校验失败。' }
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($Owner.ParentProcessId)"
    $runners = @(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($Owner.ProcessId)" |
        Where-Object { $_.ExecutablePath -eq $Owner.ExecutablePath -and $_.CommandLine -match '\srunner\s' })
    # The desktop application supervises "ollama serve" and may start it again.
    if ($parent -and $parent.Name -eq 'ollama app.exe') {
        $appPath = Join-Path (Split-Path $Owner.ExecutablePath -Parent) 'ollama app.exe'
        if ($parent.ExecutablePath -ne $appPath -or $parent.CreationDate -gt $Owner.CreationDate) {
            throw '无法核实 Ollama 托盘程序，已跳过。'
        }
        Stop-IdentifiedProcess $parent
    }
    Stop-IdentifiedProcess $Owner
    foreach ($runner in $runners) { Stop-IdentifiedProcess $runner }
}

function Stop-LocalDatabase($Owner) {
    $db = Get-CimInstance Win32_Service -Filter "Name='$MySqlService'"
    if (!$db -or $db.State -ne 'Running' -or $Owner.Name -ne 'mysqld.exe' -or
        $db.ProcessId -notin @($Owner.ProcessId, $Owner.ParentProcessId)) {
        throw "端口 3306 无法关联到 $MySqlService，保留数据库服务。"
    }
    Write-Host "  Windows 服务 $MySqlService   PID $($db.ProcessId)"
    if ($Preview) { return }
    $service = Get-Service -Name $MySqlService
    try {
        Stop-Service -InputObject $service -ErrorAction Stop
    } catch {
        $service.Refresh()
        if ($service.Status -eq 'Running') {
            Write-Host "  Windows 需要授权停止 $MySqlService。"
            $admin = Start-Process -FilePath "$env:SystemRoot\System32\sc.exe" -ArgumentList @('stop', $MySqlService) -Verb RunAs -WindowStyle Hidden -PassThru -Wait
            if ($admin.ExitCode -ne 0) { throw "停止 $MySqlService 失败，错误码 $($admin.ExitCode)。" }
        }
    }
    $service.WaitForStatus('Stopped', [TimeSpan]::FromSeconds(45))
}

try {
    try { $locked = $mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $locked = $true }
    if (!$locked) { throw '已有启动或退出窗口正在工作，请等它完成后重试。' }
    Add-Type -AssemblyName System.Net.Http
    $handler = [System.Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false
    $handler.AllowAutoRedirect = $false
    $http = [System.Net.Http.HttpClient]::new($handler)
    $http.Timeout = [TimeSpan]::FromSeconds(5)
    $components = [ordered]@{'Vue 工作台'=5173; 'Spring Boot'=8080; 'FastAPI / FunASR'=8000}
    if (!$ProjectOnly) {
        $components['Ollama'] = 11434
        $components[$MySqlService] = 3306
    }
    if ($Preview) { Write-Host '仅预览，将保留所有进程。' -ForegroundColor Cyan }
    foreach ($name in $components.Keys) {
        $port = $components[$name]
        Write-Host "$name  ($port)" -ForegroundColor Cyan
        try {
            $owner = Get-LocalListener $port
            if (!$owner) { Write-Host '  未监听，无需操作。'; continue }
            switch ($port) {
                3306  { Stop-LocalDatabase $owner }
                11434 { Stop-LocalOllama $owner }
                default { Stop-ProjectListener $owner $port }
            }
            if (!$Preview) {
                if ($port -eq 11434) { Start-Sleep -Seconds 2 }
                if (Get-LocalListener $port) { throw "端口 $port 仍在监听，请检查是否有服务自动重启。" }
                Write-Host '  已停止。' -ForegroundColor Green
            }
        } catch {
            $failed = $true
            Write-Warning "$name  $($_.Exception.Message)"
        }
    }
    if ($failed) { throw '部分服务未能确认或停止，请查看上方提示。' }
    if ($Preview) { Write-Host '预览结束，未停止任何服务。' }
    elseif ($ProjectOnly) { Write-Host '客服已退出，保留 Ollama 与 MySQL。' }
    else { Write-Host '五项服务均已停止监听。' -ForegroundColor Green }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    if ($http) { $http.Dispose() }
    if ($locked) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
