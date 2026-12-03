param(
    [ValidateSet('check','test','start','stop','status','query')][string]$Action='check',
    [string]$Text='',
    [switch]$SecondLook
)
$ErrorActionPreference='Stop'
$repoRoot=Split-Path $PSScriptRoot -Parent
$configPath=Join-Path $repoRoot 'configs/semantic_memory.json'
$settings=Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$env:PYTHONDONTWRITEBYTECODE='1'
$sourcePath=Join-Path $repoRoot 'src/x30_object_memory/src'
$env:PYTHONPATH=$sourcePath+[IO.Path]::PathSeparator+$env:PYTHONPATH
$pythonPath=(& python -B -c 'import sys; print(sys.executable)').Trim()
$runtimeDir=Join-Path $env:LOCALAPPDATA 'Rob7'
$processFile=Join-Path $runtimeDir 'processes.json'
$tokenFile=Join-Path $runtimeDir 'memory-token'
$serverUrl="http://$($settings.listen.host):$($settings.listen.port)"
if ($settings.listen.tls_cert) { $serverUrl=$serverUrl.Replace('http:','https:') }

function Stop-Owned($entry) {
    $running=Get-CimInstance Win32_Process -Filter "ProcessId = $($entry.pid)" -ErrorAction SilentlyContinue
    if ($running -and $running.ExecutablePath -eq $entry.exe -and
        ($running.CommandLine -match 'x30_object_memory.cli.*serve|llama-server')) {
        Stop-Process -Id $entry.pid -ErrorAction Stop
        Write-Output "Stopped owned $($entry.role) PID $($entry.pid)"
    }
}

function Wait-Ready([string]$uri,$headers,[int]$seconds) {
    $until=[DateTime]::UtcNow.AddSeconds($seconds)
    while ([DateTime]::UtcNow -lt $until) {
        try {
            $reply=Invoke-RestMethod -Uri $uri -Headers $headers -TimeoutSec 2
            if ($reply.ready -or $reply.status -eq 'ok') { return }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    throw "Readiness deadline exceeded: $uri; inspect $runtimeDir logs"
}

if ($Action -eq 'check') {
    & $pythonPath -B -m x30_object_memory.cli check --config $configPath
    exit $LASTEXITCODE
}
if ($Action -eq 'test') {
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
    & $pythonPath -B -m pytest -q -p no:cacheprovider (Join-Path $repoRoot 'tests/x30_object_memory')
    exit $LASTEXITCODE
}
if ($Action -eq 'stop') {
    if (Test-Path -LiteralPath $processFile) {
        $state=Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
        foreach ($entry in $state.processes) { Stop-Owned $entry }
        @{processes=@()} | ConvertTo-Json | Set-Content -LiteralPath $processFile
    }
    exit 0
}
if ($Action -eq 'status') {
    if (Test-Path -LiteralPath $tokenFile) {
        $token=(Get-Content -LiteralPath $tokenFile -Raw).Trim()
        try { Invoke-RestMethod -Uri "$serverUrl/v1/health" -Headers @{Authorization="Bearer $token"} -TimeoutSec 3 | ConvertTo-Json }
        catch { Write-Output 'Object memory is not ready/running.' }
    } else { Write-Output 'Object memory has not been configured/started.' }
    exit 0
}
if ($Action -eq 'query') {
    if (-not $Text) { throw '-Text is required for query' }
    $env:SEMANTIC_MEMORY_TOKEN=(Get-Content -LiteralPath $tokenFile -Raw).Trim()
    $queryArgs=@('-B','-m','x30_object_memory.cli','query','--config',$configPath,'--text',$Text)
    if ($SecondLook) { $queryArgs+='--allow-live' }
    & $pythonPath @queryArgs
    exit $LASTEXITCODE
}

# Only explicit -Action start loads models. No automatic installation/download.
& $pythonPath -B -m x30_object_memory.cli check --config $configPath
if ($LASTEXITCODE -ne 0) { throw 'Configuration check failed' }
New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null
if (-not (Test-Path -LiteralPath $tokenFile)) {
    $randomBytes=New-Object byte[] 32
    $randomGenerator=[Security.Cryptography.RandomNumberGenerator]::Create()
    try { $randomGenerator.GetBytes($randomBytes) } finally { $randomGenerator.Dispose() }
    [BitConverter]::ToString($randomBytes).Replace('-','').ToLowerInvariant() | Set-Content -LiteralPath $tokenFile
}
$env:SEMANTIC_MEMORY_TOKEN=(Get-Content -LiteralPath $tokenFile -Raw).Trim()
$headers=@{Authorization="Bearer $env:SEMANTIC_MEMORY_TOKEN"}
try {
    $ready=Invoke-RestMethod -Uri "$serverUrl/v1/health" -Headers $headers -TimeoutSec 2
    if ($ready.ready) { Write-Output 'Object memory already running; reused without restart.'; exit 0 }
} catch { }
$owned=@()
$stamp=[DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
try {
    $qwenBase=$settings.qwen.base_url -replace '/v1/?$',''
    $qwenReady=$false
    try { $reply=Invoke-RestMethod -Uri "$qwenBase/health" -TimeoutSec 2; $qwenReady=$reply.status -eq 'ok' } catch { }
    if (-not $qwenReady) {
        if ($settings.qwen.base_url -ne 'http://127.0.0.1:8010/v1') {
            throw 'Start the explicitly configured Qwen endpoint separately.'
        }
        $llamaRoot=Join-Path $env:USERPROFILE '.cache/rob7-runtime/llama-b12118'
        $llamaExe=Join-Path $llamaRoot 'llama-server.exe'
        $model='D:/vlm-models/models--Qwen--Qwen3-VL-8B-Instruct-GGUF/blobs/67d1659bfe71b89d50b45a4ad1a9e5b997e5bb16ce5da66a6a6167abd569e9e2'
        $projector='D:/vlm-models/models--Qwen--Qwen3-VL-8B-Instruct-GGUF/blobs/c6ba85508d82f42590e6eb77d5340369ab6fecf107a7561d809523d8aa5f3bfd'
        foreach ($path in @($llamaExe,$model,$projector)) { if (-not (Test-Path -LiteralPath $path)) { throw "Missing local runtime/model: $path" } }
        $qwenArgs=@('--model',$model,'--mmproj',$projector,'--alias',$settings.qwen.model,'--host','127.0.0.1',
                    '--port','8010','-ngl','99','-c',"$($settings.qwen.context_tokens)",'--parallel','1','--jinja','--threads','4')
        $started=Start-Process -FilePath $llamaExe -ArgumentList $qwenArgs -WorkingDirectory $llamaRoot -WindowStyle Hidden `
            -RedirectStandardOutput (Join-Path $runtimeDir "qwen-$stamp.out.log") -RedirectStandardError (Join-Path $runtimeDir "qwen-$stamp.err.log") -PassThru
        $owned+=@{role='qwen';pid=$started.Id;exe=$llamaExe}
        Wait-Ready "$qwenBase/health" @{} 60
    }
    $models=Invoke-RestMethod -Uri "$qwenBase/v1/models" -TimeoutSec 3
    if ($settings.qwen.model -notin @($models.data.id)) { throw 'Configured Qwen alias is not served by this endpoint' }
    $memoryArgs=@('-B','-m','x30_object_memory.cli','serve','--config',"`"$configPath`"",'--allow-live')
    $started=Start-Process -FilePath $pythonPath -ArgumentList $memoryArgs -WorkingDirectory $repoRoot -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $runtimeDir "memory-$stamp.out.log") -RedirectStandardError (Join-Path $runtimeDir "memory-$stamp.err.log") -PassThru
    $owned+=@{role='memory';pid=$started.Id;exe=$pythonPath}
    Wait-Ready "$serverUrl/v1/health" $headers 45
    @{processes=$owned;config=$configPath;started_utc=$stamp} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $processFile
    Write-Output "Ready: $serverUrl (no robot motion interfaces)."
} catch {
    foreach ($entry in $owned) { Stop-Owned $entry }
    throw
}
