# -Demo: presentation mode. Adults act out the child (age filter off) and the page opens in the
# default browser once the server answers. Phone alerts come from the settings saved once with
# web_demo.py --remember-phone (docs/phone_alerts.md); nothing to set per run.
# -Accurate: larger yolo11m-seg detector on a CUDA GPU (finds more small/far objects). Not for live
# demos on an RTX 3050 laptop: in a 70 s webcam session (2026-12-06) frames took ~0.22 s and 63%
# passed runtime.stale_frame_s (0.25 s) and were discarded, so object masks never became stable.
param([int]$Port = 8000, [int]$CpuThreads = 0, [string]$ObjectModel = '', [int]$MaxPeople = 0, [switch]$NoAgeFilter,
      [switch]$Demo, [switch]$Accurate)
if ($Demo) { $NoAgeFilter = $true }
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create the Python 3.12 .venv and install runtime dependencies first.' }
$logRoot = Join-Path $projectRoot 'outputs\web_demo'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$pidPath = Join-Path $logRoot 'server.pid'
if (Test-Path -LiteralPath $pidPath) {
    $previousProcessId = [int](Get-Content -LiteralPath $pidPath)
    $previousProcess = Get-Process -Id $previousProcessId -ErrorAction SilentlyContinue
    if ($previousProcess -and $previousProcess.Path -eq $pythonPath) { throw 'The demo is already running; stop it before starting another server.' }
}
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is already in use." }
$env:YOLO_CONFIG_DIR = Join-Path $projectRoot 'Ultralytics'
$demoArgs = @('-u','scripts/web_demo.py','--port',"$Port",'--cpu-threads',"$CpuThreads")
if ($MaxPeople -gt 0) { $demoArgs += @('--max-people', "$MaxPeople") }
if ($NoAgeFilter) { $demoArgs += '--no-age-filter' }
if ($Accurate) { $demoArgs += '--accurate' }
if ($ObjectModel) {
    $objectPath = (Resolve-Path -LiteralPath $ObjectModel).Path
    $demoArgs += @('--object-model', ('"' + $objectPath + '"'))
}
$process = Start-Process -FilePath $pythonPath -ArgumentList $demoArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logRoot 'stdout.log') -RedirectStandardError (Join-Path $logRoot 'stderr.log') -PassThru
$process.Id | Set-Content -LiteralPath $pidPath
Write-Output "Starting ChildSafe at http://127.0.0.1:$Port (process $($process.Id)); startup logs: $logRoot"
if ($Demo) {
    # Models take up to a minute to load; open the page only when the server answers.
    $deadline = (Get-Date).AddSeconds(180)
    while ((Get-Date) -lt $deadline -and -not $process.HasExited) {
        if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) {
            Start-Process "http://127.0.0.1:$Port"
            Write-Output 'Opened the demo page. Phone: press "Dien thoai" on the page once to pair (see docs/phone_alerts.md).'
            break
        }
        Start-Sleep -Seconds 2
    }
    if ($process.HasExited) { throw "The demo stopped while starting; see $logRoot\stderr.log" }
}
