# One-time phone-alert setup: asks for the alert service's ALERT_TOKEN (typing is hidden), saves it
# with the service URL in outputs/phone_alerts/settings.json (git-ignored), then runs the demo with
# phone alerts so you can pair a phone right away. Later runs (demo.cmd) need nothing else.
param([string]$Url = 'https://childsafe-alerts.onrender.com', [int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create the Python 3.12 .venv and install runtime dependencies first.' }
$secure = Read-Host 'ALERT_TOKEN (khong hien khi go)' -AsSecureString
$env:CHILDSAFE_NOTIFY_TOKEN = [System.Net.NetworkCredential]::new('', $secure).Password
if (-not $env:CHILDSAFE_NOTIFY_TOKEN) { throw 'No token entered.' }
Set-Location $projectRoot
& $pythonPath scripts\web_demo.py --port $Port --notify-url $Url --remember-phone --no-age-filter
