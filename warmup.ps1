# warmup.ps1 — Heartbeat that keeps the CBA demo's local SLMs warm.
#
# Hits the Flask app's /warmup endpoint every $IntervalSeconds (default 600s,
# i.e. 10 minutes). If the app is down or models are cold, it tries to wake
# them. Designed to run alongside the demo (in a separate terminal) for as
# long as the demo session is active.
#
# Usage:
#   .\warmup.ps1                       # 10-minute heartbeat, default URL
#   .\warmup.ps1 -IntervalSeconds 300  # 5-minute heartbeat
#   .\warmup.ps1 -Once                 # one-shot check, then exit
#   .\warmup.ps1 -Url http://127.0.0.1:5000

[CmdletBinding()]
param(
    [string]$Url = "http://127.0.0.1:5000",
    [int]$IntervalSeconds = 600,
    [switch]$Once
)

$ErrorActionPreference = "Continue"

function Write-Status {
    param([string]$Level, [string]$Message)
    $stamp = Get-Date -Format "HH:mm:ss"
    $color = switch ($Level) {
        "ok"   { "Green" }
        "warm" { "Yellow" }
        "err"  { "Red" }
        default { "Gray" }
    }
    Write-Host "[$stamp] " -NoNewline -ForegroundColor DarkGray
    Write-Host ("{0,-4} " -f $Level.ToUpper()) -NoNewline -ForegroundColor $color
    Write-Host $Message
}

function Invoke-Warmup {
    param([string]$BaseUrl)

    # 1. Health probe
    try {
        $h = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 5
        if (-not $h.status -or $h.status -ne "ok") {
            Write-Status "err" "App responded but status != 'ok'"
            return $false
        }
    } catch {
        Write-Status "err" ("App unreachable at {0} ({1})" -f $BaseUrl, $_.Exception.Message)
        return $false
    }

    # 2. Trigger warmup (idempotent on the server side)
    try {
        $w = Invoke-RestMethod -Uri "$BaseUrl/warmup" -Method Post -TimeoutSec 300

        # /warmup payload shape (current):
        #   { foundry: { endpoint, coder:{...}, small:{...} },
        #     ov_engine: { live, device, model, ... },
        #     vision: { available } }
        $foundry = $w.foundry
        $coderOk = $foundry.coder.available
        $smallOk = $foundry.small.available
        $coderDev = if ($foundry.coder.device) { $foundry.coder.device } else { "?" }
        $smallDev = if ($foundry.small.device) { $foundry.small.device } else { "?" }
        $coderMid = if ($foundry.coder.model_id) { $foundry.coder.model_id } else { "?" }
        $smallMid = if ($foundry.small.model_id) { $foundry.small.model_id } else { "?" }
        $ovLive   = if ($w.ov_engine.live) { "live" } else { "mock" }
        $ovDev    = if ($w.ov_engine.device) { $w.ov_engine.device } else { "?" }
        $visOk    = if ($w.vision.available) { "live" } else { "mock" }

        $line = "foundry coder=$coderMid[$coderDev] small=$smallMid[$smallDev]  ov_engine=$ovLive[$ovDev]  phi-silica-vision=$visOk"
        if ($coderOk -and $smallOk) {
            Write-Status "ok" $line
            return $true
        } else {
            Write-Status "warm" ("partial - coder=$coderOk small=$smallOk  endpoint=$($foundry.endpoint)")
            return $false
        }
    } catch {
        Write-Status "err" ("/warmup failed: {0}" -f $_.Exception.Message)
        return $false
    }
}

# Header
Write-Host ""
Write-Host "AI Tour Houston demo warmup heartbeat" -ForegroundColor Cyan
Write-Host "  url:      $Url"
Write-Host "  interval: $IntervalSeconds s"
Write-Host "  Ctrl+C to stop"
Write-Host ""

# First tick is immediate
$ok = Invoke-Warmup -BaseUrl $Url
if ($Once) { if ($ok) { exit 0 } else { exit 1 } }

while ($true) {
    Start-Sleep -Seconds $IntervalSeconds
    [void](Invoke-Warmup -BaseUrl $Url)
}
