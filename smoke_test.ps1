# smoke_test.ps1 -- Pre-show sanity check for the Zava Zava AI Code Platform.
#
# Hits every demo endpoint in BOTH live and mock modes, prints a pass/fail
# table, and asserts simple latency budgets. Designed to run in <60s on a
# warm machine so a presenter can verify the stack right before going live.
#
# Usage:
#   .\smoke_test.ps1
#   .\smoke_test.ps1 -Url http://127.0.0.1:5000 -SkipLive
#   .\smoke_test.ps1 -LiveBudgetSec 20

[CmdletBinding()]
param(
    [string]$Url = "http://127.0.0.1:5000",
    [int]$LiveBudgetSec = 30,
    [int]$MockBudgetSec = 8,
    [switch]$SkipLive,
    [switch]$SkipMock,
    [switch]$Quiet
)

$ErrorActionPreference = "Continue"
$Results = @()

function Test-Endpoint {
    param(
        [string]$Name,
        [string]$Method = "GET",
        [string]$Path,
        [object]$Body,
        [int]$BudgetSec = 10,
        [scriptblock]$Assert
    )
    $u = "$Url$Path"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $status = "FAIL"; $detail = ""; $code = 0
    try {
        if ($Method -eq "GET") {
            $resp = Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec ($BudgetSec + 5)
        } else {
            $json = if ($Body -is [string]) { $Body } else { ($Body | ConvertTo-Json -Depth 10 -Compress) }
            $resp = Invoke-WebRequest -Uri $u -Method $Method -Body $json `
                -ContentType "application/json" -UseBasicParsing -TimeoutSec ($BudgetSec + 5)
        }
        $sw.Stop()
        $code = $resp.StatusCode
        $content = $resp.Content
        if ($Assert) {
            $assertResult = & $Assert $content
            if ($assertResult -eq $true) {
                $status = if ($sw.Elapsed.TotalSeconds -le $BudgetSec) { "PASS" } else { "SLOW" }
            } else {
                $status = "FAIL"
                $detail = "assert: $assertResult"
            }
        } else {
            $status = if ($code -ge 200 -and $code -lt 300) { "PASS" } else { "FAIL" }
        }
    } catch {
        $sw.Stop()
        $detail = $_.Exception.Message
    }
    $script:Results += [pscustomobject]@{
        Name    = $Name
        Status  = $status
        Code    = $code
        TimeSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        Budget  = $BudgetSec
        Detail  = $detail
    }
    if (-not $Quiet) {
        $color = switch ($status) { "PASS" {"Green"} "SLOW" {"Yellow"} default {"Red"} }
        Write-Host ("  {0,-50} {1,-5} {2,5:N1}s / {3}s {4}" -f $Name, $status, $sw.Elapsed.TotalSeconds, $BudgetSec, $detail) -ForegroundColor $color
    }
}

Write-Host ""
Write-Host "Zava Zava AI Code Platform -- Pre-show smoke test" -ForegroundColor Cyan
Write-Host "  Url: $Url"
Write-Host "  Live budget:  ${LiveBudgetSec}s per call"
Write-Host "  Mock budget:  ${MockBudgetSec}s per call"
Write-Host ""

# -- Stage 1: system endpoints -----------------------------------------------
Write-Host "[1/4] System endpoints" -ForegroundColor Cyan
Test-Endpoint -Name "/health"                -Path "/health"                -BudgetSec 3 `
    -Assert { param($c) ($c | ConvertFrom-Json).status -eq "ok" }
Test-Endpoint -Name "/status (foundry+ov+vision)" -Path "/status"           -BudgetSec 5 `
    -Assert { param($c) $j=$c|ConvertFrom-Json; if(-not $j.foundry){return "missing foundry block"}; $true }
Test-Endpoint -Name "/industries"            -Path "/industries"            -BudgetSec 3 `
    -Assert { param($c) ($c|ConvertFrom-Json).industries.Count -ge 3 }
Test-Endpoint -Name "/codegen/specs"         -Path "/codegen/specs"         -BudgetSec 3 `
    -Assert { param($c) ($c|ConvertFrom-Json).specs.Count -ge 3 }
Test-Endpoint -Name "/cost/snapshot"         -Path "/cost/snapshot"         -BudgetSec 3
Test-Endpoint -Name "/warmup"                -Method "POST" -Path "/warmup" -BudgetSec 60 `
    -Assert { param($c) $j=$c|ConvertFrom-Json; if(-not $j.foundry.coder){return "no coder role"}; $true }
Test-Endpoint -Name "/silicon/metrics (live or mock)" -Path "/silicon/metrics" -BudgetSec 4 `
    -Assert { param($c) $j=$c|ConvertFrom-Json;
        if ($j.source -ne "live" -and $j.source -ne "mock") { return "bad source: $($j.source)" }
        if ($null -eq $j.cpu.history -or $j.cpu.history.Count -lt 1) { return "cpu history empty" }
        if ($null -eq $j.npu.history -or $j.npu.history.Count -lt 1) { return "npu history empty" }
        if ($null -eq $j.gpu.history -or $j.gpu.history.Count -lt 1) { return "gpu history empty" }
        $true }
Test-Endpoint -Name "/silicon/metrics?mock=1 (forced synth)" -Path "/silicon/metrics?mock=1" -BudgetSec 4 `
    -Assert { param($c) $j=$c|ConvertFrom-Json;
        if ($j.source -ne "mock") { return "expected mock, got $($j.source)" }
        if (-not $j.forced) { return "forced flag missing" }
        $true }

# -- Stage 2: bundled Zava sample inputs ---------------------------------------
Write-Host ""
Write-Host "[2/4] Bundled Zava sample inputs" -ForegroundColor Cyan
$samples = @(
    "markets_tests_sample","markets_docs_sample","markets_review_sample",
    "risk_tests_sample","risk_docs_sample","risk_review_sample",
    "wealth_tests_sample","wealth_docs_sample","wealth_review_sample"
)
foreach ($s in $samples) {
    Test-Endpoint -Name "/sample/$s" -Path "/sample/$s" -BudgetSec 3 `
        -Assert { param($c) ($c.Length -ge 30) }
}

# -- Stage 3: every consumer tab -- MOCK --------------------------------------
if (-not $SkipMock) {
    Write-Host ""
    Write-Host "[3/4] Every consumer tab -- MOCK path" -ForegroundColor Cyan
    $tabs = @(
        @{ name="markets/tests";  path="/industry/markets/tests";  body=@{ text="def notional(q, p): return q * p"; mock=$true } },
        @{ name="markets/docs";   path="/industry/markets/docs";   body=@{ text="@app.post('/book')"; mock=$true } },
        @{ name="markets/review"; path="/industry/markets/review"; body=@{ text="API_KEY = 'sk-live-x'"; mock=$true } },
        @{ name="risk/tests";     path="/industry/risk/tests";     body=@{ text="def breach(e, a, l): return e + a > l"; mock=$true } },
        @{ name="risk/docs";      path="/industry/risk/docs";      body=@{ text="@app.post('/check')"; mock=$true } },
        @{ name="risk/review";    path="/industry/risk/review";    body=@{ text="logging.info(cp.ssn)"; mock=$true } },
        @{ name="wealth/tests";   path="/industry/wealth/tests";   body=@{ text="def drift(c, t): return c - t"; mock=$true } },
        @{ name="wealth/docs";    path="/industry/wealth/docs";    body=@{ text="@app.post('/rebalance')"; mock=$true } },
        @{ name="wealth/review";  path="/industry/wealth/review";  body=@{ text="aum * 0.0125"; mock=$true } }
    )
    foreach ($t in $tabs) {
        Test-Endpoint -Name $t.name -Method POST -Path $t.path -Body $t.body -BudgetSec $MockBudgetSec `
            -Assert { param($c) $j=$c|ConvertFrom-Json; if(-not $j.output){return "no output"}; $true }
    }

    # Codegen mock -- all three Zava service specs
    $specs = @("trade_booking_api","counterparty_limit_api","portfolio_rebalance_api")
    foreach ($sp in $specs) {
        Test-Endpoint -Name "Codegen mock -- $sp" -Method POST -Path "/codegen/run" `
            -Body @{ spec_id=$sp; mode="mock" } -BudgetSec $MockBudgetSec `
            -Assert { param($c) ($c -match '"event":\s*"complete"') }
    }
}

# -- Stage 4: live SLM path -- one of each silicon role -----------------------
if (-not $SkipLive) {
    Write-Host ""
    Write-Host "[4/4] Live SLM path (NPU/GPU) -- one tab per role" -ForegroundColor Cyan
    # phi-4-mini on NPU -- markets unit-test generator
    Test-Endpoint -Name "LIVE small SLM (NPU) -- markets/tests" `
        -Method POST -Path "/industry/markets/tests" `
        -Body @{ text="def notional(quantity, price): return quantity * price" } `
        -BudgetSec $LiveBudgetSec `
        -Assert { param($c) $j=$c|ConvertFrom-Json; if($j.error){return $j.error}; if(-not $j.output){return "no output"}; $true }

    # Live code-gen pipeline -- one hybrid run on real NPU/GPU (mock-after-budget safe)
    Test-Endpoint -Name "LIVE codegen (Hybrid) -- trade_booking_api" `
        -Method POST -Path "/codegen/run" `
        -Body @{ spec_id="trade_booking_api"; mode="hybrid" } `
        -BudgetSec ($LiveBudgetSec * 3) `
        -Assert { param($c) ($c -match '"event":\s*"complete"') }
}

# -- Summary -----------------------------------------------------------------
$pass = ($Results | Where-Object Status -eq "PASS").Count
$slow = ($Results | Where-Object Status -eq "SLOW").Count
$fail = ($Results | Where-Object Status -eq "FAIL").Count
$total = $Results.Count

Write-Host ""
Write-Host "-----------------------------------------------------"
Write-Host (" Total: {0}   Pass: {1}   Slow: {2}   Fail: {3}" -f $total, $pass, $slow, $fail) -ForegroundColor Cyan
if ($fail -gt 0) {
    Write-Host ""
    Write-Host " Failures:" -ForegroundColor Red
    $Results | Where-Object Status -eq "FAIL" | Format-Table Name, Code, TimeSec, Detail -AutoSize
    exit 1
}
if ($slow -gt 0) {
    Write-Host " (Some calls were slow but functional. Run warmup again before the demo.)" -ForegroundColor Yellow
}
Write-Host ""
exit 0
