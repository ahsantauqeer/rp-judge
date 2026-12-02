# One day of dataset building within the Groq free tier. Every step resumes where it stopped and exits
# cleanly at its model's daily cap, so this can run once a day (Task Scheduler) until the dataset is complete.
#   1. questions      helper (qwen3.8-27b on Groq)        until its daily cap or all written
#   2. capture        local 4B through the gateway        up to -CaptureMinutes of CPU time
#   3. perturb        no model
#   4. labels         teacher (gpt-oss-120b on Groq)      until its daily cap
#   5. span labels    no model
# Log: logs\daily-<date>.log ; progress summary appended to logs\progress.md
param([int]$CaptureMinutes = 240)

$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root "..\AIauto\researchpilot\.venv\Scripts\python.exe"
$gwDir = Join-Path $root "..\AIauto\llmops-platform"
Set-Location $root
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\daily-$(Get-Date -Format yyyy-MM-dd).log"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"

function Write-Log($m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Tee-Object -FilePath $log -Append }

# gateway up?
try { Invoke-RestMethod http://127.0.0.1:8100/health -TimeoutSec 5 | Out-Null }
catch {
    Write-Log "gateway down: starting it"
    Start-Process -FilePath "$gwDir\.venv\Scripts\python.exe" -ArgumentList "-m","uvicorn","app.main:app","--host","127.0.0.1","--port","8100" `
        -WorkingDirectory $gwDir -WindowStyle Hidden -RedirectStandardOutput "$gwDir\data\gateway.log" -RedirectStandardError "$gwDir\data\gateway.err.log"
    Start-Sleep -Seconds 15
}

$steps = @(
    @("questions", "scripts\s03_generate_questions.py", @("--train", "780", "--val", "120")),
    @("capture", "scripts\s04_capture_states.py", @("--max-minutes", "$CaptureMinutes")),
    @("perturb", "scripts\s05_perturb.py", @()),
    @("labels", "scripts\s06_label_with_teacher.py", @()),
    @("spans", "scripts\s08_audit.py", @("spans"))
)
foreach ($s in $steps) {
    Write-Log "== $($s[0])"
    & $py $s[1] @($s[2]) *>&1 | Tee-Object -FilePath $log -Append | Out-Null
}
& $py scripts\progress.py *>&1 | Tee-Object -FilePath $log -Append
