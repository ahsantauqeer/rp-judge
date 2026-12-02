# Creates rp-judge:q4 and rp-judge:q8 in Ollama from the GGUF files exported by the notebook.
# Run from the rp-judge folder:  powershell -ExecutionPolicy Bypass -File serving\create_models.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

foreach ($pair in @(@("q4", "judge-q4_k_m.gguf"), @("q8", "judge-q8_0.gguf"))) {
    $tag, $file = $pair
    if (-not (Test-Path "serving\$file")) {
        Write-Host "skip rp-judge:$tag (serving\$file not found)"
        continue
    }
    Push-Location serving
    ollama create "rp-judge:$tag" -f "Modelfile.$tag"
    Pop-Location
    Write-Host "created rp-judge:$tag"
}
ollama list | Select-String "rp-judge"

# Quick smoke test: should print one JSON object.
$body = @{
    model = "rp-judge:q4"; stream = $false; format = "json"
    messages = @(
        @{ role = "system"; content = "You judge whether retrieved evidence is sufficient. Reply with JSON." },
        @{ role = "user"; content = "Question: What is 2+2?`n`n<evidence>`n[S1] (a.pdf, page 1)`n2+2=4`n</evidence>" }
    )
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod -Uri http://127.0.0.1:11434/api/chat -Method Post -Body $body -ContentType "application/json").message.content
