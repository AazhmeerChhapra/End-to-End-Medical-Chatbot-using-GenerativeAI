# One script that sets up and tests everything, and logs the output.
# Run it from the repo folder in "Anaconda PowerShell Prompt":
#     powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
# Optional: -SkipInstall (packages already installed), -SkipIndex (vector store already built),
#           -EvalLimit 3 (quick evaluation on 3 questions only)
param([switch]$SkipInstall, [switch]$SkipIndex, [int]$EvalLimit = 0)

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force logs | Out-Null
$log = "logs\run_$(Get-Date -Format yyyyMMdd_HHmmss).log"
$envName = "medbot"

function Say($text) { $text | Tee-Object -FilePath $log -Append }
function Step($title, [scriptblock]$cmd) {
    Say ""; Say "===== $title  ($(Get-Date -Format HH:mm:ss)) ====="
    & $cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Say "FAILED: $title (exit code $LASTEXITCODE). Send me the file $log"; exit 1 }
}
function Py { conda run -n $envName --no-capture-output python -u @args }
function EnvValue($name, $default) {
    if (Test-Path .env) {
        $line = Get-Content .env | Where-Object { $_ -match "^\s*$name\s*=" } | Select-Object -First 1
        if ($line) { $v = ($line -split "=", 2)[1].Trim(); if ($v) { return $v } }
    }
    return $default
}

Say "Medical chatbot run, $(Get-Date)"
foreach ($tool in "conda", "ollama", "git") {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Say "MISSING: $tool is not on PATH. Use Anaconda PowerShell Prompt and make sure Ollama is installed."; exit 1 }
}
Step "Machine" { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; git log --oneline -1 }

if (-not (Test-Path .env)) { Copy-Item .env.example .env; Say "Created .env from .env.example (VECTOR_STORE=faiss)" }
$store = EnvValue "VECTOR_STORE" "faiss"
$answerModel = EnvValue "OLLAMA_MODEL" "llama2:7b-chat"
$judgeModel = EnvValue "JUDGE_MODEL" "qwen2.5:7b"
Say "Vector store: $store | answer model: $answerModel | judge model: $judgeModel"

if (-not (Get-ChildItem data\*.pdf -ErrorAction SilentlyContinue)) {
    Say "STOP: no PDF in the data folder. Copy your medical PDF into data\ and run this script again."; exit 1
}

if (-not $SkipInstall) {
    $exists = conda env list | Select-String -Pattern "^$envName\s"
    if (-not $exists) { Step "Create conda env $envName (Python 3.11)" { conda create -y -n $envName python=3.11 } }
    Step "Install packages" { Py -m pip install --upgrade pip; Py -m pip install -r requirements.txt }
}

Step "Pull Ollama models" { ollama pull $answerModel; ollama pull $judgeModel }
if (-not $SkipIndex) { Step "Build vector store ($store)" { Py store_index.py } }
Step "Smoke test (chatbot starts and answers)" { Py scripts\smoke_test.py }
if ($EvalLimit -gt 0) { Step "RAGAS evaluation ($EvalLimit questions)" { Py eval\ragas_eval.py --limit $EvalLimit } }
else { Step "RAGAS evaluation (all questions)" { Py eval\ragas_eval.py } }

Say ""; Say "ALL DONE ($(Get-Date -Format HH:mm:ss)). Send me: $log, eval\results\summary.json and eval\results\ragas_scores.csv"
