# PowerShell environment for this repo. Dot-source it from the repo root:
#   . .\scripts\env.ps1
# Then run any script with the resolved interpreter:
#   llm scripts\pretrain_base.py --config configs\chat\pretrain.json
#
# Interpreter resolution order:
#   1. $env:LLM_PYTHON
#   2. $LLM_PYTHON from scripts\env.local.ps1 (machine-local, git-ignored; see env.local.example.ps1)
#   3. .venv\Scripts\python.exe
#   4. python (from PATH)

$LlmRepoRoot = Split-Path -Parent $PSScriptRoot
$LLM_PYTHON = $null
$LLM_EXTRA_SITE_PACKAGES = $null

$localEnv = Join-Path $PSScriptRoot "env.local.ps1"
if (Test-Path $localEnv) { . $localEnv }

if ($env:LLM_PYTHON) {
    $LlmPython = $env:LLM_PYTHON
} elseif ($LLM_PYTHON) {
    $LlmPython = $LLM_PYTHON
} elseif (Test-Path (Join-Path $LlmRepoRoot ".venv\Scripts\python.exe")) {
    $LlmPython = Join-Path $LlmRepoRoot ".venv\Scripts\python.exe"
} else {
    $LlmPython = "python"
}

$env:PYTHONUTF8 = "1"
$env:HF_HOME = Join-Path $LlmRepoRoot "data\hf_cache"
$env:PYTHONPATH = if ($LLM_EXTRA_SITE_PACKAGES) { "$LlmRepoRoot;$LLM_EXTRA_SITE_PACKAGES" } else { $LlmRepoRoot }

function llm { & $LlmPython @args }

Write-Host "llm -> $LlmPython"
