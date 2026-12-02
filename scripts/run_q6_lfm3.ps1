[CmdletBinding()]
param([switch]$Run)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$results = Join-Path $root 'results\perplexity-q6-fast-n250-seed0'

foreach ($required in @($python, (Join-Path $results 'protocol.json'), (Join-Path $results 'checkpoints.sqlite3'))) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing $required. The LFM3 run needs the existing Gemma and Qwen results."
    }
}

$sweepOptions = @('--model', 'lfm3', '--n', '250', '--slots', '1', '--prior-cache', '--output', $results)

Push-Location -LiteralPath $root
try {
    if (-not $Run) {
        & $python -m scripts.run_q6_experiments plan @sweepOptions
        if ($LASTEXITCODE -ne 0) { throw 'LFM3 plan failed.' }
        & $python -m scripts.run_q6_experiments check @sweepOptions
        if ($LASTEXITCODE -ne 0) { throw 'LFM3 preflight failed.' }
        return
    }

    & $python -u -m scripts.run_q6_experiments run @sweepOptions
    if ($LASTEXITCODE -ne 0) { throw 'LFM3 ended before completing. Run this command again to resume the saved checkpoints.' }

    & $python -u -m scripts.report_q6_experiments --results $results --model gemma --model qwen --model lfm3
    if ($LASTEXITCODE -ne 0) { throw 'The combined report could not be generated.' }
}
finally {
    Pop-Location
}
