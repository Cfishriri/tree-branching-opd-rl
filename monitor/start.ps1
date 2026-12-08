param(
    [double]$Interval = 10,
    [switch]$Once,
    [int]$Cycles = 0,
    [switch]$Json,
    [switch]$Colab
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot '.venv-monitor/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $existingPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
    if (Test-Path -LiteralPath $existingPython) {
        & $existingPython -m venv (Join-Path $projectRoot '.venv-monitor')
    } else {
        & py -3 -m venv (Join-Path $projectRoot '.venv-monitor')
    }
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create the monitor Python environment.' }
}
& $python -c "import importlib.util, sys; sys.exit(0 if all(importlib.util.find_spec(p) for p in ['paramiko', 'rich', 'playwright']) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Cannot install monitor dependencies.' }
}
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$monitorArgs = @((Join-Path $PSScriptRoot 'gpu_monitor.py'), '--interval', $Interval, '--cycles', $Cycles)
if ($Once) { $monitorArgs += '--once' }
if ($Json) { $monitorArgs += '--json' }
if ($Colab) { $monitorArgs += '--colab' }
& $python @monitorArgs
exit $LASTEXITCODE
