param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Version,
    [Parameter(Mandatory = $true, Position = 1)]
    [string]$Message,
    [switch]$NoPush
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "python"
}

$ArgsList = @((Join-Path $PSScriptRoot "sync_git.py"), "--version", $Version, "--msg", $Message)
if ($NoPush) {
    $ArgsList += "--no-push"
}

& $Py @ArgsList
exit $LASTEXITCODE
