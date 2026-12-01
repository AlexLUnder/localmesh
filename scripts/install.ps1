$ErrorActionPreference = "Stop"

Write-Host "==> LocalMesh Installer (Windows PowerShell)" -ForegroundColor Cyan

$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd) {
    Write-Error "Python 3.11+ was not found in PATH. Please install Python 3.11 or newer first."
}

$PyCheck = & python -c "import sys; print(1 if sys.version_info >= (3, 11) else 0)"
if ($PyCheck.Trim() -ne "1") {
    $FoundVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    Write-Error "Python 3.11+ is required (found $FoundVer)."
}

$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoDir

if (-not (Test-Path ".venv")) {
    Write-Host "==> Creating virtual environment (.venv)..." -ForegroundColor Cyan
    & python -m venv .venv
}

$VenvPy = Join-Path $RepoDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $RepoDir ".venv\Scripts\pip.exe"
$VenvCli = Join-Path $RepoDir ".venv\Scripts\localmesh.exe"

Write-Host "==> Installing LocalMesh with PDF/Excel/Chart support..." -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip
& $VenvPip install -e ".[data]"

Write-Host ""
Write-Host "==> Running hardware inspection (localmesh doctor)..." -ForegroundColor Cyan
& $VenvCli doctor

Write-Host ""
Write-Host "Installation complete!" -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  1. Download engine & recommended GGUF models:"
Write-Host "     .venv\Scripts\localmesh.exe pull"
Write-Host "  2. Launch the Consumer Web UI + OpenAI-compatible server:"
Write-Host "     .venv\Scripts\localmesh.exe serve --real --host 0.0.0.0 --port 8000"
Write-Host "  3. Or connect to a stronger Mesh GPU node over Tailscale:"
Write-Host "     .venv\Scripts\localmesh.exe serve --real --peer http://<GPU_NODE_TAILSCALE_IP>:8000"
