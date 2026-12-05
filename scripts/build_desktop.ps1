$ErrorActionPreference = "Stop"

Write-Host "==> Building standalone LocalMesh Desktop bundle (Windows)" -ForegroundColor Cyan

$RepoDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoDir

$VenvPip = Join-Path $RepoDir ".venv\Scripts\pip.exe"
$VenvPyInstaller = Join-Path $RepoDir ".venv\Scripts\pyinstaller.exe"

if (-not (Test-Path $VenvPip)) {
    Write-Error ".venv not found. Run '.\scripts\install.ps1' first."
}

& $VenvPip install --quiet pyinstaller
& $VenvPyInstaller `
  --noconfirm `
  --clean `
  --name LocalMesh `
  --add-data "config;config" `
  --add-data "src/localmesh/ui;localmesh/ui" `
  --add-data "src/localmesh/data;localmesh/data" `
  src/localmesh/desktop.py

Write-Host ""
Write-Host "Build complete! Bundle located at: $RepoDir\dist\LocalMesh\LocalMesh.exe" -ForegroundColor Green
