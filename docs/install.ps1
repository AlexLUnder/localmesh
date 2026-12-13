# LocalMesh 1-Liner Installer for Windows (PowerShell)
# Usage: irm https://alexlunder.github.io/localmesh/install.ps1 | iex

$ErrorActionPreference = "Stop"

$InstallDir = Join-Path $env:USERPROFILE ".localmesh\app"
$RepoUrl = "https://github.com/AlexLUnder/localmesh.git"

Write-Host "=========================================" -ForegroundColor Green
Write-Host "  LocalMesh — Local AI Installer" -ForegroundColor Cyan
Write-Host "  Free • Open Source (MIT) • Runs on your devices" -ForegroundColor Gray
Write-Host "=========================================" -ForegroundColor Green

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git is required. Install Git for Windows (https://git-scm.com) and retry."
    exit 1
}

$ParentDir = Split-Path -Parent $InstallDir
if (-not (Test-Path $ParentDir)) { New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null }

# The newest release, like the in-app updater ("stable"); LOCALMESH_UPDATE_CHANNEL=main follows the development line.
$Channel = if ($env:LOCALMESH_UPDATE_CHANNEL) { $env:LOCALMESH_UPDATE_CHANNEL } else { "stable" }
function Get-LatestRelease { git -C $InstallDir tag -l "v*.*.*" --sort=-v:refname | Select-Object -First 1 }
if (Test-Path (Join-Path $InstallDir ".git")) {
    Write-Host "[1/3] Updating existing LocalMesh in $InstallDir..." -ForegroundColor Cyan
    if ($Channel -eq "main") {
        git -C $InstallDir pull --ff-only origin main
    } else {
        git -C $InstallDir fetch --quiet --tags origin
        $Tag = Get-LatestRelease
        if ($Tag) { git -C $InstallDir merge --ff-only $Tag }
    }
} else {
    Write-Host "[1/3] Cloning LocalMesh into $InstallDir..." -ForegroundColor Cyan
    git clone --filter=blob:none $RepoUrl $InstallDir
    if ($Channel -ne "main") {
        $Tag = Get-LatestRelease
        if ($Tag) {
            Write-Host "      release $Tag" -ForegroundColor Gray
            git -C $InstallDir reset --quiet --hard $Tag
        }
    }
}

Write-Host "[2/3] Installing Python environment & dependencies..." -ForegroundColor Cyan
Push-Location $InstallDir
try {
    & "$InstallDir\scripts\install.ps1"
    Write-Host "[3/3] Linking existing local Ollama / LM Studio models (0 GB extra)..." -ForegroundColor Cyan
    & "$InstallDir\.venv\Scripts\localmesh.exe" import-local
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "LocalMesh is ready!" -ForegroundColor Green
Write-Host "Launch now:" -ForegroundColor White
Write-Host "  $InstallDir\.venv\Scripts\localmesh.exe app --real" -ForegroundColor Cyan
