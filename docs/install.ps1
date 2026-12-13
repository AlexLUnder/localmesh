# LocalMesh 1-Liner Installer for Windows (PowerShell)
# Usage: irm https://alexlunder.github.io/localmesh/install.ps1 | iex
#
# Installs the newest GitHub release (the one update channel, D10) as a git checkout in %USERPROFILE%\.localmesh\app.
# Run it again to update: an existing install updates through `localmesh update` (refused while a job runs).
# Your data (%USERPROFILE%\.localmesh: chats, library, models, tokens) is never touched.
#
# Environment (all optional): LOCALMESH_HOME (install folder), LOCALMESH_UPDATE_CHANNEL=main (every commit, developers
# only), LOCALMESH_REF (exactly this branch/tag/commit, for testing), LOCALMESH_REPO_URL (clone from here, for testing).

$ErrorActionPreference = "Stop"

$InstallDir = if ($env:LOCALMESH_HOME) { $env:LOCALMESH_HOME } else { Join-Path $env:USERPROFILE ".localmesh\app" }
$RepoUrl = if ($env:LOCALMESH_REPO_URL) { $env:LOCALMESH_REPO_URL } else { "https://github.com/AlexLUnder/localmesh.git" }
$ReleasesApi = "https://api.github.com/repos/AlexLUnder/localmesh/releases/latest"
$Channel = if ($env:LOCALMESH_UPDATE_CHANNEL) { $env:LOCALMESH_UPDATE_CHANNEL } else { "stable" }
$Ref = $env:LOCALMESH_REF

Write-Host "=========================================" -ForegroundColor Green
Write-Host "  LocalMesh - Local AI Installer" -ForegroundColor Cyan
Write-Host "  Free - Open Source (MIT) - Runs on your devices" -ForegroundColor Gray
Write-Host "=========================================" -ForegroundColor Green

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "git is required. Install Git for Windows (https://git-scm.com, or: winget install Git.Git) and retry."
    exit 1
}

# Native commands report failure through the exit code, not an exception: stop on the first one that fails.
function Invoke-Native([scriptblock]$Cmd) {
    & $Cmd
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit $LASTEXITCODE): $Cmd" }
}
# The release tag GitHub calls "latest" (the same one the in-app updater offers); $null when offline.
function Get-LatestReleaseTag {
    try {
        $r = Invoke-RestMethod -Uri $ReleasesApi -Headers @{ "User-Agent" = "LocalMesh-Installer" } -TimeoutSec 10
        if ($r.tag_name -match '^v\d+\.\d+\.\d+$') { return $r.tag_name }
    } catch { }
    return $null
}
function Get-HighestLocalTag { git -C $InstallDir tag -l "v*.*.*" --sort=-v:refname | Select-Object -First 1 }
function Select-Ref([string]$R) {
    $ErrorActionPreference = "Continue"  # Windows PowerShell 5.1 turns redirected git stderr into a terminating error
    git -C $InstallDir checkout --quiet --detach $R 2>$null
    if ($LASTEXITCODE -ne 0) { Invoke-Native { git -C $InstallDir checkout --quiet --detach "origin/$R" } }
}

$ParentDir = Split-Path -Parent $InstallDir
if (-not (Test-Path $ParentDir)) { New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null }

$VenvCli = Join-Path $InstallDir ".venv\Scripts\localmesh.exe"
if (Test-Path (Join-Path $InstallDir ".git")) {
    Write-Host "[1/3] Updating existing LocalMesh in $InstallDir..." -ForegroundColor Cyan
    if ($Ref) {
        Invoke-Native { git -C $InstallDir fetch --quiet --tags origin }
        Select-Ref $Ref
    } elseif (Test-Path $VenvCli) {
        # the same path as Settings > Check Updates: release tag, fast-forward only, refused while a job runs
        Invoke-Native { & $VenvCli update }
    } elseif ($Channel -eq "main") {
        Invoke-Native { git -C $InstallDir pull --ff-only origin main }
    } else {
        Invoke-Native { git -C $InstallDir fetch --quiet --tags origin }
        $Tag = Get-LatestReleaseTag
        if (-not $Tag) { $Tag = Get-HighestLocalTag }
        if ($Tag) { Invoke-Native { git -C $InstallDir merge --ff-only $Tag } }
    }
} else {
    Write-Host "[1/3] Cloning LocalMesh into $InstallDir..." -ForegroundColor Cyan
    Invoke-Native { git clone --quiet --filter=blob:none $RepoUrl $InstallDir }
    if ($Ref) {
        Write-Host "      ref $Ref" -ForegroundColor Gray
        Select-Ref $Ref
    } elseif ($Channel -ne "main") {
        $Tag = Get-LatestReleaseTag
        if (-not $Tag) { $Tag = Get-HighestLocalTag }
        if ($Tag) {
            Write-Host "      release $Tag" -ForegroundColor Gray
            Invoke-Native { git -C $InstallDir checkout --quiet --detach $Tag }
        }
    }
}

Write-Host "[2/3] Installing Python environment & dependencies..." -ForegroundColor Cyan
Push-Location $InstallDir
try {
    & "$InstallDir\scripts\install.ps1"
    if ($LASTEXITCODE -ne 0) { throw "scripts\install.ps1 failed (exit $LASTEXITCODE)" }
    Write-Host "[3/3] Linking existing local Ollama / LM Studio models (0 GB extra)..." -ForegroundColor Cyan
    & "$InstallDir\.venv\Scripts\localmesh.exe" import-local
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "LocalMesh is ready!" -ForegroundColor Green
Write-Host "Launch now:" -ForegroundColor White
Write-Host "  $InstallDir\.venv\Scripts\localmesh.exe app --real" -ForegroundColor Cyan
Write-Host "Update later: localmesh.exe update   -   Uninstall: irm https://alexlunder.github.io/localmesh/uninstall.ps1 | iex" -ForegroundColor Gray
