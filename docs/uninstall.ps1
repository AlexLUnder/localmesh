# LocalMesh uninstaller for Windows (removes what install.ps1 added)
# Usage: irm https://alexlunder.github.io/localmesh/uninstall.ps1 | iex
#
# Removes the app folder (%USERPROFILE%\.localmesh\app: the code and its .venv).
# Your data stays: chats, library, models and tokens in %USERPROFILE%\.localmesh. Delete that folder yourself to
# remove them. Environment: LOCALMESH_HOME = the install folder, if you chose another one.

$ErrorActionPreference = "Stop"

$InstallDir = if ($env:LOCALMESH_HOME) { $env:LOCALMESH_HOME } else { Join-Path $env:USERPROFILE ".localmesh\app" }
$InstallDir = $InstallDir.TrimEnd('\', '/')
$DataDir = Join-Path $env:USERPROFILE ".localmesh"

Write-Host "==> LocalMesh uninstaller" -ForegroundColor Cyan
if (-not (Test-Path $InstallDir)) {
    Write-Host "Nothing to remove: $InstallDir does not exist."
} else {
    # Only ever delete a LocalMesh checkout: never a home folder or a data folder passed by mistake.
    $Pyproject = Join-Path $InstallDir "pyproject.toml"
    if (-not (Test-Path $Pyproject) -or -not (Select-String -Path $Pyproject -Pattern '^name = "localmesh"' -Quiet)) {
        Write-Error "$InstallDir is not a LocalMesh install (no LocalMesh pyproject.toml): not removing it."
        exit 1
    }
    $Item = Get-Item -LiteralPath $InstallDir -Force
    if ($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
        Write-Error "$InstallDir is a link or junction: not removing it (remove it, or the folder it points to, yourself)."
        exit 1
    }
    # a developer's own checkout: never wipe work that is not committed and pushed
    if ((Test-Path (Join-Path $InstallDir ".git")) -and (Get-Command git -ErrorAction SilentlyContinue)) {
        # PowerShell 5.1 turns a native command's stderr into an error under "Stop": relax it for these two calls
        $Prev = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $Dirty = git -C $InstallDir status --porcelain 2>$null
        $Ahead = git -C $InstallDir log --oneline '@{u}..HEAD' 2>$null
        if ($LASTEXITCODE -ne 0) { $Ahead = $null }  # no upstream (a release tag checked out): nothing unpushed to lose
        $global:LASTEXITCODE = 0  # that expected git failure must not become the script's exit code
        $ErrorActionPreference = $Prev
        if ($Dirty -or $Ahead) {
            Write-Error "$InstallDir has uncommitted or unpushed changes: not removing it."
            exit 1
        }
    }
    $Venv = (Join-Path $InstallDir ".venv").ToLower()
    $Running = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.ToLower().StartsWith($Venv) }
    if ($Running) {
        Write-Error "LocalMesh is still running from $InstallDir (pid $($Running[0].Id)). Stop it first (close the tray icon or the window)."
        exit 1
    }
    Remove-Item -Recurse -Force $InstallDir
    Write-Host "Removed $InstallDir"
}
$Task = $null
try { $Task = Get-ScheduledTask -TaskName "LocalMesh" -ErrorAction SilentlyContinue } catch { }
if ($Task) {
    Write-Host "Note: a scheduled task named LocalMesh still exists. Remove it with: Unregister-ScheduledTask -TaskName LocalMesh"
}
Write-Host ""
Write-Host "LocalMesh is uninstalled. Your data is still in $DataDir (chats, library, models, tokens)." -ForegroundColor Green
Write-Host "To delete it too: Remove-Item -Recurse -Force `"$DataDir`""
