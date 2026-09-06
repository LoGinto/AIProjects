# Create the venv if needed, install pinned deps, launch the app.
# Windows counterpart of run.sh -- keep the two in step.
#
# If PowerShell refuses to run this ("running scripts is disabled"), use:
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# Prefer `py -3.12`: some pinned wheels (ctranslate2, torchcodec) are built per
# Python version, so a newer default Python can leave pip with nothing to install.
if (Get-Command py -ErrorAction SilentlyContinue) {
    $exe = "py"; $venvArgs = @("-3.12", "-m", "venv", "venv")
} else {
    $exe = "python"; $venvArgs = @("-m", "venv", "venv")
}

if (-not (Test-Path venv)) {
    Write-Host "Creating venv with $exe $($venvArgs -join ' ')..."
    & $exe @venvArgs
}

& .\venv\Scripts\python.exe -m pip install --upgrade pip
& .\venv\Scripts\python.exe -m pip install -r requirements.txt

& .\venv\Scripts\python.exe app.py
