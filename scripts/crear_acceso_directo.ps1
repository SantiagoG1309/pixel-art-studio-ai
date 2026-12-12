# Crea (o actualiza) el acceso directo del escritorio sin reinstalar nada.
#
#   powershell -ExecutionPolicy Bypass -File .\scripts\crear_acceso_directo.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$desktop = [Environment]::GetFolderPath("Desktop")
$shortcutPath = Join-Path $desktop "Pixel Art Studio AI.lnk"

$pythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) {
    throw "No existe .venv. Ejecuta primero install.ps1"
}

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonw
$shortcut.Arguments = '"' + (Join-Path $root "run.py") + '"'
$shortcut.WorkingDirectory = $root
$shortcut.IconLocation = Join-Path $root "assets\icon.ico"
$shortcut.Description = "Estudio de pixel art con IA local"
$shortcut.Save()

Write-Host "Acceso directo listo: $shortcutPath" -ForegroundColor Green
