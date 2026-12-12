# Instalador de Pixel Art Studio AI para Windows.
#
# Uso habitual (doble clic no funciona con .ps1; abre PowerShell aqui):
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
#
# Que hace:
#   1. Comprueba Python.
#   2. Crea .venv e instala las dependencias.
#   3. Genera los iconos con el propio motor.
#   4. Crea un acceso directo en el escritorio.

[CmdletBinding()]
param(
    [switch]$NoShortcut
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "== Pixel Art Studio AI ==" -ForegroundColor Cyan

# 1. Python ---------------------------------------------------------------
$python = Get-Command python -ErrorAction SilentlyContinue
if (-not $python) {
    throw "No se encontro Python. Instala Python 3.11 o superior y vuelve a ejecutar."
}
$version = (& python -c "import sys; print('.'.join(map(str, sys.version_info[:2])))").Trim()
Write-Host "Python $version detectado"

# 2. Entorno virtual ------------------------------------------------------
if (-not (Test-Path ".venv")) {
    Write-Host "Creando entorno virtual .venv ..."
    python -m venv .venv
}
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    throw "El entorno virtual no se creo correctamente."
}

Write-Host "Instalando dependencias ..."
& $venvPython -m pip install --upgrade pip --quiet
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    throw "Fallo la instalacion de dependencias."
}

# 3. Iconos ---------------------------------------------------------------
Write-Host "Generando iconos ..."
& $venvPython tools\make_icon.py

# 4. Acceso directo -------------------------------------------------------
if (-not $NoShortcut) {
    $desktop = [Environment]::GetFolderPath("Desktop")
    $shortcutPath = Join-Path $desktop "Pixel Art Studio AI.lnk"
    $target = Join-Path $root ".venv\Scripts\pythonw.exe"
    $arguments = '"' + (Join-Path $root "run.py") + '"'
    $icon = Join-Path $root "assets\icon.ico"

    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $target
    $shortcut.Arguments = $arguments
    $shortcut.WorkingDirectory = $root
    $shortcut.IconLocation = $icon
    $shortcut.Description = "Estudio de pixel art con IA local"
    $shortcut.Save()
    Write-Host "Acceso directo creado: $shortcutPath"
}

Write-Host ""
Write-Host "Listo. Abre 'Pixel Art Studio AI' desde el escritorio" -ForegroundColor Green
Write-Host "o ejecuta: .venv\Scripts\pythonw.exe run.py"
Write-Host ""
Write-Host "Recuerda tener Ollama en marcha para la asistencia IA:" -ForegroundColor Yellow
Write-Host "  ollama serve"
Write-Host "  ollama pull qwen3:4b"
Write-Host "  ollama pull qwen2.5vl:3b"
