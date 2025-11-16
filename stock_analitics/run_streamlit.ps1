<#
run_streamlit.ps1
Automatiza: crear/activar venv, instalar dependencias y ejecutar Streamlit
Uso: .\run_streamlit.ps1    (o con -ForceInstall para forzar reinstalación)
#>
param(
    [switch]$ForceInstall
)

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

if (-not (Test-Path ".venv")) {
    Write-Host "Creando entorno virtual .venv..."
    python -m venv .venv
} else {
    Write-Host "Entorno virtual .venv ya existe."
}

# Activar el entorno virtual
Write-Host "Activando .venv..."
. "$PWD\.venv\Scripts\Activate.ps1"

# Asegurar pip actualizado
Write-Host "Actualizando pip..."
python -m pip install --upgrade pip

# Instalar dependencias si se solicita o si streamlit no está disponible
$streamlitCmd = Get-Command streamlit -ErrorAction SilentlyContinue
if ($ForceInstall -or -not $streamlitCmd) {
    if (Test-Path "requirements.txt") {
        Write-Host "Instalando dependencias desde requirements.txt..."
        python -m pip install -r requirements.txt
    } else {
        Write-Host "requirements.txt no encontrado, instalando paquetes por defecto..."
        python -m pip install streamlit pandas numpy matplotlib
    }
} else {
    Write-Host "Streamlit ya disponible en el entorno. Saltando instalación."
}

# Ejecutar Streamlit usando el módulo para evitar problemas de PATH
Write-Host "Iniciando Streamlit (presiona Ctrl+C para detener)..."
python -m streamlit run sim.py
