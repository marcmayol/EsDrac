# Orquesta la cadena de esdrac-7b-v5 tras un reinicio (lanzado desde la carpeta Inicio, sin admin):
#   entrenar (reanudando desde el ultimo checkpoint) -> evaluar todo.
# Quita el lanzador de Inicio cuando TODO esta hecho.
$ErrorActionPreference = 'SilentlyContinue'
$base    = 'D:\esdrac'
$final   = Join-Path $base 'esdrac-7b-v5\model.safetensors'
$done    = Join-Path $base 'eval-v5.done'
$logf    = Join-Path $base 'autoresume_v5.log'
$runev   = Join-Path $base 'run_evals_v5.ps1'
$startup = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Startup\EsdracV5Resume.cmd'
function W($m) { "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m | Out-File $logf -Append -Encoding utf8 }
W "lanzador de Inicio disparado"

# 0) TODO hecho -> quitar lanzador y salir
if (Test-Path $done) { W "pipeline v5 completo -> quito lanzador de Inicio"; Remove-Item $startup -Force; exit }

# 1) entreno hecho pero faltan evals -> correr evals
if (Test-Path $final) {
    W "modelo final v5 existe, faltan evals -> run_evals_v5"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runev *>&1 | Out-Null
    if (Test-Path $done) { W "evals hechas -> quito lanzador"; Remove-Item $startup -Force }
    exit
}

# 2) ya hay training corriendo? -> salir
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train_esdrac_lora*' }
if ($running) { W "ya hay training v5 corriendo -> salgo"; exit }

# 3) esperar 60s a que la GPU se asiente tras el arranque
Start-Sleep -Seconds 60

# 4) reanudar desde el ultimo checkpoint
$ckpt = Get-ChildItem (Join-Path $base 'esdrac-7b-v5_ckpt\checkpoint-*') -Directory |
        Sort-Object { [int]($_.Name -replace 'checkpoint-','') } | Select-Object -Last 1
if (-not $ckpt) { W "no hay checkpoint v5 -> salgo"; exit }

W ("reanudando entreno v5 desde " + $ckpt.Name)
Set-Location $base
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
& "$base\venv\Scripts\python.exe" train_esdrac_lora.py --in esdrac-7b-abliterated --out esdrac-7b-v5 `
    --data train_v5.jsonl --epochs 2 --resume ("esdrac-7b-v5_ckpt\" + $ckpt.Name) *>&1 |
    Tee-Object -FilePath (Join-Path $base 'lora-v5.log') -Append

# 5) entreno terminado -> evals -> quitar lanzador
if (Test-Path $final) {
    W "entreno v5 terminado -> run_evals_v5"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runev *>&1 | Out-Null
    if (Test-Path $done) { W "pipeline v5 completo -> quito lanzador"; Remove-Item $startup -Force }
} else { W "el proceso salio sin modelo final (¿otro reinicio?) -> el lanzador seguira" }
