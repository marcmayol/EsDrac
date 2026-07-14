# Orquesta toda la cadena de esdrac-7b-v4 tras un reinicio, a prueba de BSOD:
#   entrenar (reanudando desde el ultimo checkpoint) -> evaluar (idiomas + agentico)
# Se autodesregistra la tarea EsdracV4Resume solo cuando TODO esta hecho.
$ErrorActionPreference = 'SilentlyContinue'
$base   = 'D:\esdrac'
$final  = Join-Path $base 'esdrac-7b-v4\model.safetensors'
$done   = Join-Path $base 'eval-v4.done'
$logf   = Join-Path $base 'autoresume.log'
$runev  = Join-Path $base 'run_evals_v4.ps1'
function W($m) { "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m | Out-File $logf -Append -Encoding utf8 }
W "disparada la tarea de auto-reanudacion"

# 0) TODO hecho (entreno + evals)? -> desregistrar y salir
if (Test-Path $done) { W "pipeline completo (eval-v4.done) -> desregistro tarea"; Unregister-ScheduledTask -TaskName 'EsdracV4Resume' -Confirm:$false; exit }

# 1) entreno terminado (existe modelo final) pero faltan evals -> correr evals
if (Test-Path $final) {
    W "modelo final existe pero faltan evals -> lanzo run_evals_v4"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runev *>&1 | Out-Null
    if (Test-Path $done) { W "evals hechas -> desregistro tarea"; Unregister-ScheduledTask -TaskName 'EsdracV4Resume' -Confirm:$false }
    else { W "evals no completadas (¿otro reinicio?) -> la tarea seguira para reintentar" }
    exit
}

# 2) ya hay un training corriendo? -> salir
$running = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*train_esdrac_lora*' }
if ($running) { W "ya hay training corriendo -> salgo"; exit }

# 3) esperar 60s a que el sistema/GPU se asienten tras el arranque
Start-Sleep -Seconds 60

# 4) reanudar desde el ultimo checkpoint
$ckpt = Get-ChildItem (Join-Path $base 'esdrac-7b-v4_ckpt\checkpoint-*') -Directory |
        Sort-Object { [int]($_.Name -replace 'checkpoint-','') } | Select-Object -Last 1
if (-not $ckpt) { W "no hay checkpoint -> salgo"; exit }

W ("reanudando entreno desde " + $ckpt.Name)
Set-Location $base
$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
& "$base\venv\Scripts\python.exe" train_esdrac_lora.py --in esdrac-7b-abliterated --out esdrac-7b-v4 `
    --data train_v4.jsonl --epochs 2 --resume ("esdrac-7b-v4_ckpt\" + $ckpt.Name) *>&1 |
    Tee-Object -FilePath (Join-Path $base 'lora-v4.log') -Append

# 5) entreno terminado en esta corrida -> correr evals y luego desregistrar
if (Test-Path $final) {
    W "entreno terminado, modelo final creado -> lanzo evals"
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $runev *>&1 | Out-Null
    if (Test-Path $done) { W "pipeline completo -> desregistro tarea"; Unregister-ScheduledTask -TaskName 'EsdracV4Resume' -Confirm:$false }
    else { W "evals no completadas -> la tarea seguira para reintentar" }
}
else { W "el proceso salio sin crear el modelo final (¿otro reinicio?) -> la tarea seguira para reintentar" }
