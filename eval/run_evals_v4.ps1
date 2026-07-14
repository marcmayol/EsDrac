# Corre las evaluaciones de esdrac-7b-v4 (idiomas + agentico) una sola vez.
# Reentrante y a prueba de reinicios: usa lock + marcador de hecho.
$ErrorActionPreference = 'SilentlyContinue'
$base   = 'D:\esdrac'
$model  = Join-Path $base 'esdrac-7b-v4'
$final  = Join-Path $model 'model.safetensors'
$done   = Join-Path $base 'eval-v4.done'
$lock   = Join-Path $base 'eval-v4.lock'
$py     = Join-Path $base 'venv\Scripts\python.exe'
$logIdi = Join-Path $base 'eval-idiomas-v4.log'
$logAge = Join-Path $base 'eval-tooling-v4.log'
$wlog   = Join-Path $base 'run_evals_v4.log'
function W($m){ "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m | Out-File $wlog -Append -Encoding utf8 }

# ya hechas?
if (Test-Path $done) { W 'evals ya hechas (done existe) -> salgo'; exit 0 }
# modelo final aun no existe?
if (-not (Test-Path $final)) { W 'modelo final no existe todavia -> salgo'; exit 3 }
# lock fresco (otro proceso las esta corriendo)?
if (Test-Path $lock) {
    $age = (New-TimeSpan -Start (Get-Item $lock).LastWriteTime -End (Get-Date)).TotalMinutes
    if ($age -lt 30) { W ("lock fresco ({0:N0} min) -> otras evals en curso, salgo" -f $age); exit 0 }
    W 'lock viejo (>30min) -> lo ignoro y reintento'
}
New-Item -ItemType File -Path $lock -Force | Out-Null
"$(Get-Date)" | Out-File $lock -Encoding utf8

$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'
Set-Location $base

W 'INICIO eval idiomas'
& $py eval_idiomas.py --model $model *>&1 | Tee-Object -FilePath $logIdi
W 'FIN eval idiomas'

W 'INICIO eval agentico (tooling)'
& $py eval_tooling.py --model $model *>&1 | Tee-Object -FilePath $logAge
W 'FIN eval agentico'

# marcador de hecho + limpiar lock
"idiomas: $logIdi`nagentico: $logAge`ncompletado: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $done -Encoding utf8
Remove-Item $lock -Force
W 'evals COMPLETADAS -> done escrito'

# autodesregistrar la tarea de evals (ya no hace falta tras reinicios)
Unregister-ScheduledTask -TaskName 'EsdracV4Evals' -Confirm:$false
W 'tarea EsdracV4Evals desregistrada'
