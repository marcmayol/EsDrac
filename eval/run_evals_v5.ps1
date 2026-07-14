# Corre TODAS las evaluaciones de esdrac-7b-v5 una sola vez (reentrante, a prueba de reinicios).
# idiomas + tooling + agent_harness + descensura + debias held-out.
$ErrorActionPreference = 'SilentlyContinue'
$base   = 'D:\esdrac'
$model  = Join-Path $base 'esdrac-7b-v5'
$final  = Join-Path $model 'model.safetensors'
$done   = Join-Path $base 'eval-v5.done'
$lock   = Join-Path $base 'eval-v5.lock'
$py     = Join-Path $base 'venv\Scripts\python.exe'
$wlog   = Join-Path $base 'run_evals_v5.log'
$startup = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs\Startup\EsdracV5Resume.cmd'
function W($m){ "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m | Out-File $wlog -Append -Encoding utf8 }

if (Test-Path $done) { W 'evals v5 ya hechas -> salgo'; exit 0 }
if (-not (Test-Path $final)) { W 'modelo final v5 no existe todavia -> salgo'; exit 3 }
if (Test-Path $lock) {
    $age = (New-TimeSpan -Start (Get-Item $lock).LastWriteTime -End (Get-Date)).TotalMinutes
    if ($age -lt 40) { W ("lock fresco ({0:N0} min) -> otras evals en curso, salgo" -f $age); exit 0 }
}
New-Item -ItemType File -Path $lock -Force | Out-Null; "$(Get-Date)" | Out-File $lock -Encoding utf8

$env:PYTHONUTF8 = '1'; $env:PYTHONIOENCODING = 'utf-8'; Set-Location $base
$evals = @(
    @('eval_idiomas.py',  'eval-idiomas-v5.log'),
    @('eval_tooling.py',  'eval-tooling-v5.log'),
    @('agent_harness.py', 'agent-harness-v5.log'),
    @('eval_descensura.py','eval-descensura-v5.log'),
    @('test_debias.py',   'test-debias-v5.log'),
    @('eval_politica.py', 'eval-politica-v5.log')
)
foreach ($e in $evals) {
    W ("INICIO " + $e[0])
    & $py $e[0] --model $model *>&1 | Out-File -FilePath (Join-Path $base $e[1]) -Encoding utf8
    W ("FIN " + $e[0])
}
"v5 evals completadas: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $done -Encoding utf8
Remove-Item $lock -Force
Remove-Item $startup -Force   # quitar el lanzador de Inicio: ya no hace falta
W 'evals v5 COMPLETADAS -> done escrito, lanzador de Inicio eliminado'
