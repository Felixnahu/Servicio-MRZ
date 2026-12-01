# Sube las trazas y el log del servicio a una rama aparte (por defecto `trazas-totem`) para poder
# analizarlos a distancia. Ejecutar en el totem, desde la carpeta del proyecto:
#     powershell -ExecutionPolicy Bypass -File .\publicar_logs.ps1 -Remoto https://github.com/USUARIO/REPO-PRIVADO.git
#
# - Sube SOLO: data\trazas*.jsonl, el log filtrado (lineas de lectura, avisos y errores),
#   data\recursos.csv (si existe) y un info.txt con la version y el equipo. NUNCA fotos
#   (data\fallidas) ni datos de documentos: el servicio no los escribe en el log.
# - Cada subida REEMPLAZA la rama (un solo commit, sin historial).
# - Si el repositorio de destino es PUBLICO se niega, salvo -AceptoRepoPublico. Usa uno privado.
# - La primera vez conviene ejecutarlo a mano: Git pide iniciar sesion y Windows la recuerda.
param(
    [string]$Remoto = "",
    [string]$Rama = "trazas-totem",
    [int]$Lineas = 1500,
    [switch]$AceptoRepoPublico
)
$ErrorActionPreference = "Continue"  # git escribe su progreso por stderr; se revisa $LASTEXITCODE
Set-Location -Path $PSScriptRoot

if (-not $Remoto) { $Remoto = (git remote get-url origin) }
if ($Remoto -match 'github\.com[:/]([^/]+)/([^/]+?)(\.git)?$') {
    $publico = $false
    try {
        $r = Invoke-WebRequest "https://github.com/$($Matches[1])/$($Matches[2])" -UseBasicParsing -TimeoutSec 20
        $publico = ($r.StatusCode -eq 200)
    } catch { $publico = $false }  # 404 sin sesion = privado (o sin internet: el push fallara)
    if ($publico -and -not $AceptoRepoPublico) {
        throw "El repositorio $Remoto es PUBLICO. Crea uno privado y pasa -Remoto, o usa -AceptoRepoPublico."
    }
}

$data = Join-Path $PSScriptRoot "data"
$work = Join-Path $data "publicar"
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $work | Out-Null

foreach ($f in "trazas.jsonl", "trazas.anterior.jsonl") {
    if (Test-Path (Join-Path $data $f)) { Copy-Item (Join-Path $data $f) $work }
}
$log = Join-Path $data "servicio.log"
if (Test-Path $log) {
    Get-Content $log -Tail $Lineas -ErrorAction SilentlyContinue |
        Where-Object { $_ -match 'leer:|peticion:|respuesta:|Modelos listos|arrancando|se detuvo|WARNING|ERROR|Traceback' } |
        Set-Content (Join-Path $work "servicio.log") -Encoding UTF8
}
$rec = Join-Path $data "recursos.csv"
if (Test-Path $rec) { Get-Content $rec -Tail 600 | Set-Content (Join-Path $work "recursos.csv") -Encoding UTF8 }

$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
$os = Get-CimInstance Win32_OperatingSystem
@(
    "publicado: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "version: $(git log -1 --format='%h %s')",
    "rama: $(git rev-parse --abbrev-ref HEAD)",
    "cpu: $($cpu.Name) ($($cpu.NumberOfCores) nucleos)",
    ("ram: {0:N1} GB libres de {1:N1} GB" -f ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))
) | Set-Content (Join-Path $work "info.txt") -Encoding UTF8

Push-Location $work
git init -q
git checkout -q --orphan $Rama
git add -A
git -c user.name="totem-mrz" -c user.email="totem-mrz@localhost" commit -q -m "logs $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
git push -q --force $Remoto "HEAD:refs/heads/$Rama"
$ok = ($LASTEXITCODE -eq 0)
Pop-Location
Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue

if ($ok) { Write-Host "Logs publicados en la rama '$Rama'." }
else { Write-Host "No se pudo subir (sin internet o sin sesion de Git). Ejecuta este script a mano una vez."; exit 1 }
