# Registra una tarea de Windows que sube los logs cada N minutos (sin ventana) con publicar_logs.ps1.
#     powershell -ExecutionPolicy Bypass -File .\instalar_publicacion_logs.ps1 -Remoto https://github.com/USUARIO/REPO-PRIVADO.git
#     powershell -ExecutionPolicy Bypass -File .\instalar_publicacion_logs.ps1 -Quitar
# Antes, ejecuta .\publicar_logs.ps1 -Remoto ... una vez a mano para que Git guarde la sesion.
param(
    [string]$Remoto = "",
    [int]$Minutos = 5,
    [switch]$AceptoRepoPublico,
    [switch]$Quitar
)
$ErrorActionPreference = "Stop"
$nombre = "ServicioMRZ-Logs"

if ($Quitar) {
    if (Get-ScheduledTask -TaskName $nombre -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $nombre -Confirm:$false
        Write-Host "Tarea '$nombre' eliminada."
    } else { Write-Host "No hay tarea '$nombre'." }
    return
}

$carpeta = Split-Path -Parent $MyInvocation.MyCommand.Path
$args2 = "publicar_logs.ps1"
if ($Remoto) { $args2 += " -Remoto `"$Remoto`"" }
if ($AceptoRepoPublico) { $args2 += " -AceptoRepoPublico" }
$vbs = Join-Path $carpeta "ejecutar_oculto.vbs"
$accion = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "//B //Nologo `"$vbs`" $args2" -WorkingDirectory $carpeta
$disparador = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) `
    -RepetitionInterval (New-TimeSpan -Minutes $Minutos) -RepetitionDuration (New-TimeSpan -Days 3650)
$config = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 5) -StartWhenAvailable -MultipleInstances IgnoreNew
$usuario = "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $usuario -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $nombre -Action $accion -Trigger $disparador -Settings $config `
    -Principal $principal -Force | Out-Null
Write-Host "Tarea '$nombre' registrada: sube los logs cada $Minutos min. Para quitarla: -Quitar"
