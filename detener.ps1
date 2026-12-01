# Detiene el servicio MRZ: el bucle de iniciar.bat y el proceso de Python. Como el servicio corre sin
# ventana (iniciar_oculto.vbs), esta es la forma de pararlo. No quita el inicio automatico (para eso:
# quitar_inicio_automatico.ps1) y no toca ningun archivo.
#     powershell -ExecutionPolicy Bypass -File .\detener.ps1
if (Get-ScheduledTask -TaskName "ServicioMRZ" -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName "ServicioMRZ" -ErrorAction SilentlyContinue
}
# Se excluye este mismo proceso: su linea de comandos tambien contiene el patron.
$procesos = Get-CimInstance Win32_Process |
    Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match 'servicio_mrz\.app|iniciar\.bat' }
$procesos | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Write-Host "Servicio detenido ($(@($procesos).Count) procesos)."
