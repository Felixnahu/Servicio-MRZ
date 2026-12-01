' Arranca el servicio MRZ (iniciar.bat) SIN ventana: no hay terminal que alguien pueda cerrar por
' error. Lo usan la tarea programada de Windows y actualizar.ps1. Para detenerlo: detener.ps1.
' No arranca una segunda copia si iniciar.bat ya esta en marcha.
Option Explicit

Dim shell, fso, carpeta, procesos, p, enMarcha
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
carpeta = fso.GetParentFolderName(WScript.ScriptFullName)

enMarcha = False
Set procesos = GetObject("winmgmts:\\.\root\cimv2").ExecQuery( _
    "Select CommandLine from Win32_Process Where Name = 'cmd.exe'")
For Each p In procesos
    If Not IsNull(p.CommandLine) Then
        If InStr(1, p.CommandLine, "iniciar.bat", vbTextCompare) > 0 Then enMarcha = True
    End If
Next

If Not enMarcha Then
    shell.CurrentDirectory = carpeta
    ' 0 = ventana oculta; False = no esperar a que termine (el bucle de iniciar.bat no termina)
    shell.Run "cmd.exe /c """ & carpeta & "\iniciar.bat""", 0, False
End If
