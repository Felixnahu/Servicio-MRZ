' Ejecuta un script de PowerShell SIN ventana (ni un parpadeo). Uso:
'     wscript.exe //B //Nologo ejecutar_oculto.vbs publicar_logs.ps1 [argumentos del script]
Option Explicit

Dim shell, fso, carpeta, argumentos, i
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
carpeta = fso.GetParentFolderName(WScript.ScriptFullName)

If WScript.Arguments.Count = 0 Then WScript.Quit 1
argumentos = ""
For i = 1 To WScript.Arguments.Count - 1
    argumentos = argumentos & " " & WScript.Arguments(i)
Next

shell.CurrentDirectory = carpeta
shell.Run "powershell.exe -NoProfile -ExecutionPolicy Bypass -File """ & carpeta & "\" & _
    WScript.Arguments(0) & """" & argumentos, 0, False
