' Madad 2.0 — Silent Desktop Launcher
' Runs run.bat with a hidden window so no black terminal console is shown to the student.
Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "cmd /c run.bat", 0, False
Set WshShell = Nothing
