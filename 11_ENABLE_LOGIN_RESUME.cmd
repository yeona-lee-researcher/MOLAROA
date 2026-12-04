@echo off
setlocal
pushd "%~dp0"
powershell.exe -NoProfile -Command "$d=(Get-Location).Path; $a=New-ScheduledTaskAction -Execute $env:ComSpec -Argument ('/d /c call '+[char]34+$d+'\10_CONTINUE_RESEARCH.cmd'+[char]34+' --no-pause') -WorkingDirectory $d; $trigger=New-ScheduledTaskTrigger -AtLogOn -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name); $s=New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew; Register-ScheduledTask -TaskName 'MOLAR-OA Research Resume' -Action $a -Trigger $trigger -Settings $s -Description 'Resume the local MOLAR-OA development queue at user logon.' -ErrorAction Stop"
set "result=%errorlevel%"
if /I not "%~1"=="--no-pause" pause
popd
endlocal & exit /b %result%
