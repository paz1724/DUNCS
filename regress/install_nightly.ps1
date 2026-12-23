# Register the nightly DUNCS regression run (regress/regress.py run --nightly) in Windows Task Scheduler.
# It runs as the current user, only while that user is logged on (no stored password), every night at $At,
# and wakes the machine for it. Reports: data/regress/LATEST.md, data/regress/reports/, data/regress/history.csv.
#   powershell -ExecutionPolicy Bypass -File regress\install_nightly.ps1            # register (or update)
#   powershell -ExecutionPolicy Bypass -File regress\install_nightly.ps1 -Remove    # unregister
param([string]$At = "02:30", [switch]$Remove)
$Name = "DUNCS nightly regression"
$Repo = "C:\GitHub\DUNCS"
$Python = "C:\Users\Daniel\AppData\Local\Microsoft\WindowsApps\python.exe"   # the interpreter the bench runs on
if ($Remove) {
    Unregister-ScheduledTask -TaskName $Name -Confirm:$false
    Write-Output "removed: $Name"
    return
}
$action = New-ScheduledTaskAction -Execute $Python -Argument "regress\regress.py run --nightly" -WorkingDirectory $Repo
$trigger = New-ScheduledTaskTrigger -Daily -At $At
$settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 1) `
    -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $Name -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
    -Description "Short CPU regression of the DUNCS bench against regress/golden/golden.json" -Force | Out-Null
Write-Output "registered: $Name, daily at $At"
