param([double]$Hours = 12)

Add-Type -Namespace W -Name K -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1
$flag = $ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED
$deadline = (Get-Date).AddHours($Hours)
Write-Host ("keep-awake until {0}" -f $deadline.ToString('yyyy-MM-dd HH:mm:ss'))
while ((Get-Date) -lt $deadline) {
    [W.K]::SetThreadExecutionState($flag) | Out-Null
    Start-Sleep -Seconds 30
}
[W.K]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
Write-Host "keep-awake finished"
