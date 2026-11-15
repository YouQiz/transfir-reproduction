# After A2 and the accidental seed-12 run, the two runs that matter:
#   B seeds 1,2      paired against released-configuration baselines (0.1598 / 0.1630)
#   Btrunc seed 42   control: same 15% of queries, but the chain is truncated to its
#                    most recent interaction instead of blanked.  If this matches B,
#                    B is dropout, not cold-start simulation, and the claim must change.
$ErrorActionPreference = 'Continue'
$root = 'D:\deepseek-harness\default-workspace\repro'
$script = Join-Path $root 'run_ab.ps1'

powercfg /change standby-timeout-ac 0 | Out-Null
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script -Variant B -Seeds '1,2'
Write-Host ('=== B exit={0} ===' -f $LASTEXITCODE)
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script -Variant Btrunc -Seeds '42'
Write-Host ('=== Btrunc exit={0} ===' -f $LASTEXITCODE)
powercfg /change standby-timeout-ac 15 | Out-Null
Write-Host 'AB3 ALL FINISHED'
