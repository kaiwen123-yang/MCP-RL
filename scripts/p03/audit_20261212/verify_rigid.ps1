# PowerShell 7, D57 read-only. Output to stdout only. No files changed locally or remotely.
$ErrorActionPreference = 'Stop'
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$Command = 'cd /root/autodl-tmp && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && nice -n 15 ./MCP-RL-p03-339f26553b45/work/envs/d57/bin/python -B -'
foreach ($Name in @('a_channels','b_trials','c_mechanics','d_fixed_inputs')) {
    $Script = Join-Path $PSScriptRoot "$Name.py"
    $Saved = Get-Content -LiteralPath (Join-Path $PSScriptRoot "../../../results/terrain_memory/p03/audit-20261212/$Name.json") -Raw | ConvertFrom-Json -Depth 100
    $Result = Get-Content -LiteralPath $Script -Raw | ssh -o BatchMode=yes autodl-d57 $Command
    if ($LASTEXITCODE -ne 0) { throw "Remote read failed for $Name" }
    $Current = $Result | ConvertFrom-Json -Depth 100
    $CurrentJson = $Current | ConvertTo-Json -Depth 100 -Compress
    $SavedJson = $Saved | ConvertTo-Json -Depth 100 -Compress
    [pscustomobject]@{Script = $Name; SameSerializedValues = $CurrentJson -ceq $SavedJson; PhysicsSteps = $Current.physics_steps; Updates = $Current.updates}
    if ($CurrentJson -cne $SavedJson) { Write-Warning "Compare float precision and source SHA before interpreting $Name" }
}
