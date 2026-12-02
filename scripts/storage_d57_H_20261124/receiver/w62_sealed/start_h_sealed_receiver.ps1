$ErrorActionPreference = 'Stop'
$master = 'H:\MPC+RL\00_catalog\migration-20261130-w62-closed'
$card = Get-NetAdapter -Physical | Where-Object Status -eq 'Up' |
    ForEach-Object {Get-NetIPConfiguration -InterfaceIndex $_.ifIndex} |
    Where-Object {$_.IPv4DefaultGateway -and $_.IPv4Address} | Select-Object -First 1
if (!$card) {throw 'The H receiver needs a physical IPv4 interface'}
$index = [int]$card.InterfaceIndex
$ip = [ipaddress](@($card.IPv4Address)[0].IPAddress)
$python = (Get-Command python.exe).Source
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}
foreach ($role in 'receive_batches','receive_persistent_sealed') {
    $script = Join-Path $master ("tools/"+$role+".py")
    $live = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" |
        Where-Object {$_.CommandLine -and $_.CommandLine.Replace('/','\').Contains($script.Replace('/','\'))}
    if ($live) {
        [pscustomobject]@{Receiver=$role; State='running'; ProcessId=$live.ProcessId}
        continue
    }
    # WMI owns the hidden process independently of the terminal or desktop that called this script.
    $body = @"
`$env:W62_H_DIRECT_IFINDEX='$index'
`$env:W62_H_DIRECT_IP='$ip'
`$PSDefaultParameterValues['Out-File:Encoding']='utf8'
& '$($python.Replace("'","''"))' -u '$script' >> '$master/$role-$stamp.out.log' 2>> '$master/$role-$stamp.err.log'
exit `$LASTEXITCODE
"@
    $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($body))
    $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $encoded"
        CurrentDirectory = $master
        ProcessStartupInformation = $startup
    }
    if ($result.ReturnValue -ne 0) {throw "Could not start $role (WMI $($result.ReturnValue))"}
    [pscustomobject]@{Receiver=$role;State='launched';HostProcessId=$result.ProcessId}
}
