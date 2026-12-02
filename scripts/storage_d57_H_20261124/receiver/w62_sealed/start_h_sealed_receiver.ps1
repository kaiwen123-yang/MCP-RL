$ErrorActionPreference='Stop'
$master='H:\MPC+RL\00_catalog\migration-20261130-w62-closed'
$script=Join-Path $master 'tools\receive_persistent_sealed.py'
$running=Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*receive_persistent_sealed.py*' }
if($running) { $running.ProcessId; return }
$card=Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object { Get-NetIPConfiguration -InterfaceIndex $_.ifIndex } | Where-Object {$_.IPv4DefaultGateway -and $_.IPv4Address} | Select-Object -First 1
if(!$card){throw 'The registered H receiver needs its physical IPv4 interface'}
$env:W62_H_DIRECT_IFINDEX=[string]$card.InterfaceIndex
$env:W62_H_DIRECT_IP=[string](@($card.IPv4Address)[0].IPAddress)
$python=(Get-Command python.exe).Source
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$p=Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList ('-u "'+$script+'"') -RedirectStandardOutput (Join-Path $master "persistent-$stamp.out.log") -RedirectStandardError (Join-Path $master "persistent-$stamp.err.log") -PassThru
$p.Id

