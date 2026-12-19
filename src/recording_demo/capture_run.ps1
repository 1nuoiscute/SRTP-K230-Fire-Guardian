# Run from the host after staging qa_*.elf in the demo tmpfs and exiting the
# controller. Never send q automatically: it can target the wrong console.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('inference','camera-only','control','soak','panel-check','gray')][string]$Mode,
    [Parameter(Mandatory)][ValidateSet(200,400,800)][int]$MHz,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Adb = 'adb',
    [string]$LinuxPort = 'COM5',
    [string]$RtPort = 'COM6',
    [switch]$Run
)
$ErrorActionPreference = 'Stop'
$Mode = $Mode.ToLowerInvariant()
$seconds = @{inference=0; 'camera-only'=600; control=1800; soak=7200; 'panel-check'=60; gray=70}[$Mode]
$visionMode = if ($Mode -in 'soak','panel-check') {'control'} else {$Mode}
$command = if ($Mode -eq 'gray') {
    if ($MHz -eq 800) { throw 'Gray display test supports only 200 or 400 MHz' }
    "./qa_probe.elf $MHz gray"
} elseif ($Mode -eq 'inference') {"./qa_probe.elf $MHz"} else {
    "./qa_session.elf ./qa_vision.elf $visionMode $MHz $seconds"
}
if (!$Run) { Write-Output "Dry run only: $command"; return }
if ($LinuxPort -eq $RtPort) { throw 'Use two separate ports' }
$dir = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$linux = [IO.Ports.SerialPort]::new($LinuxPort,115200)
$rt = [IO.Ports.SerialPort]::new($RtPort,115200)
$logs = @("$dir/COM5.log","$dir/COM6.log")
function Read-BoardSample {
    $values = & $Adb -s RTT_K230_ADB shell 'cat /proc/sys/kernel/random/boot_id /proc/uptime /sys/class/thermal/thermal_zone0/temp'
    if ($LASTEXITCODE -ne 0) {
        # The boot ROM can reach the serial port after ADB has disappeared.
        for ($i = 0; $i -lt 60; $i++) {
            Read-ConsolePair
            Start-Sleep -Milliseconds 100
        }
        throw 'ADB unavailable; inspect serial logs before another run'
    }
    $fields = (($values -join ' ').Trim() -split '\s+')
    if ($fields.Count -ne 4) { throw 'Missing boot ID, uptime or thermal sample' }
    $id = [guid]$fields[0]
    Add-Content "$dir/samples.txt" "$(Get-Date -Format o)    $id    $($fields[1])    $($fields[3])"
    return $id
}
function Read-ConsolePair {
    $index = 0
    foreach ($port in $linux,$rt) {
        $chunk = $port.ReadExisting()
        if ($chunk) {
            [IO.File]::AppendAllText($logs[$index], "$(Get-Date -Format HH:mm:ss.fff) $chunk")
            $script:tail[$index] += $chunk
            if ($script:tail[$index] -match 'U-Boot SPL|OpenSBI|Kernel panic') {
                throw 'Boot or panic marker detected. Stop testing.'
            }
            if ($script:tail[$index].Length -gt 4096) {
                $script:tail[$index] = $script:tail[$index].Substring($script:tail[$index].Length - 4096)
            }
        }
        $index++
    }
}
$script:tail = @('','')
$prompt = 'msh /sharefs/srtp_clean/demo_last640_20261124>'
try {
    $linux.Open()
    $rt.Open()
    foreach ($path in $logs) { [IO.File]::WriteAllText($path,'') }
    $before = Read-BoardSample
    $rt.Write([string][char]13)
    $deadline = (Get-Date).AddSeconds(4)
    do {
        Start-Sleep -Milliseconds 100
        Read-ConsolePair
        if ((Get-Date) -ge $deadline) { throw "Enter $prompt before starting" }
    } until ($script:tail[1].TrimEnd().EndsWith($prompt))
    $script:tail[1] = ''
    Set-Content "$dir/command.txt" $command
    $rt.Write($command + [char]13)
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $nextSample = 10
    do {
        Start-Sleep -Milliseconds 75
        Read-ConsolePair
        if ($timer.Elapsed.TotalSeconds -gt ($seconds+100)) { throw 'No normal return to msh' }
        if ($timer.Elapsed.TotalSeconds -ge $nextSample) {
            if ((Read-BoardSample) -ne $before) { throw 'Boot ID changed' }
            $nextSample += 10
        }
    } until ($script:tail[1].TrimEnd().EndsWith($prompt))
    $after = Read-BoardSample
    Read-ConsolePair
    & python -B "$PSScriptRoot/verify_run.py" $Mode $MHz $before $after $logs[0] $logs[1]
    if ($LASTEXITCODE -ne 0) { throw 'Log validation failed' }
} finally {
    $rt.Dispose()
    $linux.Dispose()
}
