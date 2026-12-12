#requires -Version 7.0
<#
.SYNOPSIS
Runs the False Promise demo agent: discovers a model with the normal pipeline,
then trades that frozen model on a simulated account.

.EXAMPLE
./scripts/demo.ps1 -Ticker AAPL

.EXAMPLE
./scripts/demo.ps1 -Ticker NQ=F -Balance 25000 -Once

.EXAMPLE
./scripts/demo.ps1 -Ticker BTC-USD -Refresh -Reset

.EXAMPLE
./scripts/demo.ps1 -Ticker AAPL -Serve 8080
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory, Position = 0, ValueFromRemainingArguments)]
    [string[]] $Ticker,

    [double] $Balance = 10000,

    [int] $Poll = 0,

    [int] $Tick = 0,

    [int] $Cycles = 0,

    [double] $Cost = 0.0005,

    [int] $Serve = 0,

    [double] $Replay = 0,

    [double] $Walkforward = 0,

    [double] $Guard = 0,

    [int] $GuardWindows = 0,

    [string] $Strategy = '',

    [switch] $Ether,

    [switch] $EtherRetrain,

    [string] $Model,

    [switch] $Refresh,

    [switch] $Reset,

    [switch] $Once,

    [switch] $Report
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    foreach ($symbol in $Ticker) {
        $checkpoint = Join-Path $root "checkpoints/$symbol.json"
        if ($Report) { continue }
        if ($Strategy -or $EtherRetrain) { continue }
        if ($Refresh -or -not (Test-Path $checkpoint)) {
            Write-Host "[demo] discovering model for $symbol (normal pipeline)" -ForegroundColor Cyan
            & cargo run --quiet -- $symbol
            if ($LASTEXITCODE -ne 0) {
                throw "model discovery failed for $symbol (exit $LASTEXITCODE)"
            }
        }
    }

    $agentArgs = [System.Collections.Generic.List[string]]::new()
    $agentArgs.AddRange([string[]] $Ticker)
    $agentArgs.AddRange([string[]] @('--balance', $Balance, '--cost', $Cost))
    if ($Poll -gt 0) { $agentArgs.AddRange([string[]] @('--poll', $Poll)) }
    if ($Tick -gt 0) { $agentArgs.AddRange([string[]] @('--tick', $Tick)) }
    if ($Cycles -gt 0) { $agentArgs.AddRange([string[]] @('--cycles', $Cycles)) }
    if ($Serve -gt 0) { $agentArgs.AddRange([string[]] @('--serve', $Serve)) }
    if ($Replay -gt 0) { $agentArgs.AddRange([string[]] @('--replay', $Replay)) }
    if ($Walkforward -gt 0) { $agentArgs.AddRange([string[]] @('--walkforward', $Walkforward)) }
    if ($Guard -gt 0) { $agentArgs.AddRange([string[]] @('--guard', $Guard)) }
    if ($GuardWindows -gt 0) { $agentArgs.AddRange([string[]] @('--guard-windows', $GuardWindows)) }
    if ($Strategy) { $agentArgs.AddRange([string[]] @('--strategy', $Strategy)) }
    if ($Ether -or $EtherRetrain) { $agentArgs.Add('--ether') }
    if ($EtherRetrain) { $agentArgs.Add('--ether-retrain') }
    if ($Model) { $agentArgs.AddRange([string[]] @('--model', $Model)) }
    if ($Reset) { $agentArgs.Add('--reset') }
    if ($Once) { $agentArgs.Add('--once') }
    if ($Report) { $agentArgs.Add('--report') }

    & cargo run --quiet --bin agent -- @agentArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
