. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "benchmark") + $args
Invoke-ProjectPython -Arguments $commandArguments
