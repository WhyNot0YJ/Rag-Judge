. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.bootstrap") + $args
Invoke-ProjectPython -Arguments $commandArguments
