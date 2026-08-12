. "$PSScriptRoot\_common.ps1"
$commandArguments = @("-m", "rag_benchmark.ingestion.importer") + $args
Invoke-ProjectPython -Arguments $commandArguments
