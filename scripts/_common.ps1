$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$script:ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($env:PYTHON) {
    $script:PythonCommand = $env:PYTHON
}
elseif (Test-Path (Join-Path $script:ProjectRoot ".venv\Scripts\python.exe")) {
    $script:PythonCommand = Join-Path $script:ProjectRoot ".venv\Scripts\python.exe"
}
elseif (Test-Path (Join-Path $script:ProjectRoot ".venv\bin\python")) {
    $script:PythonCommand = Join-Path $script:ProjectRoot ".venv\bin\python"
}
else {
    $script:PythonCommand = "python"
}

function Invoke-ProjectPython {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $Arguments
    )

    Push-Location $script:ProjectRoot
    try {
        & $script:PythonCommand @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Python command failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}
