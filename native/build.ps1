# Build the standalone SpaceLang runner (no Python required at runtime).
#
#   powershell -ExecutionPolicy Bypass -File native/build.ps1
#
# Needs a C++20 compiler on PATH (g++/clang++/cl).  `-static` makes the result
# independent of the compiler's runtime DLLs; falls back to dynamic linking if
# your toolchain lacks static libstdc++.
$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$csrc = Join-Path (Split-Path -Parent $here) "csrc"
$compiler = if ($env:CXX) { $env:CXX } else { "g++" }
$output = Join-Path $here "spvm.exe"
$src = Join-Path $here "spvm.cpp"
$base = [System.IO.Path]::GetFileNameWithoutExtension($compiler).ToLowerInvariant()

if ($base -eq "cl") {
    & $compiler /nologo /utf-8 /EHsc /O2 /std:c++20 "/I$csrc" $src "/Fe:$output"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "build failed ($compiler exited with $LASTEXITCODE)"
    }
} else {
    & $compiler -O2 -std=c++20 "-I$csrc" -static -o $output $src
    if ($LASTEXITCODE -ne 0) {
        & $compiler -O2 -std=c++20 "-I$csrc" -o $output $src
        if ($LASTEXITCODE -ne 0) {
            Write-Error "build failed ($compiler exited with $LASTEXITCODE)"
        }
    }
}

Write-Host ("built {0} ({1:N0} bytes)" -f $output, (Get-Item $output).Length)
