# Run from the repository root. Compile for baseline x64, no target-cpu=native.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$portable = Join-Path $root 'tmp\prbuild'
$py = (Resolve-Path (Join-Path $root 'runtime\python\python.exe')).Path
$target = Join-Path $root 'tmp\audio-core-target'
$env:CARGO_TARGET_DIR = $target
$env:PYO3_PYTHON = $py
$env:RUSTFLAGS = ''
if (Test-Path -LiteralPath "$portable\rust\bin\cargo.exe") {
    $env:PATH = "$portable\rust\bin;$portable\w64devkit\bin;$env:PATH"
    $env:CARGO_HOME = Join-Path $portable 'cargo-home'
}
$hostLine = rustc -vV | Where-Object { $_ -like 'host:*' }
$triple = $hostLine -replace '^host:\s*',''
if ($triple -notin @('x86_64-pc-windows-gnu', 'x86_64-pc-windows-msvc')) {
    throw 'Requires Rust for Windows x64'
}
$cargoRoot = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
$flags = @("--remap-path-prefix=$root=.", "--remap-path-prefix=$cargoRoot=cargo")
if ($triple -eq 'x86_64-pc-windows-gnu') {
    # Embedded Python only ships the DLL. Derive the stable ABI import library.
    $lib = Join-Path $target 'implib'
    New-Item -ItemType Directory -Force -Path $lib | Out-Null
    Push-Location $lib
    try {
        gendef (Join-Path $root 'runtime\python\python3.dll')
        if ($LASTEXITCODE) { throw 'gendef failed' }
        dlltool -D python3.dll -d python3.def -l libpython3.a
        if ($LASTEXITCODE) { throw 'dlltool failed' }
        if (Test-Path -LiteralPath "$portable\extralib\libgcc_eh.a") {
            Copy-Item -LiteralPath "$portable\extralib\libgcc_eh.a" -Destination $lib
        }
    } finally { Pop-Location }
    $flags += "-Lnative=$lib"
}
# Avoid embedding absolute build paths, including the local username.
$env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]31
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
cargo build --release --locked --manifest-path $manifest
if ($LASTEXITCODE) { throw 'Rust compilation failed' }
& $py -B -X utf8 (Join-Path $PSScriptRoot 'notices.py') $triple
if ($LASTEXITCODE) { throw 'License generation failed' }
$staged = Join-Path $target 'release\_staff_audio.pyd'
Copy-Item -LiteralPath (Join-Path $target 'release\_staff_audio.dll') -Destination $staged
& $py -B -X utf8 -c "import sys,pathlib;sys.path.insert(0,sys.argv[1]);import _staff_audio as a;import numpy as n;assert a.ABI==1 and a.rms(n.ones(4,'f')) == 1 and a.FrameQueue().route_prefix('a',0,0.,False)==(None,0) and len(a.AuxRun())==0 and len(a.TurnBuffer())==0;assert sys.argv[2].encode() not in pathlib.Path(a.__file__).read_bytes()" (Split-Path -Parent $staged) $root
if ($LASTEXITCODE) { throw 'Embedded Python cannot load the extension' }
Copy-Item -LiteralPath $staged -Destination (Join-Path $root 'app\native\_staff_audio.pyd')
Write-Output "Audio core ready for $triple"
