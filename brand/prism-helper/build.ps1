# Run in a fresh PowerShell process from the checkout. Keep local paths out of the release.
[CmdletBinding()]
param([switch]$Offline, [switch]$StageOnly)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$tools = Join-Path $root 'tmp\prbuild'
$py = Join-Path $root 'runtime\python\python.exe'
if (-not (Test-Path -LiteralPath $py)) { $py = 'python' }
if (Test-Path -LiteralPath "$tools\rust\bin\cargo.exe") {
    $env:PATH = "$tools\rust\bin;$tools\w64devkit\bin;$tools\cmake\data\bin;$tools\bin;$env:PATH"
    $env:CARGO_HOME = Join-Path $tools 'cargo-home'
}
if (-not (Get-Command perl -ErrorAction SilentlyContinue) -and
    (Test-Path -LiteralPath "$env:ProgramFiles\Git\usr\bin\perl.exe")) {
    $env:PATH += ";$env:ProgramFiles\Git\usr\bin"
}
$triple = ((rustc -vV | Where-Object { $_ -like 'host:*' }) -replace '^host:\s*','')
if ($triple -ne 'x86_64-pc-windows-gnu') { throw 'Expected Rust for x86_64-pc-windows-gnu' }
& $py -B -X utf8 (Join-Path $PSScriptRoot 'prepare.py')
if ($LASTEXITCODE) { throw 'Pinned Prism source preparation failed' }
$env:CARGO_TARGET_DIR = Join-Path $tools 'target'
$env:AWS_LC_SYS_PREBUILT_NASM = '1'
$env:CARGO_NET_OFFLINE = if ($Offline) { 'true' } else { 'false' }
$extra = Join-Path $tools 'extralib'
New-Item -ItemType Directory -Force -Path $extra | Out-Null
Copy-Item -LiteralPath "$(rustc --print sysroot)\lib\rustlib\$triple\lib\self-contained\libgcc_eh.a" -Destination $extra
$cargoRoot = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $HOME '.cargo' }
$flags = @("-Lnative=$extra","--remap-path-prefix=$HOME=home","--remap-path-prefix=$root=.",
           "--remap-path-prefix=$cargoRoot=cargo")
$env:CARGO_ENCODED_RUSTFLAGS = $flags -join [char]31
$env:RUSTFLAGS = ''
# cc-rs uses DOS short paths for C sources in dependencies such as aws-lc.
$fs = New-Object -ComObject Scripting.FileSystemObject
if (-not (Test-Path -LiteralPath $cargoRoot)) {
    New-Item -ItemType Directory -Force -Path $cargoRoot | Out-Null
}
$maps = foreach ($path in @($root, $cargoRoot)) {
    $short = $fs.GetFolder($path).ShortPath
    foreach ($prefix in @($short, $short.Replace('\','/'))) {
        '"-ffile-prefix-map=' + $prefix.Replace('\','\\') + '=."'
    }
}
$env:CC_SHELL_ESCAPED_FLAGS = '1'
$env:CFLAGS = $maps -join ' '
cargo build --release --locked --manifest-path (Join-Path $PSScriptRoot 'Cargo.toml')
if ($LASTEXITCODE) { throw 'Rust compilation failed' }
$exe = Join-Path $env:CARGO_TARGET_DIR 'release\staff-download.exe'
& $py -B -X utf8 -c "import sys,pathlib; data=pathlib.Path(sys.argv[1]).read_bytes().lower().replace(b'\\',b'/'); assert b'/users/' not in data and b'/users/' not in data.replace(b'\x00',b''), 'Personal path in native helper'" $exe
if ($LASTEXITCODE) { throw 'Native helper failed privacy checks' }
if (-not $StageOnly) { Copy-Item -LiteralPath $exe -Destination (Join-Path $root 'app\native\staff-download.exe') }
Write-Output "Verified $exe"
