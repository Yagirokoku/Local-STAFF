# Verify either prepared folder. No remediation, samples, exclusions or system changes.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ReleaseDir,
    [switch]$RequireSignature,
    [switch]$RequireMetadata,
    [switch]$Scan
)
$ErrorActionPreference = 'Stop'
$folder = (Resolve-Path -LiteralPath $ReleaseDir).Path
$version = [IO.File]::ReadAllText((Join-Path $folder 'VERSION')).Trim()
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Invalid VERSION' }
$main = @(Get-ChildItem -LiteralPath $folder -File -Filter '*.exe')
if ($main.Count -ne 1) { throw 'Expected exactly one Windows launcher' }
$info = $main[0].VersionInfo
if ($info.FileVersion -ne "$version.0" -or $info.ProductVersion -ne $version -or
    $info.ProductName -ne $main[0].BaseName) { throw 'Unexpected Windows version resource' }
$ours = @($main[0].FullName, (Join-Path $folder 'app\native\staff-download.exe'),
          (Join-Path $folder 'app\native\_staff_audio.pyd'))
$loader = Join-Path $folder 'app\native\WebView2Loader.dll'
if ((Get-FileHash -LiteralPath $loader -Algorithm SHA256).Hash -ne
    'AAB9CEDC175F7C4173A864E4D8B5708CCDE7A2BD5FD07EA7365E85944E6AAFF3') {
    throw 'Unexpected Microsoft WebView2 loader'
}
$sig = Get-AuthenticodeSignature -LiteralPath $loader
if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation(,|$)') {
    throw 'No valid Microsoft signature for WebView2 loader'
}
Write-Output "Microsoft WebView2Loader.dll: $($sig.Status)"
$unready = @()
$publishers = @()
foreach ($file in $ours) {
    $sig = Get-AuthenticodeSignature -LiteralPath $file
    $name = [IO.Path]::GetFileName($file)
    if ($RequireMetadata -or $RequireSignature) {
        $fields = [Diagnostics.FileVersionInfo]::GetVersionInfo($file)
        $product = if ($file -eq $main[0].FullName) { $main[0].BaseName } else { 'Local STAFF' }
        if ($fields.ProductName -cne $product -or $fields.OriginalFilename -cne $name -or
            $fields.ProductVersion -cne $version -or $fields.FileVersion -cne "$version.0") {
            throw "Missing or mismatched Windows version information for $name"
        }
        Write-Output "$name $product $version"
    }
    Write-Output "$name $($sig.Status) $($sig.SignerCertificate.Subject)"
    if ($sig.Status -notin @('NotSigned', 'Valid')) { throw "Signature verification failed for $name" }
    if ($sig.Status -ne 'Valid' -or !$sig.TimeStamperCertificate) { $unready += $name }
    else { $publishers += $sig.SignerCertificate.Subject }
}
if ($Scan) {
    $base = Join-Path $env:ProgramData 'Microsoft\Windows Defender\Platform'
    $tool = Get-ChildItem -Path "$base\4.18.*\MpCmdRun.exe" -File |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (!$tool) { throw 'Microsoft Defender command-line utility unavailable' }
    $signature = Get-AuthenticodeSignature -LiteralPath $tool.FullName
    if ($signature.Status -ne 'Valid' -or
        $signature.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation(,|$)') {
        throw 'Could not verify the Microsoft scanner'
    }
    Get-MpComputerStatus | Select-Object AntivirusEnabled, AntivirusSignatureVersion, AntivirusSignatureLastUpdated
    & $tool.FullName -Scan -ScanType 3 -File $folder -DisableRemediation
    if ($LASTEXITCODE -ne 0) { throw "Defender scan failed or requires review ($LASTEXITCODE)" }
}
if ($unready.Count) {
    $note = "Not signed and timestamped: " + ($unready -join ', ')
    if ($RequireSignature) { throw $note }
    Write-Warning $note
} elseif (@($publishers | Sort-Object -Unique).Count -ne 1) {
    throw 'Native components have inconsistent publishers'
}
if ($RequireSignature) {
    $signTool = Get-Command signtool.exe -ErrorAction Stop
    foreach ($file in $ours) {
        & $signTool.Source verify /pa /all /tw /v $file
        if ($LASTEXITCODE -ne 0) { throw "SignTool verification failed for $file" }
    }
}
Write-Output "$($main[0].BaseName) $version - Windows file checks completed"
