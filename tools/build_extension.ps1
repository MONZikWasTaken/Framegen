[CmdletBinding()]
param(
    # A checkout of the FlyHigh engine with its built browser module and model files.
    [string] $EngineRepo
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Assemble the extension. The tracked extension/ tree is directly loadable; this script validates every bundled
# payload and creates separate Chrome and Firefox release archives.
$root = (Resolve-Path (Split-Path $PSScriptRoot -Parent)).Path
$extensionRoot = Join-Path $root 'extension'
$engineRoot = Join-Path $extensionRoot 'engine'
$runtimeRoot = Join-Path $extensionRoot 'rt'
$assetRoot = Join-Path $extensionRoot 'assets'
$sourceRoot = Join-Path $extensionRoot 'src'

function Assert-ExactFiles {
    param(
        [Parameter(Mandatory)][string] $Directory,
        [Parameter(Mandatory)][string[]] $AllowedNames
    )

    foreach ($name in $AllowedNames) {
        $path = Join-Path $Directory $name
        if (!(Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Missing required extension file: $path"
        }
    }
    $unexpected = @(Get-ChildItem -LiteralPath $Directory | Where-Object {
        $_.PSIsContainer -or $_.Name -notin $AllowedNames
    })
    if ($unexpected.Count) {
        throw "Unexpected extension files in ${Directory}: $($unexpected.Name -join ', ')"
    }
}

if ($EngineRepo) {
    $engine = (Resolve-Path $EngineRepo).Path
    $copies = @(
        @{ From = 'examples/web/pkg/flyhigh_web.js'; To = 'flyhigh_web.js' },
        @{ From = 'examples/web/pkg/flyhigh_web_bg.wasm'; To = 'flyhigh_web_bg.wasm' },
        # No adapters.js: Framegen's own keeps its VideoSource path, which avoids Chromium's hardware-decoded chroma
        # copy bug.
        @{ From = 'models/flyhighfg2/graph.json'; To = 'graph2.json' },
        @{ From = 'models/flyhighfg2/flyhighfg.json'; To = 'flyhighfg2.json' },
        @{ From = 'models/flyhighfg2/flyhighfg.bin'; To = 'flyhighfg2.bin' },
        @{ From = 'models/flyhighfg2s/graph.json'; To = 'graph2s.json' },
        @{ From = 'models/flyhighfg2s/flyhighfg.json'; To = 'flyhighfg2s.json' },
        @{ From = 'models/flyhighfg2s/flyhighfg.bin'; To = 'flyhighfg2s.bin' },
        @{ From = 'models/WEIGHTS_LICENSE.md'; To = 'WEIGHTS_LICENSE.md' }
    )
    foreach ($copy in $copies) {
        $source = Join-Path $engine $copy.From
        if (!(Test-Path -LiteralPath $source -PathType Leaf)) { throw "Missing engine file: $source" }
        Copy-Item -LiteralPath $source -Destination (Join-Path $engineRoot $copy.To) -Force
    }
    Write-Host "engine payload refreshed from $engine"
}

# The FlyHigh engine: the wasm-bindgen module, the browser adapters, the two models (graph, manifest, f16 weights).
Assert-ExactFiles -Directory $engineRoot -AllowedNames @(
    'flyhigh_web.js', 'flyhigh_web_bg.wasm', 'adapters.js',
    'graph2.json', 'flyhighfg2.json', 'flyhighfg2.bin',
    'graph2s.json', 'flyhighfg2s.json', 'flyhighfg2s.bin', 'WEIGHTS_LICENSE.md'
)
$wasmHeader = [System.IO.File]::ReadAllBytes((Join-Path $engineRoot 'flyhigh_web_bg.wasm'))[0..3]
if (($wasmHeader -join ',') -ne '0,97,115,109') { throw 'flyhigh_web_bg.wasm is not a WebAssembly module' }
foreach ($stem in @('flyhighfg2', 'flyhighfg2s')) {
    $flyManifest = Get-Content -Raw -LiteralPath (Join-Path $engineRoot "$stem.json") | ConvertFrom-Json
    $flyTensors = $flyManifest.PSObject.Properties['tensors']
    if ($null -eq $flyTensors) { throw "$stem.json has no 'tensors' table" }
    $flyEnd = [long]0
    foreach ($tensorProperty in $flyTensors.Value.PSObject.Properties) {
        $entry = $tensorProperty.Value
        $elements = [long]1
        foreach ($dimensionValue in @($entry.shape)) { $elements *= [long]$dimensionValue }
        $end = [long]$entry.offset + $elements
        if ($end -gt $flyEnd) { $flyEnd = $end }
    }
    $flyExpectedBytes = $flyEnd * 2   # little-endian f16
    $flyActualBytes = (Get-Item -LiteralPath (Join-Path $engineRoot "$stem.bin")).Length
    if ($flyActualBytes -ne $flyExpectedBytes) {
        throw "$stem weights size mismatch (expected $flyExpectedBytes bytes, got $flyActualBytes)"
    }
}
$moduleHead = Get-Content -TotalCount 40 -LiteralPath (Join-Path $engineRoot 'flyhigh_web.js') | Out-String
if ($moduleHead -notmatch 'FhEngine|export') { throw 'flyhigh_web.js does not look like the wasm-bindgen module' }

# TinySR, the upscaler: sr.js with its conv kernels in conv.js, its weights in assets/.
Assert-ExactFiles -Directory $runtimeRoot -AllowedNames @('conv.js', 'sr.js')

function Assert-ModelBundle {
    param(
        [Parameter(Mandatory)][string] $Stem,
        [Parameter(Mandatory)][string] $Directory
    )

    $binPath = Join-Path $Directory "$Stem.bin"
    $manifestPath = Join-Path $Directory "$Stem.json"
    if (!(Test-Path -LiteralPath $binPath -PathType Leaf)) { throw "Missing bundled model weights: $binPath" }
    if (!(Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw "Missing bundled model manifest: $manifestPath" }

    try {
        $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
    } catch {
        throw "Invalid JSON model manifest '$manifestPath': $($_.Exception.Message)"
    }

    $ranges = @()
    foreach ($property in $manifest.PSObject.Properties) {
        $tensor = $property.Value
        $offsetProperty = $tensor.PSObject.Properties['offset']
        $shapeProperty = $tensor.PSObject.Properties['shape']
        if ($null -eq $offsetProperty -or $null -eq $shapeProperty) {
            throw "Invalid tensor entry '$($property.Name)' in $manifestPath"
        }
        $offset = [long]$offsetProperty.Value
        $elements = [long]1
        foreach ($dimensionValue in @($shapeProperty.Value)) { $elements *= [long]$dimensionValue }
        $ranges += [pscustomobject]@{ Name = $property.Name; Offset = $offset; End = $offset + $elements }
    }
    if ($ranges.Count -eq 0) { throw "Empty model manifest: $manifestPath" }

    $cursor = [long]0
    foreach ($range in ($ranges | Sort-Object Offset)) {
        if ($range.Offset -ne $cursor) {
            throw "Non-contiguous tensor '$($range.Name)' in $manifestPath (expected offset $cursor, got $($range.Offset))"
        }
        $cursor = $range.End
    }
    $expectedBytes = $cursor * 4
    $actualBytes = (Get-Item -LiteralPath $binPath).Length
    if ($actualBytes -ne $expectedBytes) {
        throw "Model size mismatch for $Stem (expected $expectedBytes bytes, got $actualBytes)"
    }
}

Assert-ExactFiles -Directory $assetRoot -AllowedNames @('rt_sr.bin', 'rt_sr.json')
foreach ($stem in @('rt_sr')) {
    Assert-ModelBundle -Stem $stem -Directory $assetRoot
}

# Every module the content script imports must be a web-accessible file.
$manifest = Get-Content -Raw -LiteralPath (Join-Path $extensionRoot 'manifest.json') | ConvertFrom-Json
$accessible = @($manifest.web_accessible_resources | ForEach-Object { $_.resources })
foreach ($prefix in @('src/*', 'engine/*', 'rt/*', 'assets/*', '_locales/*')) {
    if ($prefix -notin $accessible) { throw "manifest.json web_accessible_resources lacks $prefix" }
}
foreach ($module in Get-ChildItem -LiteralPath $sourceRoot -Recurse -Filter '*.js') {
    $text = Get-Content -Raw -LiteralPath $module.FullName
    foreach ($match in [regex]::Matches($text, "from '(\./[^']+)'")) {
        $target = Join-Path $module.DirectoryName $match.Groups[1].Value.Replace('/', [System.IO.Path]::DirectorySeparatorChar)
        if (!(Test-Path -LiteralPath $target -PathType Leaf)) {
            throw "$($module.Name) imports a missing module: $($match.Groups[1].Value)"
        }
    }
}

# AMO rejects archives whose entry names use '\' (what Compress-Archive writes on Windows PowerShell 5.1)
function New-ForwardSlashZip {
    param(
        [Parameter(Mandatory)][string] $SourceDir,
        [Parameter(Mandatory)][string] $ZipPath
    )

    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
    $archive = [System.IO.Compression.ZipFile]::Open($ZipPath, 'Create')
    try {
        $sep = [System.IO.Path]::DirectorySeparatorChar
        $base = (Resolve-Path -LiteralPath $SourceDir).Path.TrimEnd($sep) + $sep
        foreach ($file in Get-ChildItem -LiteralPath $SourceDir -Recurse -File) {
            $entryName = $file.FullName.Substring($base.Length).Replace($sep, '/')
            [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $file.FullName, $entryName) | Out-Null
        }
    } finally {
        $archive.Dispose()
    }
}

$size = (Get-ChildItem -LiteralPath $extensionRoot -Recurse -File | Where-Object { $_.FullName -notmatch '[\\/]_metadata[\\/]' } | Measure-Object Length -Sum).Sum
Write-Host ("extension ready: {0:N1} MB" -f ($size / 1MB))

# Chrome writes _metadata/ into unpacked extensions; the archives are made from a filtered copy.
$tempBase = [System.IO.Path]::GetFullPath([System.IO.Path]::GetTempPath())
$stage = [System.IO.Path]::GetFullPath((Join-Path $tempBase ('framegen-zip-stage-' + [guid]::NewGuid().ToString('N'))))
if (!$stage.StartsWith($tempBase, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Unsafe staging path: $stage"
}

try {
    $stageDir = Join-Path $stage 'framegen-chrome'
    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    Get-ChildItem -LiteralPath $extensionRoot | Where-Object { $_.Name -notlike '_*' -or $_.Name -eq '_locales' } |
        ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $stageDir $_.Name) -Recurse -Force
        }

    $chromeZip = Join-Path $root 'framegen-chrome.zip'
    New-ForwardSlashZip -SourceDir $stageDir -ZipPath $chromeZip
    Write-Host ("chrome zip: {0} ({1:N1} MB)" -f $chromeZip, ((Get-Item -LiteralPath $chromeZip).Length / 1MB))

    # Firefox build: the same tree with Gecko manifest keys: an event-page background (no MV3 service worker there),
    # the add-on id AMO signs, no Chrome-only version_name.
    $firefoxDir = Join-Path $stage 'framegen-firefox'
    Copy-Item -LiteralPath $stageDir -Destination $firefoxDir -Recurse -Force
    $firefoxManifestPath = Join-Path $firefoxDir 'manifest.json'
    $firefoxManifest = Get-Content -Raw -LiteralPath $firefoxManifestPath | ConvertFrom-Json
    $firefoxManifest.background = [pscustomobject]@{ scripts = @('background.js') }
    $firefoxManifest.PSObject.Properties.Remove('version_name')
    $firefoxManifest | Add-Member -Force -NotePropertyName browser_specific_settings -NotePropertyValue (
        [pscustomobject]@{ gecko = [pscustomobject]@{
            id = 'framegen@flyhigh.dev'
            strict_min_version = '142.0'
            data_collection_permissions = [pscustomobject]@{ required = @('none') }
        } })
    [System.IO.File]::WriteAllText($firefoxManifestPath, ($firefoxManifest | ConvertTo-Json -Depth 20),
        (New-Object System.Text.UTF8Encoding $false))
    $firefoxZip = Join-Path $root 'framegen-firefox.zip'
    New-ForwardSlashZip -SourceDir $firefoxDir -ZipPath $firefoxZip
    Write-Host ("firefox zip: {0} ({1:N1} MB)" -f $firefoxZip, ((Get-Item -LiteralPath $firefoxZip).Length / 1MB))
} finally {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
