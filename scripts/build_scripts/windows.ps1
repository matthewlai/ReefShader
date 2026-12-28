param(
    [string]$Tag = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $repoRoot
try {
    if (-not $Tag) {
        $cargoToml = Get-Content "Cargo.toml" -Raw
        if ($cargoToml -match '(?ms)\[workspace\.package\].*?^version\s*=\s*"([^"]+)"') {
            $Tag = "v$($Matches[1])"
        } else {
            throw "Could not determine workspace version from Cargo.toml"
        }
    }

    if (-not $env:FFMPEG_DIR) {
        throw "FFMPEG_DIR environment variable must be set (e.g. C:\ffmpeg)"
    }
    $ffmpegBin = Join-Path $env:FFMPEG_DIR "bin"
    $ffmpegDlls = Get-ChildItem -Path $ffmpegBin -Filter "*.dll" -ErrorAction SilentlyContinue
    if (-not $ffmpegDlls) {
        throw "No FFmpeg DLLs found in $ffmpegBin"
    }

    Write-Host "Building ReefShader $Tag for Windows (x86_64)..."
    cargo build --release --bin reefshader --bin reefshader-cli
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $bundleName = "reefshader-$Tag-windows-x86_64"
    $stage = Join-Path "dist" $bundleName
    $archive = Join-Path "dist" "$bundleName.zip"

    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    if (Test-Path $archive) { Remove-Item -Force $archive }
    New-Item -ItemType Directory -Force -Path $stage | Out-Null

    Copy-Item "target\release\reefshader.exe" "$stage\"
    Copy-Item "target\release\reefshader-cli.exe" "$stage\"
    Copy-Item (Join-Path $ffmpegBin "*.dll") "$stage\"
    Copy-Item "README.md", "LICENSE" "$stage\"

    # Smoke-test CLI without FFmpeg bin dir on PATH to verify bundled DLLs work standalone.
    $savedPath = $env:PATH
    $normalizedFfmpegBin = $ffmpegBin.TrimEnd('\').ToLowerInvariant()
    $env:PATH = ($env:PATH -split ';' | Where-Object {
        $_.TrimEnd('\').ToLowerInvariant() -ne $normalizedFfmpegBin
    }) -join ';'
    try {
        & "$stage\reefshader-cli.exe" --help | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "reefshader-cli.exe --help failed with exit code $LASTEXITCODE"
        }
    } finally {
        $env:PATH = $savedPath
    }

    Compress-Archive -Path $stage -DestinationPath $archive -Force
    Write-Host "Created $archive"
} finally {
    Pop-Location
}
