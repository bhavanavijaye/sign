param(
    [Parameter(Mandatory = $true)][string]$Stage,
    [Parameter(Mandatory = $true)][string[]]$Categories,
    [string]$DataRoot = "D:\include_data",
    [string]$Project = "D:\train_model",
    [switch]$DeleteZips
)
$parts = @{ Adjectives = 8; Animals = 2; Clothes = 2; Colours = 2; Days_and_Time = 3; Electronics = 2; Greetings = 2;
            Home = 4; Jobs = 2; Means_of_Transportation = 2; People = 5; Places = 4; Pronouns = 2; Seasons = 1; Society = 3 }
$cats = @($Categories | ForEach-Object { $_ -split "," } | Where-Object { $_ } | ForEach-Object { $_.Trim() })
foreach ($c in $cats) { if (-not $parts.ContainsKey($c)) { Write-Host "Unknown category: $c" -ForegroundColor Red; exit 1 } }

$base = "https://zenodo.org/records/4010759/files"
$zipDir = Join-Path $DataRoot "zips_$Stage"
$vidDir = Join-Path $DataRoot "videos_$Stage"
New-Item -ItemType Directory -Force $zipDir | Out-Null
New-Item -ItemType Directory -Force $vidDir | Out-Null

foreach ($c in $cats) {
    $n = $parts[$c]
    for ($i = 1; $i -le $n; $i++) {
        $name = "${c}_${i}of${n}"
        $zip = Join-Path $zipDir "$name.zip"
        if (Test-Path "$zip.done") { continue }
        Write-Host "Downloading $name" -ForegroundColor Cyan
        curl.exe -L -C - --retry 20 --retry-all-errors --retry-delay 5 -o $zip "${base}/${name}.zip?download=1"
        if ($LASTEXITCODE -ne 0) { Write-Host "FAILED $name - run the same command again" -ForegroundColor Red; exit 1 }
        New-Item "$zip.done" -ItemType File | Out-Null
    }
}

foreach ($c in $cats) {
    $n = $parts[$c]
    for ($i = 1; $i -le $n; $i++) {
        $name = "${c}_${i}of${n}"
        $zip = Join-Path $zipDir "$name.zip"
        if (Test-Path "$zip.unzipped") { continue }
        Write-Host "Unzipping $name" -ForegroundColor Cyan
        tar.exe -xf $zip -C $vidDir
        if ($LASTEXITCODE -ne 0) { Write-Host "UNZIP FAILED $name" -ForegroundColor Red; exit 1 }
        New-Item "$zip.unzipped" -ItemType File | Out-Null
        if ($DeleteZips) { Remove-Item $zip }
    }
}

Push-Location $Project
Write-Host "Extracting keypoints into features_$Stage (this takes a while)" -ForegroundColor Cyan
& "$Project\.venv\Scripts\python.exe" extract_keypoints.py --data $vidDir --out "features_$Stage" --complexity 2 --conf 0.3 --static
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Write-Host "EXTRACTION FAILED (exit $code). Run the same command again, finished videos are skipped." -ForegroundColor Red; exit 1 }
Write-Host "`nDONE: features_$Stage is ready. Next: python merge_manifests.py --inputs features_inc features_$Stage --out features_inc_all" -ForegroundColor Green