param(
    [string]$DataRoot = "data/coco",
    [ValidateSet("full", "debug")]
    [string]$Mode = "full"
)

$ErrorActionPreference = "Stop"

function Ensure-Dir([string]$Path) {
    if (-not (Test-Path $Path)) {
        New-Item -Path $Path -ItemType Directory | Out-Null
    }
}

function Download-File([string]$Url, [string]$OutFile) {
    if (Test-Path $OutFile) {
        Write-Host "[SKIP] Exists: $OutFile"
        return
    }
    Write-Host "[DOWN] $Url"
    Invoke-WebRequest -Uri $Url -OutFile $OutFile
}

function Extract-Zip([string]$ZipPath, [string]$TargetDir) {
    Write-Host "[UNZIP] $ZipPath -> $TargetDir"
    Expand-Archive -Path $ZipPath -DestinationPath $TargetDir -Force
}

$root = Resolve-Path -Path "." | Select-Object -ExpandProperty Path
$dataRootAbs = Join-Path $root $DataRoot
$zipDir = Join-Path $dataRootAbs "_zips"

Ensure-Dir $dataRootAbs
Ensure-Dir $zipDir

# Official COCO 2017 URLs
$annUrl = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
$trainUrl = "http://images.cocodataset.org/zips/train2017.zip"
$valUrl = "http://images.cocodataset.org/zips/val2017.zip"

$annZip = Join-Path $zipDir "annotations_trainval2017.zip"
$trainZip = Join-Path $zipDir "train2017.zip"
$valZip = Join-Path $zipDir "val2017.zip"

Download-File -Url $annUrl -OutFile $annZip
Extract-Zip -ZipPath $annZip -TargetDir $dataRootAbs

if ($Mode -eq "full") {
    Download-File -Url $trainUrl -OutFile $trainZip
    Extract-Zip -ZipPath $trainZip -TargetDir $dataRootAbs

    Download-File -Url $valUrl -OutFile $valZip
    Extract-Zip -ZipPath $valZip -TargetDir $dataRootAbs
}
else {
    # debug mode: only val set; also duplicate val as train for pipeline smoke test
    Download-File -Url $valUrl -OutFile $valZip
    Extract-Zip -ZipPath $valZip -TargetDir $dataRootAbs

    $trainDir = Join-Path $dataRootAbs "train2017"
    $valDir = Join-Path $dataRootAbs "val2017"
    if (-not (Test-Path $trainDir)) {
        Write-Host "[INFO] debug mode: using val2017 as train2017 via directory copy"
        Copy-Item -Path $valDir -Destination $trainDir -Recurse -Force
    }
    $annDir = Join-Path $dataRootAbs "annotations"
    $srcTrainAnn = Join-Path $annDir "instances_val2017.json"
    $dstTrainAnn = Join-Path $annDir "instances_train2017.json"
    if ((Test-Path $srcTrainAnn) -and (-not (Test-Path $dstTrainAnn))) {
        Copy-Item -Path $srcTrainAnn -Destination $dstTrainAnn -Force
    }
}

Write-Host "[DONE] COCO prepared at: $dataRootAbs"
Write-Host "[CHECK] Required files:"
Write-Host "  - $dataRootAbs/annotations/instances_train2017.json"
Write-Host "  - $dataRootAbs/annotations/instances_val2017.json"
Write-Host "  - $dataRootAbs/train2017"
Write-Host "  - $dataRootAbs/val2017"
