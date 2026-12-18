# Downloads the FNSPID Nasdaq news file (23 GB) into data\raw\news, picking up
# where it left off if the connection drops or the script is run again, and
# checks the finished file against the checksum the dataset publishes.
#
#     & .\research\download_news.ps1

$root = Split-Path $PSScriptRoot -Parent
$folder = Join-Path $root "data\raw\news"
$name = "nasdaq_exteral_data.csv"
# A fixed version of the dataset, so the file cannot change between two parts of a download.
$revision = "bf9189c41527198897d1af3e17b1a0095279fc45"
$url = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/$revision/Stock_news/$name"
$size = 23232979597
$sha256 = "1a7a3eb8e6b97ec19f286f2cfca3371542bddb272ab1eb8f36e33ad98fa5c4da"

New-Item -ItemType Directory -Force $folder | Out-Null
$path = Join-Path $folder $name

foreach ($try in 1..80) {
    $have = 0
    if (Test-Path $path) { $have = (Get-Item $path).Length }
    if ($have -ge $size) { break }
    Write-Host ("{0}: {1:N1} of {2:N1} GB so far (attempt {3})" -f $name, ($have / 1e9), ($size / 1e9), $try)
    # Each attempt is a fresh curl that resumes from the file's current length.
    # curl's own --retry must not be combined with -C -: it can write a part twice.
    curl.exe --location --fail --proto "=https" --proto-redir "=https" -C - -o $path $url
    if ($LASTEXITCODE -ne 0) { Write-Host "curl stopped with code $LASTEXITCODE; trying again" }
    Start-Sleep -Seconds 3
}

if ((Get-Item $path).Length -ne $size) { throw "$name has the wrong size; delete it and run this script again" }
Write-Host "Checking the file against its published checksum (about two minutes)..."
$found = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
if ($found -ne $sha256) { throw "$name does not match its published checksum; delete it and run this script again" }
Write-Host "$name is complete and matches its checksum."
