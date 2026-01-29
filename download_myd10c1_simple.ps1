# 设置路径
$RAW_HDF_DIR = "E:\MODISPro\data\MYD10C1_61-20260128_081035\raw_hdf"

# 确保文件夹存在
if (!(Test-Path $RAW_HDF_DIR)) {
    New-Item -ItemType Directory -Path $RAW_HDF_DIR -Force
}

# 文件URLs
$file1 = "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/026/MYD10C1.A2026026.061.2026028033756.hdf"
$file2 = "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/025/MYD10C1.A2026025.061.2026027033914.hdf"
$file3 = "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/024/MYD10C1.A2026024.061.2026026033935.hdf"

# 下载文件1
Write-Host "下载文件1..."
$output1 = "$RAW_HDF_DIR\MYD10C1.A2026026.061.2026028033756.hdf"
if (!(Test-Path $output1)) {
    Invoke-WebRequest -Uri $file1 -OutFile $output1
    Write-Host "文件1下载完成"
} else {
    Write-Host "文件1已存在，跳过"
}

# 下载文件2
Write-Host "下载文件2..."
$output2 = "$RAW_HDF_DIR\MYD10C1.A2026025.061.2026027033914.hdf"
if (!(Test-Path $output2)) {
    Invoke-WebRequest -Uri $file2 -OutFile $output2
    Write-Host "文件2下载完成"
} else {
    Write-Host "文件2已存在，跳过"
}

# 下载文件3
Write-Host "下载文件3..."
$output3 = "$RAW_HDF_DIR\MYD10C1.A2026024.061.2026026033935.hdf"
if (!(Test-Path $output3)) {
    Invoke-WebRequest -Uri $file3 -OutFile $output3
    Write-Host "文件3下载完成"
} else {
    Write-Host "文件3已存在，跳过"
}

Write-Host "所有下载操作完成"
