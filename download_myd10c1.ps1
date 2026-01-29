# 项目路径配置
$BASE_DIR = "E:\MODISPro\data\MYD10C1_61-20260128_081035"
$RAW_HDF_DIR = Join-Path $BASE_DIR "raw_hdf"

# 确保文件夹存在
if (!(Test-Path $RAW_HDF_DIR)) {
    New-Item -ItemType Directory -Path $RAW_HDF_DIR -Force
}

# 下载文件
$fileUrls = @(
    "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/026/MYD10C1.A2026026.061.2026028033756.hdf",
    "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/025/MYD10C1.A2026025.061.2026027033914.hdf",
    "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/024/MYD10C1.A2026024.061.2026026033935.hdf"
)

# NASA Earth Data 账户信息
$username = "wenxingyi"
$password = "Wxy123456.."

# 创建凭证
$cred = New-Object System.Management.Automation.PSCredential($username, (ConvertTo-SecureString $password -AsPlainText -Force))

# 下载每个文件
foreach ($url in $fileUrls) {
    $fileName = Split-Path $url -Leaf
    $outputFile = Join-Path $RAW_HDF_DIR $fileName
    
    # 检查文件是否已存在
    if (Test-Path $outputFile) {
        Write-Host "已存在，跳过: $fileName"
        continue
    }
    
    Write-Host "下载: $fileName"
    try {
        Invoke-WebRequest -Uri $url -OutFile $outputFile -Credential $cred -ErrorAction Stop
        Write-Host "下载成功: $fileName"
    } catch {
        Write-Host "下载失败: $fileName, 错误: $($_.Exception.Message)"
    }
}
