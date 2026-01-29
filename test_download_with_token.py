import os
import requests
from datetime import datetime

# 项目路径配置
BASE_DIR = r"E:\MODISPro\data\MYD10C1_61-20260128_081035"
RAW_HDF_DIR = os.path.join(BASE_DIR, "raw_hdf")

# 确保文件夹存在
os.makedirs(RAW_HDF_DIR, exist_ok=True)

def download_with_token():
    """
    使用 NASA Earth Data token 下载 MYD10C1 文件
    """
    # 使用用户提供的 token
    token = "eyJ0eXAiOiJKV1QiLCJvcmlnaW4iOiJFYXJ0aGRhdGEgTG9naW4iLCJzaWciOiJlZGxqd3RwdWJrZXlfb3BzIiwiYWxnIjoiUlMyNTYifQ.eyJ0eXBlIjoiVXNlciIsInVpZCI6Indlbnhpbmd5aSIsImV4cCI6MTc3NDc3NzQwMSwiaWF0IjoxNzY5NTkzNDAxLCJpc3MiOiJodHRwczovL3Vycy5lYXJ0aGRhdGEubmFzYS5nb3YiLCJpZGVudGl0eV9wcm92aWRlciI6ImVkbF9vcHMiLCJhY3IiOiJlZGwiLCJhc3N1cmFuY2VfbGV2ZWwiOjN9.Ay84Qay43y1WK3cSj4ORiXCWeuqbcJwb30_xXdFDovORaP2o-smpT1wFHg372hE_2IDkOk6QVfCoxT7Zg4s3PsavU6YbcIPg0y5Felom2709aod44Jr43ixVg629-lTsv4DvuwzBA7AAHj6JvqvnmfrXt_2CgVJFslhUe64RwOmYiUb_EGaGEGnllpsMgVh2WadGu8BZp2xo_MsiO-xJDnoA2ZR60_t70EKsM9tw9R08vEk-CphtRm2n97sqg96vLGuP-iXHOcgQdC-662WEYS5DND2aYijxf9qCDedwBlmGLy5WsCqAxL7sWk91GpMALpZQnKWOZ0s4AysIF7aNKQ"
    
    # 特定日期的文件 URL
    file_urls = [
        "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/026/MYD10C1.A2026026.061.2026028033756.hdf",
        "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/025/MYD10C1.A2026025.061.2026027033914.hdf",
        "https://ladsweb.modaps.eosdis.nasa.gov/allData/61/MYD10C1/2026/024/MYD10C1.A2026024.061.2026026033935.hdf"
    ]
    
    downloaded_files = []
    
    for file_url in file_urls:
        file_name = os.path.basename(file_url)
        local_file = os.path.join(RAW_HDF_DIR, file_name)
        
        # 检查文件是否已存在
        if os.path.exists(local_file):
            print(f"已存在，跳过: {file_name}")
            continue
        
        # 下载文件
        print(f"下载: {file_name}")
        try:
            # 使用 token 进行身份验证
            headers = {
                'Authorization': f'Bearer {token}'
            }
            response = requests.get(file_url, headers=headers, stream=True, timeout=60)
            
            if response.status_code == 200:
                with open(local_file, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                downloaded_files.append(local_file)
                print(f"下载成功: {file_name}")
            else:
                print(f"下载失败: {file_name}, 状态码: {response.status_code}")
                print(f"响应头: {dict(response.headers)}")
        except Exception as e:
            print(f"下载失败: {file_name}, 错误: {e}")
    
    return downloaded_files

def main():
    print(f"--- 测试下载 MYD10C1 数据 --- 开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 下载特定文件
    downloaded_files = download_with_token()
    
    if downloaded_files:
        print(f"\n--- 成功下载 {len(downloaded_files)} 个文件 ---")
        for file in downloaded_files:
            print(f"  - {os.path.basename(file)}")
    else:
        print("\n--- 未下载任何文件 ---")
    
    print(f"--- 测试完成 --- 结束: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
