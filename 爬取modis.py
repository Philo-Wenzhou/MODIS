import os
import earthaccess
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from osgeo import gdal
import affine
from datetime import datetime, timedelta
import re

# 显式启用 GDAL 异常处理，消除版本更新警告
gdal.UseExceptions()

# ================= 1. 环境与路径配置 =================
if os.name == 'nt':  # Windows
    BASE_DIR = r"E:\MODISPro\data\MYD10C1_61-20260128_081035"
else:                # Linux
    BASE_DIR = "/mnt/data/sdc/sfsnftp/Snow_mask"

RAW_DIR = os.path.join(BASE_DIR, "raw_hdf")       
TIF_DIR = os.path.join(BASE_DIR, "result")        
WORK_DIR = os.path.join(BASE_DIR, "snow_result")   
MASK_PATH = os.path.join(WORK_DIR, "china_standard_water_mask_500m.tif")

for d in [RAW_DIR, TIF_DIR, WORK_DIR]:
    os.makedirs(d, exist_ok=True)

# 标准地理参数
LAT_MIN, LAT_MAX = 18.0, 54.0000000050
LON_MIN, LON_MAX = 72.5, 136.5000000050
RES_X, RES_Y = 0.049960968, 0.049930652
AEA_PROJ = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# ================= 2. 自动化检索模块 =================

def get_file_date(f):
    m = re.search(r'A(\d{4})(\d{3})', f)
    return datetime(int(m.group(1)), 1, 1) + timedelta(days=int(m.group(2))-1) if m else None

def download_latest_snow():
    """自动化检索与下载 2026 年数据"""
    print(f"\n[{datetime.now()}] >>> 步骤 1: 启动 9 日自动检索...")
    earthaccess.login()
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=9)
    date_range = (start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
    
    # 使用 2026 专属 Concept ID 解决检索空值问题
    results = earthaccess.search_data(
        concept_id='C3091262825-NSIDC_CPRD',
        temporal=date_range,  # 之前漏掉了这一行
        count=9 
    )

    if not results:
        print("!!! [警告] 未发现新数据。")
        return []

    print(f"--- 捕捉到 {len(results)} 个云端条目，开始同步下载...")
    downloaded = earthaccess.download(results, RAW_DIR)
    return downloaded

# ================= 3. 核心处理与写入模块 =================

def process_pipeline(all_files):
    """执行 GDAL 转换与 4 日并集逻辑"""
    print(f"\n[{datetime.now()}] >>> 步骤 2: GDAL 转换与 0-100 波段清洗...")
    
    # 严格过滤：排除 XML，只处理 HDF
    hdf_list = [f for f in all_files if f.lower().endswith('.hdf')]
    
    for hdf_path in hdf_list:
        tif_name = os.path.basename(hdf_path).replace(".hdf", ".tif").replace(".HDF", ".tif")
        tif_out = os.path.join(TIF_DIR, tif_name)
        
        if os.path.exists(tif_out): continue
        
        try:
            ds = gdal.Open(hdf_path)
            if ds is None: continue
            snow_layer = ds.GetSubDatasets()[0][0]
            
            # 使用 GDAL Warp 代替 MRT 进行投影转换
            gdal.Warp(tif_out, snow_layer, dstSRS=AEA_PROJ, xRes=1000, yRes=1000,
                      resampleAlg='near', srcNodata=255,
                      outputBounds=[72.5, 18.0, 136.5, 54.0], outputBoundsSRS='EPSG:4326')
            print(f"    ✓ 转换完成: {tif_name}")
            ds = None 
        except Exception as e:
            print(f"    ✗ 处理 {os.path.basename(hdf_path)} 出错: {e}")

    print(f"\n[{datetime.now()}] >>> 步骤 3: 执行 4 日滚动并集与掩码应用...")
    tifs = sorted([os.path.join(TIF_DIR, f) for f in os.listdir(TIF_DIR) if f.endswith(".tif")], 
                  key=lambda x: get_file_date(x))
    
    if not os.path.exists(MASK_PATH):
        print(f"!!! 错误：掩码文件缺失，请检查 {MASK_PATH}")
        return

    # 获取网格参数
    w = int(round((LON_MAX - LON_MIN) / RES_X))
    h = int(round((LAT_MAX - LAT_MIN) / RES_Y))
    dst_trans = affine.Affine(RES_X, 0.0, LON_MIN, 0.0, -RES_Y, LAT_MAX)

    with rasterio.open(MASK_PATH) as msrc:
        water_mask = msrc.read(1).astype(bool)

    # 获取系统当前日期作为最新日期
    latest_system_date = datetime.now()

    for i, f in enumerate(tifs):
        current_file_date = get_file_date(f)
        group = tifs[max(0, i-3) : i+1]  # 当天+前3天，共4天
        union_data = np.full((h, w), np.nan, dtype=np.float32)
        
        for gf in group:
            with rasterio.open(gf) as src:
                temp = np.full((h, w), np.nan, dtype=np.float32)
                raw = src.read(1).astype(np.float32)
                
                # 严格清洗：仅保留 0-100 (积雪百分比)，剔除云(200)和填充值(255)
                raw = np.where((raw >= 0) & (raw <= 100), raw, np.nan)
                
                reproject(raw, temp, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=dst_trans, dst_crs="EPSG:4326", resampling=Resampling.nearest)
                
                # 并集算法：有雪(>0)优先更新，填充有效观测值
                snow_mask = (temp > 0)
                update = snow_mask & ((temp > union_data) | np.isnan(union_data))
                union_data[update] = temp[update]
                fill = np.isnan(union_data) & (~np.isnan(temp))
                union_data[fill] = temp[fill]

        # 最终应用地理掩码剔除水体
        union_data[water_mask] = np.nan
        
        # 基于系统日期命名：最新的文件使用今天的系统时间，然后依次往前递推
        # 计算偏移量：文件索引越大，日期越新
        date_offset = len(tifs) - 1 - i
        output_date = latest_system_date - timedelta(days=date_offset)
        out_name = os.path.join(WORK_DIR, f"Snow_{output_date.strftime('%Y%m%d')}.tif")
        
        # 写入 GeoTIFF 结果
        meta = {'driver': 'GTiff', 'height': h, 'width': w, 'count': 1, 'crs': "EPSG:4326",
                'transform': dst_trans, 'dtype': 'float32', 'nodata': np.nan}
        with rasterio.open(out_name, 'w', **meta) as dst:
            dst.write(union_data, 1)
        print(f"    ✓ 产物已写入: {os.path.basename(out_name)} (积雪像元: {np.nansum(union_data > 0)})")

if __name__ == "__main__":
    # 执行下载并获取下载后的文件列表
    downloaded = download_latest_snow()
    
    # 获取 RAW_DIR 下所有文件（包含新下和存量）进行流水线处理
    all_files_in_raw = [os.path.join(RAW_DIR, f) for f in os.listdir(RAW_DIR)]
    
    if all_files_in_raw:
        process_pipeline(all_files_in_raw)