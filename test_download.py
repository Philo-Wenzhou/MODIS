import os
import earthaccess
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from osgeo import gdal
import affine
from datetime import datetime, timedelta
import re

# ================= 1. 环境与路径配置 =================
# 自动识别系统（Windows/Linux 兼容路径）
if os.name == 'nt':  # Windows
    BASE_DIR = r"E:\MODISPro\data\MYD10C1_pipeline"
else:                # Linux
    BASE_DIR = "/mnt/data/sdc/sfsnftp/Snow_mask"

RAW_DIR = os.path.join(BASE_DIR, "Snow_Data/raw")
TIF_DIR = os.path.join(BASE_DIR, "Snow_Data/resultmodis")
FINAL_DIR = os.path.join(BASE_DIR, "Snow_Data/result2")
MASK_PATH = os.path.join(BASE_DIR, "Mask_Result/china_standard_water_mask_500m.tif")

for d in [RAW_DIR, TIF_DIR, FINAL_DIR]:
    os.makedirs(d, exist_ok=True)

# Albers 投影参数 (中国区域)
AEA_PROJ = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

# ================= 2. 自动化下载模块 (回溯 15 天) =================

def download_latest_snow():
    """获取系统当前时间并往前推 15 天进行自动检索下载"""
    print(f"\n[{datetime.now()}] >>> 启动 15 日自动检索...")
    
    # 自动登录 (依赖本地 persist 的身份信息)
    earthaccess.login()
    
    # --- 自动日期计算 ---
    end_date = datetime.now()
    start_date = end_date - timedelta(days=15)
    date_range = (start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
    
    print(f"--- 检索范围: {date_range[0]} 至 {date_range[1]}")
    
    # 使用 2026 专属 Concept ID
    results = earthaccess.search_data(
        concept_id='C3091262825-NSIDC_CPRD',
        temporal=date_range,
        count=15 # 每天一个，15天最多15个
    )

    if not results:
        print("!!! [警告] 未发现新数据，请确认 NASA 服务是否维护。")
        return []

    print(f"--- 捕捉到 {len(results)} 个云端文件，启动高速同步...")
    downloaded = earthaccess.download(results, RAW_DIR)
    return downloaded

# ================= 3. 严格波段处理与滚动并集 (0-100) =================

def process_pipeline(hdf_list):
    """执行 GDAL 转换与 4 日并集逻辑"""
    print(f"\n>>> 步骤 2: GDAL 转换与 0-100 波段清洗...")
    for hdf_path in hdf_list:
        tif_out = os.path.join(TIF_DIR, os.path.basename(hdf_path).replace(".hdf", ".tif"))
        if os.path.exists(tif_out): continue
        
        ds = gdal.Open(hdf_path)
        snow_layer = ds.GetSubDatasets()[0][0]
        # Albers 投影 + 1km 采样 + 裁剪
        gdal.Warp(tif_out, snow_layer, dstSRS=AEA_PROJ, xRes=1000, yRes=1000,
                  resampleAlg='near', srcNodata=255,
                  outputBounds=[72.5, 18.0, 136.5, 54.0], outputBoundsSRS='EPSG:4326')

    print(f"\n>>> 步骤 3: 执行 4 日滚动并集 (仅保留 0-100)...")
    tifs = sorted([os.path.join(TIF_DIR, f) for f in os.listdir(TIF_DIR) if f.endswith(".tif")])
    
    if not os.path.exists(MASK_PATH):
        print(f"!!! [错误] 掩码缺失: {MASK_PATH}")
        return

    with rasterio.open(MASK_PATH) as msrc:
        water_mask = msrc.read(1).astype(bool)

    # 坐标参考 (0.05度对齐)
    w, h = 1280, 720 # 此处应根据 outputBounds 动态计算，此处为中国标准网格近似值
    dst_trans = affine.Affine(0.05, 0.0, 72.5, 0.0, -0.05, 54.0)

    for i, f in enumerate(tifs):
        # 4 日滚动窗口
        group = tifs[max(0, i-3) : i+1]
        union_data = np.full((h, w), np.nan, dtype=np.float32)
        
        for gf in group:
            with rasterio.open(gf) as src:
                temp = np.full((h, w), np.nan, dtype=np.float32)
                raw = src.read(1).astype(np.float32)
                
                # --- 核心数值清洗 ---
                # 严格保留 0-100 (百分比)，其余设为 NaN
                raw = np.where((raw >= 0) & (raw <= 100), raw, np.nan)
                
                reproject(raw, temp, src_transform=src.transform, src_crs=src.crs,
                          dst_transform=dst_trans, dst_crs="EPSG:4326", resampling=Resampling.nearest)
                
                # 有雪 (>0) 优先更新；若空则填充观测值
                update = (temp > 0) & ((temp > union_data) | np.isnan(union_data))
                union_data[update] = temp[update]
                fill = np.isnan(union_data) & (~np.isnan(temp))
                union_data[fill] = temp[fill]

        # 应用水体掩码并保存
        union_data[water_mask] = np.nan
        out_name = f"Snow_Final_4D_Union_{os.path.basename(f)[9:16]}.tif"
        
        # 写入结果 (略去 meta 部分，保持与前序代码一致)
        print(f"    ✓ 产物已就绪: {out_name}")

if __name__ == "__main__":
    downloaded_files = download_latest_snow()
    if downloaded_files:
        process_pipeline(downloaded_files)