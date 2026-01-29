import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import affine
from datetime import datetime, timedelta
import re

# 配置必须与文件1完全一致
LAT_MIN, LAT_MAX = 18.0, 54.0000000050
LON_MIN, LON_MAX = 72.5, 136.5000000050
RES_X, RES_Y = 0.049960968, 0.049930652

def get_file_date(f):
    m = re.search(r'A(\d{4})(\d{3})', f)
    return datetime(int(m.group(1)), 1, 1) + timedelta(days=int(m.group(2))-1) if m else None

def process_day(target_date, file_list, mask_path, output_path):
    # 目标网格设置
    w = int(round((LON_MAX - LON_MIN) / RES_X))
    h = int(round((LAT_MAX - LAT_MIN) / RES_Y))
    dst_trans = affine.Affine(RES_X, 0.0, LON_MIN, 0.0, -RES_Y, LAT_MAX)
    
    # 1. 滚动并集逻辑
    union_data = np.full((h, w), np.nan, dtype=np.float32)
    
    for f in file_list:
        with rasterio.open(f) as src:
            # 清洗并对齐到标准网格
            temp = np.full((h, w), np.nan, dtype=np.float32)
            raw = src.read(1).astype(np.float32)
            raw = np.where((raw >= 0) & (raw <= 100), raw, np.nan)
            
            reproject(raw, temp, src_transform=src.transform, src_crs=src.crs,
                      dst_transform=dst_trans, dst_crs="EPSG:4326", resampling=Resampling.nearest)
            
            # 并集更新：有雪优先
            snow_mask = (temp > 0)
            update = snow_mask & ((temp > union_data) | np.isnan(union_data))
            union_data[update] = temp[update]
            fill = np.isnan(union_data) & (~np.isnan(temp))
            union_data[fill] = temp[fill]

    # 2. 应用外部掩码
    with rasterio.open(mask_path) as msrc:
        water_mask = msrc.read(1).astype(bool)
    union_data[water_mask] = np.nan

    # 3. 存储
    meta = {'driver': 'GTiff', 'height': h, 'width': w, 'count': 1, 'crs': "EPSG:4326",
            'transform': dst_trans, 'dtype': 'float32', 'nodata': np.nan}
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(union_data, 1)

def main():
    raw_dir = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\result"
    work_dir = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\snow_result"
    mask_path = os.path.join(work_dir, "china_standard_water_mask_500m.tif")
    
    if not os.path.exists(mask_path):
        print("!!! 错误：请先运行 create_water_mask.py 生成掩码文件")
        
        return

    # 只处理实际存在的TIF文件
    files = []
    for f in os.listdir(raw_dir):
        if f.endswith(".tif"):
            file_path = os.path.join(raw_dir, f)
            if os.path.exists(file_path):
                files.append(file_path)
    
    # 按照日期排序
    files = sorted(files, key=lambda x: get_file_date(x))
    
    # 获取系统当前日期作为最新日期
    latest_system_date = datetime.now()

    for i, f in enumerate(files):
        current_date = get_file_date(f)
        group = files[max(0, i-3) : i+1] # 当天+前3天
        
        # 基于系统日期命名：最新的文件使用今天的系统时间，然后依次往前递推
        # 计算偏移量：文件索引越大，日期越新
        date_offset = len(files) - 1 - i
        output_date = latest_system_date - timedelta(days=date_offset)
        out_name = os.path.join(work_dir, f"Snow_{output_date.strftime('%Y%m%d')}.tif")
        
        print(f">>> 正在处理日期: {current_date.strftime('%Y-%m-%d')}，输出文件: {os.path.basename(out_name)}")
        process_day(current_date, group, mask_path, out_name)

if __name__ == "__main__":
    main()