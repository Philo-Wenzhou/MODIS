#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import geopandas as gpd
from rasterio.features import rasterize
import affine

# =================配置参数=================
CHINA_LAT_MIN, CHINA_LAT_MAX = 18.0, 54.0
CHINA_LON_MIN, CHINA_LON_MAX = 72.5, 136.5
TARGET_RESOLUTION_X = 0.049960968
TARGET_RESOLUTION_Y = 0.049930652

# =================核心函数=================

def preprocess_water_mask(reference_tif, inland_shp, ocean_shp, output_mask):
    """生成水体掩码：1为水（需剔除），0为陆地"""
    print(">>> 预处理水体掩码...")
    try:
        with rasterio.open(reference_tif) as src:
            out_shape = src.shape
            out_transform = src.transform
            out_crs = src.crs
            profile = src.profile

        # 初始全部设为0（陆地）
        water_mask = np.zeros(out_shape, dtype=np.uint8)
        
        for shp in [inland_shp, ocean_shp]:
            if not os.path.exists(shp): 
                print(f"      跳过不存在的SHP: {shp}")
                continue
            gdf = gpd.read_file(shp)
            if gdf.empty: continue
            
            if gdf.crs != out_crs:
                gdf = gdf.to_crs(out_crs)
            
            # 【全局修改1】海洋边界不使用 buffer，防止吞噬海岸线积雪
            # 只对内陆水体（河流湖泊）做极小微调
            if "gis_osm_water" in shp:
                gdf['geometry'] = gdf.buffer(0.001) 

            geoms = [(geom, 1) for geom in gdf.geometry if not geom.is_empty]
            rasterize(geoms, out_shape=out_shape, transform=out_transform, 
                      out=water_mask, fill=0, default_value=1)

        # 检查掩码是否覆盖了全图
        water_ratio = np.sum(water_mask) / water_mask.size
        print(f"      掩码分析：水体占比 {water_ratio:.2%}")

        profile.update(dtype='uint8', count=1, nodata=0)
        with rasterio.open(output_mask, 'w', **profile) as dst:
            dst.write(water_mask, 1)
        return True
    except Exception as e:
        print(f"!!! 掩码生成失败: {e}")
        return False

def clean_snow_values(input_tif, output_tif):
    """清洗数值：保留0-100，其余设为NaN"""
    print(f">>> 清洗数值: {os.path.basename(input_tif)}")
    try:
        with rasterio.open(input_tif) as src:
            data = src.read(1).astype(np.float32)
            # MYD10C1: 0-100是积雪百分比，200是云，255是填充值
            # 只有 0-100 是我们需要保留的研究值
            valid_mask = (data >= 0) & (data <= 100)
            cleaned_data = np.where(valid_mask, data, np.nan)
            
            profile = src.profile
            profile.update(dtype='float32', nodata=np.nan)
            with rasterio.open(output_tif, 'w', **profile) as dst:
                dst.write(cleaned_data, 1)
        return True
    except Exception as e:
        print(f"!!! 清洗失败: {e}")
        return False

def merge_with_union(input_files, output_file):
    """【全局修改2】强化并集逻辑：确保任何一天的雪都能压过无雪"""
    print(f">>> 执行并集驱动合并...")
    try:
        with rasterio.open(input_files[0]) as src:
            profile = src.profile
            # 初始状态设为全 NaN
            res_data = np.full(src.shape, np.nan, dtype=np.float32)

        for f in input_files:
            with rasterio.open(f) as src:
                current = src.read(1)
                
                # 优先级1：如果当前像素观测到雪 (>0)，且比已有值更大（或已有值是0/NaN），更新它
                # 这样可以保证多天并集时，只要有一天有雪，结果就有雪
                snow_mask = (current > 0) & (current <= 100)
                # 只有当新值比旧值大，或者旧值是NaN时才更新（实现并集且取最大覆盖率）
                update_pos = snow_mask & ((current > res_data) | np.isnan(res_data))
                res_data[update_pos] = current[update_pos]
                
                # 优先级2：填充 NaN。如果目前还是 NaN 且新图有观测值（即便是0），也填进去
                fill_pos = np.isnan(res_data) & (~np.isnan(current))
                res_data[fill_pos] = current[fill_pos]

        # 统计结果
        snow_pixels = np.nansum(res_data > 0)
        print(f"      合并完成：观测到雪的像素点 = {snow_pixels}")

        with rasterio.open(output_file, 'w', **profile) as dst:
            dst.write(res_data, 1)
        return True
    except Exception as e:
        print(f"!!! 合并失败: {e}")
        return False

def apply_final_mask(input_tif, mask_tif, output_tif):
    """最后一步：剔除水体"""
    print(">>> 应用最终水体掩码...")
    try:
        with rasterio.open(input_tif) as src:
            data = src.read(1)
            profile = src.profile
        
        with rasterio.open(mask_tif) as msrc:
            mask = msrc.read(1) 
        
        # 将掩码为1（水体）的地方剔除
        # 如果你发现剔除后雪没了，请检查 mask 是否盖反了
        data[mask == 1] = np.nan 
        
        final_snow_count = np.nansum(data > 0)
        print(f"      最终结果：去水后剩余雪像素 = {final_snow_count}")
        
        with rasterio.open(output_tif, 'w', **profile) as dst:
            dst.write(data, 1)
    except Exception as e:
        print(f"!!! 最终脱水失败: {e}")

# =================主流程=================

def main():
    # 路径配置（请确保这些目录存在）
    raw_dir = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\result"
    work_dir = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\snow_result"
    inland_shp = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\gis_osm_water_a_free_1\gis_osm_water_a_free_1.shp"
    ocean_shp = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\gis_osm_water_a_free_1\china_water_polygons.shp"
    
    os.makedirs(work_dir, exist_ok=True)

    # 1. 批量清洗
    tifs = [os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(".tif")]
    if not tifs:
        print("!!! 错误：源目录中没有找到TIF文件")
        return

    cleaned_list = []
    for f in tifs:
        out = os.path.join(work_dir, "clean_" + os.path.basename(f))
        if clean_snow_values(f, out):
            cleaned_list.append(out)

    # 2. 合并并集
    merged_raw = os.path.join(work_dir, "merged_raw_union.tif")
    if merge_with_union(cleaned_list, merged_raw):
        
        # 3. 生成并应用掩码
        mask_tif = os.path.join(work_dir, "final_water_mask.tif")
        if preprocess_water_mask(merged_raw, inland_shp, ocean_shp, mask_tif):
            final_output = os.path.join(work_dir, "merged_china_snow_final.tif")
            apply_final_mask(merged_raw, mask_tif, final_output)
            print(f"\n任务圆满完成！")
            print(f"检查最终文件: {final_output}")

if __name__ == "__main__":
    main()