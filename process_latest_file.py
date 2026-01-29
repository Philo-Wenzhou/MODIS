#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
处理最新的 MYD10C1 文件
"""

import os
import subprocess

def process_latest_myd10c1():
    """
    处理最新的 MYD10C1 文件
    """
    print("处理最新的 MYD10C1 文件...")
    
    # 配置路径
    MRT_BIN_DIR = r"E:\MODISPro\MRT\bin"
    DATA_DIR = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\raw_hdf"
    OUTPUT_DIR = os.path.join(DATA_DIR, "result")
    
    # 确保输出目录存在
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # 1. 找到最新的 MYD10C1 文件
    print("\n1. 查找最新的 MYD10C1 文件...")
    myd10c1_files = [f for f in os.listdir(DATA_DIR) if f.endswith(".hdf") and "MYD10C1" in f]
    
    if not myd10c1_files:
        print("✗ 未找到 MYD10C1 文件")
        return
    
    # 按文件名排序（文件名包含日期信息）
    myd10c1_files.sort(reverse=True)
    latest_file = myd10c1_files[0]
    
    print(f"✓ 最新文件: {latest_file}")
    print(f"  共找到 {len(myd10c1_files)} 个 MYD10C1 文件")
    
    # 2. 处理最新文件
    print("\n2. 处理最新文件...")
    
    input_path = os.path.join(DATA_DIR, latest_file)
    output_name = latest_file.replace(".hdf", ".tif")
    output_path = os.path.join(OUTPUT_DIR, output_name)
    
    # PRM 文件内容
    prm_content = f"""
INPUT_FILENAME = {input_path}
SPECTRAL_SUBSET = ( 1 0 0 0 )
SPATIAL_SUBSET_TYPE = INPUT_LAT_LONG
SPATIAL_SUBSET_UL_CORNER = ( 54.0 72.5 )
SPATIAL_SUBSET_LR_CORNER = ( -18.0 136.0 )
OUTPUT_FILENAME = {output_path}
RESAMPLING_TYPE = BILINEAR
OUTPUT_PROJECTION_TYPE = AEA
OUTPUT_PROJECTION_PARAMETERS = ( 
 0.0 0.0 25.0
 47.0 105.0 0.0
 0.0 0.0 0.0
 0.0 0.0 0.0
 0.0 0.0 0.0 )
DATUM = WGS84
OUTPUT_PIXEL_SIZE = 1000
"""
    
    # 写入 PRM 文件
    prm_file = os.path.join(OUTPUT_DIR, "latest_task.prm")
    with open(prm_file, "w", encoding='utf-8') as f:
        f.write(prm_content)
    
    # 执行 resample 命令
    resample_exe = os.path.join(MRT_BIN_DIR, "resample.exe")
    print(f"正在处理: {latest_file} -> {output_name}")
    
    try:
        result = subprocess.run(
            [resample_exe, "-p", prm_file],
            shell=True,
            check=True,
            capture_output=True,
            text=True
        )
        print("✓ 处理成功！")
        print(f"  输出文件: {output_path}")
    except subprocess.CalledProcessError as e:
        print(f"✗ 处理失败: {e}")
        print(f"  错误信息: {e.stderr}")
        return
    
    # 3. 显示处理结果
    print("\n3. 处理结果:")
    print(f"✓ 成功处理最新的 MYD10C1 文件")
    print(f"  输入文件: {latest_file}")
    print(f"  输出文件: {output_name}")
    print(f"  输出目录: {OUTPUT_DIR}")
    
    return True

def main():
    success = process_latest_myd10c1()
    if success:
        print("\n✓ 任务完成！")
    else:
        print("\n✗ 任务失败。")

if __name__ == "__main__":
    main()
