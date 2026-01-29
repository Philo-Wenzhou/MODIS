import os
import subprocess

# 1. 路径配置
MRT_BIN_DIR = r"E:\MODISPro\MRT\bin"
DATA_DIR = r"E:\MODISPro\data\MYD10C1_61-20260128_081035"
OUTPUT_DIR = os.path.join(DATA_DIR, "result")

# 确保输出目录存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 2. PRM 模板 (严格匹配你提供的参数)
PRM_TEMPLATE = """
INPUT_FILENAME = {input_file}
SPECTRAL_SUBSET = ( 1 0 0 0 )
SPATIAL_SUBSET_TYPE = INPUT_LAT_LONG
SPATIAL_SUBSET_UL_CORNER = ( 54.0 72.5 )
SPATIAL_SUBSET_LR_CORNER = ( -18.0 136.0 )
OUTPUT_FILENAME = {output_file}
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

# 3. 开始循环处理
resample_exe = os.path.join(MRT_BIN_DIR, "resample.exe")

files = [f for f in os.listdir(DATA_DIR) if f.endswith(".hdf") and "MYD10C1" in f]
print(f"找到 {len(files)} 个待处理文件。")

for file_name in files:
    input_path = os.path.join(DATA_DIR, file_name)
    # 生成输出文件名，将 .hdf 替换为 .tif
    output_name = file_name.replace(".hdf", ".tif")
    output_path = os.path.join(OUTPUT_DIR, output_name)
    
    # 创建临时的 PRM 文件
    tmp_prm = os.path.join(OUTPUT_DIR, "current_task.prm")
    with open(tmp_prm, "w", encoding='utf-8') as f:
        f.write(PRM_TEMPLATE.format(input_file=input_path, output_file=output_path))
    
    # 执行 resample 命令
    print(f"正在处理: {file_name} -> {output_name}")
    try:
        # shell=True 在 Windows 环境下调用 MRT 较稳定
        result = subprocess.run([resample_exe, "-p", tmp_prm], 
                                shell=True, 
                                check=True, 
                                capture_output=True, 
                                text=True)
    except subprocess.CalledProcessError as e:
        print(f"!!! 处理失败: {file_name}")
        print(f"错误信息: {e.stderr}")

print("\n批量处理任务完成！请在 result 文件夹查看结果。")