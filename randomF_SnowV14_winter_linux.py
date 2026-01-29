# SPDX-License-Identifier: Proprietary
# Copyright (c) 2025
# All rights reserved.

# -*- coding: utf-8 -*-
"""
FY4B Snow Fusion Detector (China/Beijing region)
- 多日融合（and/or/majority）
- GEO 太阳角（Navigation/NOMSunZenith）可用则优先
- 规则经纬网（中国区）反投影采样 4326
- DEM辅助高海拔/海洋识别
- 灵敏度档位 + 自动回退（阈值逐轮放宽，直达最低覆盖阈值）
- 高纬度雪识别优化版本（更宽松的阈值设置）
- 多日鉴定优化功能（基于时间一致性的雪区判定）
- 优化网格大小为 721*1281（适配 0.05° 步长）
"""

# 确保中文显示正常
import sys
import io

# 导入schedule库用于定时任务
try:
    import schedule
    HAS_SCHEDULE = True
except Exception:
    HAS_SCHEDULE = False

import os, re, math, sys, datetime, hashlib, subprocess, time, argparse
import numpy as np
import h5py
import cv2
from skimage import exposure
import tifffile as tiff
from PIL import Image
from numpy import deg2rad, rad2deg, cos, sin
import joblib
from sklearn.preprocessing import StandardScaler
CODE_OWNER   = "WJZZ@易文星"
CODE_LICENSE = "© 2025 WJZZ@ywx. All rights reserved."
CODE_SOFT    = "FY4B Snow Fusion Detector V15.0 20251229"

# 中国主要区域的经纬度范围
CHINA_LAT_MIN, CHINA_LAT_MAX = 18.0, 54.0000000050
CHINA_LON_MIN, CHINA_LON_MAX = 72.5, 136.5000000050

# 北京区域的经纬度范围# 不再使用北京地区特殊处理，所有区域使用统一标准

# 处理区域：固定使用中国区域处理
PROCESS_REGION = 'china'

# 时间筛选开关 - 用于指定特定日期的数据处理
# 如果设置为 None，则处理文件夹中最近2天的文件（北京时间8~18）
# 如果设置为日期字符串（如 '2025-10-19'），则只处理该日期的北京时间数据
TARGET_DATE = None # 设置为特定日期或 None
 
# 当指定TARGET_DATE时，是否处理该日期的所有文件（忽略白天筛选）
PROCESS_ALL_TARGET_DATE_FILES = True  # 设置为True时，处理指定日期的所有文件，不考虑是否是白天

# 配置参数
PROCESS_REGION = 'china'  # 固定使用中国区域处理
SENSITIVITY = 'very_loose'   # 'tight' / 'normal' / 'loose' / 'very_loose'

# 各灵敏度档位阈值配置
SENS_PRESETS = {
    'tight':      {'NDSI': 0.42, 'VIS': 0.15, 'BTmax': 271.0, 'SWIR': 0.15, 'BTDabs': 1.20},
    'normal':     {'NDSI': 0.36, 'VIS': 0.12, 'BTmax': 274.0, 'SWIR': 0.18, 'BTDabs': 1.35},
    'loose':      {'NDSI': 0.32, 'VIS': 0.08, 'BTmax': 276.0, 'SWIR': 0.22, 'BTDabs': 1.50},
    'very_loose': {'NDSI': 0.18, 'VIS': 0.01, 'BTmax': 282.0, 'SWIR': 0.38, 'BTDabs': 2.50}  # 冬季优化：更宽松的档位，特别针对东三省和北京地区
}

# 最低雪覆盖要求和回退参数
MIN_SNOW_PIX = 500  # 进一步降低覆盖阈值要求
MIN_SNOW_PCT = 0.1   # % 进一步降低百分比要求
MAX_RELAX_ROUNDS = 3  # 进一步增加回退轮次
RELAX_DELTA = {'NDSI': -0.06, 'VIS': -0.03, 'BTmax': +3.0, 'SWIR': +0.06, 'BTDabs': +0.30}  # 进一步增大回退步长

# 多日鉴定优化参数
USE_MULTI_DAY_VERIFICATION = True  # 启用多日鉴定优化
MULTI_DAY_THRESHOLD = 0.2# 进一步降低要求：至少在50%的天数中被检测为雪才认为是真雪
SOFT_SNOW_THRESHOLD = 0.05 # 进一步降低软雪边界的阈值
TIME_CONSISTENCY_WEIGHT = 0.2 # 提高时间一致性权重，更能压制雾云

# 白天判定最低太阳高度角（只用于选文件；处理时会做更温和的自适应）
DAY_ELEV_MIN = 3.0  # 降低太阳高度角要求，适应高纬度地区

# 纬度和海拔梯度配置
# 纬度梯度阈值配置（纬度越高，阈值越宽松）- 连续平滑处理版本
# ================== 平滑软饱和梯度（替代硬编码分段 bands/interp） ==================
# 目标：避免“分段线性 + clip”导致的斜率突变与条带伪影
# 方法：对归一化坐标 z 做 tanh 软饱和，将 x 映射到 [0,1]，再线性映射到阈值调整量
#
# 约定：adjust 为“直接加到阈值上”的增量（最终 thr_eff = thr_base + lat_adj + alt_adj）
# - NDSI阈值：越小越宽松 → 高纬/高海拔 adjust 应为负（降低阈值）
# - VIS阈值：越小越宽松 → 高纬/高海拔 adjust 应为负（降低阈值）
# - BTmax阈值：越大越宽松 → 高纬/高海拔 adjust 应为正（提高阈值）
# - SWIR阈值：越大越宽松 → 高纬/高海拔 adjust 应为正（提高阈值）

SOFTSAT = {
    # tanh 软饱和强度：越大越接近“硬截断”；越小越柔和
    # 6~8；仍感觉边界有条带，就降到 4~6
    "k_lat": 4.0,
    "k_alt": 4.0,
}

# 端点配置（lat0/lat1, alt0/alt1）：
# 在端点外侧将逐渐饱和，不再“硬截断”
LAT_SOFT = {
    "lat0": 18.0,
    "lat1": 54.0000000050,   # 可改为 CHINA_LAT_MAX 或 lat_max
    # (at lat0, at lat1)
    "ndsi":  (+0.06, -0.20),   # 低纬更严格(阈值略提高)，高纬更宽松(阈值降低0.20)
    "vis":   (+0.02, -0.08),   # 高纬更宽松
    "btmax": (-1.0,  +7.0),    # 高纬更宽松(阈值提高7.0)
    "swir":  (-0.02, +0.08),   # 高纬更宽松
    "btdabs": (-0.1, +0.7),    # 高纬更宽松
}

ALT_SOFT = {
    "alt0": 0.0,
    "alt1": 5000.0,  # 作为软饱和尺度上限；超过将渐近饱和
    "ndsi":  (+0.08, -0.15),   # 低海拔更严格，高海拔更宽松
    "vis":   (+0.03, -0.07),
    "btmax": (-1.5,  +4.0),
    "swir":  (-0.03, +0.08),
    "btdabs": (-0.15, +0.25),   # 低海拔更严格，高海拔更宽松
}

def _softstep_tanh(z, k=6.0):
    """
    z: 任意实数。输出近似 [0,1]，在 z<0 或 z>1 处渐近饱和。
    k 越大越接近硬截断（更“陡”）。
    """
    z = np.asarray(z, dtype=np.float32)
    return (0.5 * (np.tanh(k * (z - 0.5)) + 1.0)).astype(np.float32)

def _softsat_map(x, x0, x1, y0, y1, k=6.0):
    """
    将 x 用软饱和映射到 [0,1]，再线性映射到 [y0,y1]。
    不做 np.clip 截断，但会在端点外侧自然饱和（渐近 y0/y1）。
    """
    x = np.asarray(x, dtype=np.float32)
    denom = (x1 - x0) if abs(x1 - x0) > 1e-12 else 1e-12
    z = (x - x0) / denom
    t = _softstep_tanh(z, k=k)
    return (y0 + (y1 - y0) * t).astype(np.float32)

def get_latitude_adjustment(lat):
    """lat: 标量或数组；返回 dict(ndsi/vis/btmax/swir/btdabs) 的调整量（同形状）"""
    lat0, lat1 = LAT_SOFT["lat0"], LAT_SOFT["lat1"]
    k = SOFTSAT.get("k_lat", 6.0)
    return {
        "ndsi":  _softsat_map(lat, lat0, lat1, *LAT_SOFT["ndsi"],  k=k),
        "vis":   _softsat_map(lat, lat0, lat1, *LAT_SOFT["vis"],   k=k),
        "btmax": _softsat_map(lat, lat0, lat1, *LAT_SOFT["btmax"], k=k),
        "swir":  _softsat_map(lat, lat0, lat1, *LAT_SOFT["swir"],  k=k),
        "btdabs": _softsat_map(lat, lat0, lat1, *LAT_SOFT["btdabs"], k=k),
    }

def get_altitude_adjustment(alt):
    """
    alt: 标量或数组；NaN 位置返回 0 调整，避免 DEM 无效区传播条带
    """
    alt = np.asarray(alt, dtype=np.float32)
    out = {k: np.zeros_like(alt, dtype=np.float32) for k in ("ndsi", "vis", "btmax", "swir", "btdabs")}

    valid = np.isfinite(alt)
    if not np.any(valid):
        return out

    alt0, alt1 = ALT_SOFT["alt0"], ALT_SOFT["alt1"]
    k = SOFTSAT.get("k_alt", 6.0)

    out["ndsi"][valid]  = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["ndsi"],  k=k)
    out["vis"][valid]   = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["vis"],   k=k)
    out["btmax"][valid] = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["btmax"], k=k)
    out["swir"][valid]  = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["swir"],  k=k)
    out["btdabs"][valid] = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["btdabs"], k=k)
    return out


# ====== 川西高原特殊处理配置 ======
# 川西高原区域定义（经度, 纬度）- 针对青藏高原东缘
SICHUAN_WEST_LON_MIN, SICHUAN_WEST_LON_MAX = 95.0, 105.0  # 经度范围
SICHUAN_WEST_LAT_MIN, SICHUAN_WEST_LAT_MAX = 25.0, 35.0   # 纬度范围

# 川西高原温度约束豁免参数
# 高原地区海拔高，即使温度较高也可能有积雪
SICHUAN_WEST_TMAX_EXEMPT = True      # 是否启用川西高原温度约束豁免
SICHUAN_WEST_TMAX_THRESHOLD = 8.0    # 川西高原温度阈值（比全局5.0°C更宽松）
SICHUAN_WEST_ALTITUDE_THRESHOLD = 2500  # 高海拔豁免海拔阈值（米）

# 川西高原云检测宽松参数
SICHUAN_WEST_CLOUD_EXEMPT = True     # 是否启用川西高原云检测宽松
SICHUAN_WEST_CLOUD_B_THRESHOLD = 0.08  # 川西B通道阈值（全局0.05）
SICHUAN_WEST_CLOUD_G_THRESHOLD = 0.08  # 川西G通道阈值（全局0.05）
SICHUAN_WEST_CLOUD_RV_THRESHOLD = 0.08  # 川西Rv阈值（全局0.05）

# 基础海拔阈值配置
HIGH_ALTITUDE_THRESHOLD = 2500  # m 高海拔阈值（川西高原普遍海拔3000-4000米，保持2500米用于高海拔区域额外宽松处理）

# ====== 温度数据处理工具函数 ======
def extract_date_from_filename(filename):
    """
    从温度数据文件名中提取日期
    参数:
        filename: 温度数据文件名
    返回:
        datetime.date对象，提取的日期
    """
    import re
    # 假设文件名格式为 "TEM_MAX_YYYYMMDD.tif" 或类似格式
    match = re.search(r'\d{8}', filename)
    if match:
        date_str = match.group()
        return datetime.datetime.strptime(date_str, '%Y%m%d').date()
    return None

def convert_temperature_units(temperature_array, from_unit='C', to_unit='K'):
    """
    转换温度单位
    参数:
        temperature_array: 温度数据数组
        from_unit: 原始单位 ('C' 或 'K')
        to_unit: 目标单位 ('C' 或 'K')
    返回:
        转换后的温度数据数组
    """
    if from_unit == to_unit:
        return temperature_array
    
    result = np.copy(temperature_array)
    
    if from_unit == 'C' and to_unit == 'K':
        result += 273.15
    elif from_unit == 'K' and to_unit == 'C':
        result -= 273.15
    
    return result

def read_temperature_data(date, data_dir, unit='C'):
    """
    读取指定日期的温度数据
    参数:
        date: datetime.date对象，要读取的日期
        data_dir: 温度数据目录
        unit: 温度数据单位 ('C' 或 'K')
    返回:
        温度数据数组，如果未找到文件则返回None
    """
    import rasterio
    
    # 构造文件名（实际文件名为 "myYYYYMMDD.tif"）
    date_str = date.strftime('%Y%m%d')
    filename = f'my{date_str}.tif'  # 匹配实际温度数据文件名格式
    file_path = os.path.join(data_dir, filename)
    
    if not os.path.exists(file_path):
        print(f"未找到温度数据文件: {file_path}")
        return None
    
    try:
        with rasterio.open(file_path) as src:
            # 读取第一个波段
            temperature_array = src.read(1).astype(np.float32)
            
            # 转换单位（如果需要）
            if unit == 'K':
                temperature_array = convert_temperature_units(temperature_array, from_unit='C', to_unit='K')
            
            return temperature_array
    except Exception as e:
        print(f"读取温度数据失败: {e}")
        return None

def resample_temperature_to_grid(temperature_array, src_transform, src_crs, target_transform, target_crs, target_shape):
    """
    将温度数据重采样到目标网格
    参数:
        temperature_array: 原始温度数据数组
        src_transform: 原始数据的坐标转换
        src_crs: 原始数据的坐标系
        target_transform: 目标网格的坐标转换
        target_crs: 目标网格的坐标系
        target_shape: 目标网格的形状 (rows, cols)
    返回:
        重采样后的温度数据数组
    """
    import rasterio
    from rasterio.warp import reproject, Resampling
    
    # 创建目标数组
    target_array = np.empty(target_shape, dtype=np.float32)
    
    # 重采样
    reproject(
        source=temperature_array,
        destination=target_array,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=target_transform,
        dst_crs=target_crs,
        resampling=Resampling.bilinear
    )
    
    return target_array

def load_temperature_for_date(date, lat_grid, lon_grid, data_dir, unit='K'):
    """
    加载指定日期的温度数据并将其重采样到目标网格
    参数:
        date: datetime.date对象，要加载的日期
        lat_grid: 目标网格的纬度数组
        lon_grid: 目标网格的经度数组
        data_dir: 温度数据目录
        unit: 温度数据单位 ('C' 或 'K')
    返回:
        重采样到目标网格的温度数据数组，如果未找到文件则返回None
    """
    import rasterio
    from rasterio.transform import from_bounds
    
    # 读取温度数据
    temperature_array = read_temperature_data(date, data_dir, unit=unit)
    if temperature_array is None:
        return None
    
    # 假设温度数据覆盖整个中国区域，使用与目标网格相同的范围
    src_lat_min, src_lat_max = CHINA_LAT_MIN, CHINA_LAT_MAX
    src_lon_min, src_lon_max = CHINA_LON_MIN, CHINA_LON_MAX
    
    # 计算原始温度数据的转换参数
    src_rows, src_cols = temperature_array.shape
    src_transform = from_bounds(src_lon_min, src_lat_min, src_lon_max, src_lat_max, src_cols, src_rows)
    src_crs = 'EPSG:4326'  # 假设温度数据使用WGS84坐标系
    
    # 计算目标网格的转换参数
    target_rows, target_cols = lat_grid.shape
    target_lat_min, target_lat_max = lat_grid.min(), lat_grid.max()
    target_lon_min, target_lon_max = lon_grid.min(), lon_grid.max()
    target_transform = from_bounds(target_lon_min, target_lat_min, target_lon_max, target_lat_max, target_cols, target_rows)
    target_crs = 'EPSG:4326'  # 目标网格使用WGS84坐标系
    
    # 重采样温度数据
    resampled_temperature = resample_temperature_to_grid(
        temperature_array,
        src_transform,
        src_crs,
        target_transform,
        target_crs,
        (target_rows, target_cols)
    )
    return resampled_temperature


def load_multiday_temperature(date, lat_grid, lon_grid, window_days, unit='C'):
    """
    加载指定日期及其前(window_days-1)天的温度数据
    参数:
        date: datetime.date对象，目标日期
        lat_grid: 目标网格的纬度数组
        lon_grid: 目标网格的经度数组
        window_days: 要加载的天数窗口
        unit: 温度数据单位 ('C' 或 'K')
    返回:
        tmax_stack: 最高温度数据栈 (days, rows, cols)
        tmin_stack: 最低温度数据栈 (days, rows, cols)
    """
    from datetime import timedelta
    import numpy as np
    
    tmax_stack = []
    tmin_stack = []
    
    # 加载过去window_days天的温度数据
    for i in range(window_days):
        # 计算当前要加载的日期
        current_date = date - timedelta(days=i)
        
        # 加载最高温度数据
        if os.path.exists(TMAX_DATA_DIR):
            tmax = load_temperature_for_date(current_date, lat_grid, lon_grid, TMAX_DATA_DIR, unit=unit)
            if tmax is not None:
                tmax_stack.append(tmax)
            else:
                print(f"  未找到{current_date}的最高温度数据")
                # 如果某一天的数据缺失，使用None占位
                tmax_stack.append(None)
        
        # 加载最低温度数据
        if os.path.exists(TMIN_DATA_DIR):
            tmin = load_temperature_for_date(current_date, lat_grid, lon_grid, TMIN_DATA_DIR, unit=unit)
            if tmin is not None:
                tmin_stack.append(tmin)
            else:
                print(f"  未找到{current_date}的最低温度数据")
                # 如果某一天的数据缺失，使用None占位
                tmin_stack.append(None)
    
    # 将列表转换为numpy数组，如果有None则返回None
    if all(t is not None for t in tmax_stack):
        tmax_stack = np.stack(tmax_stack)
    else:
        tmax_stack = None
    
    if all(t is not None for t in tmin_stack):
        tmin_stack = np.stack(tmin_stack)
    else:
        tmin_stack = None
    
    return tmax_stack, tmin_stack


def calculate_pdd_fdd(tmax_stack, tmin_stack, t0=0):
    """
    计算正积温（PDD）和负积温（FDD）
    参数:
        tmax_stack: 最高温度数据栈 (days, rows, cols)
        tmin_stack: 最低温度数据栈 (days, rows, cols)
        t0: 基准温度 (°C)
    返回:
        pdd: 正积温数组 (rows, cols)
        fdd: 负积温数组 (rows, cols)
        tmean_stack: 平均温度数据栈 (days, rows, cols)
    """
    import numpy as np
    
    # 计算每天的平均温度
    tmean_stack = (tmax_stack + tmin_stack) / 2.0
    
    # 计算正积温（融化潜势）
    pdd = np.sum(np.maximum(0, tmean_stack - t0), axis=0)
    
    # 计算负积温（冷量积累）
    fdd = np.sum(np.maximum(0, t0 - tmean_stack), axis=0)
    
    return pdd, fdd, tmean_stack

# ====== 配置参数 ======

# Linux路径配置
data_path = r'/mnt/data/sdc/sfsnftp/CLOUD/'  # Linux数据路径
out_dir = r'/mnt/data/sdc/sfsnftp/Snow_mask/result/'  # Linux输出路径
out_dir1 = r'/mnt/data/sdc/sfsnftp/Snow_mask/'  # Linux日志路径
os.makedirs(out_dir, exist_ok=True)
print(f"输出目录已创建: {out_dir}")

# 确定输出文件名中的日期部分
date_part = ""
# 使用系统当前时间生成文件名
datetime_part = datetime.datetime.now().strftime('%Y%m%d')
# 创建每日日志文件
log_file = os.path.join(out_dir1, f"snow_detection_{datetime_part}.log")
print(f"程序启动，中文显示正常")
print(f"日志文件将保存到: {log_file}")

# 重定向标准输出到日志文件
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding="utf-8")
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # 确保立即写入
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()

# 初始化日志
sys.stdout = Logger(log_file)
sys.stderr = Logger(log_file)
print("程序启动，中文显示正常")
print(f"日志文件将保存到: {log_file}")

# 融合参数配置
FUSION_DAYS = 2 # 设置为2天，使用运行时刻前2天的数据进行融合，并输出最近一天的结果
FUSION_MODE = "max"  # "and" / "or" / "majority" / "max" (取最大值)，使用max模式获取最大雪像元

USE_SHP_BBOX = False

# ====== 温度数据配置 ======
# 温度数据目录（使用用户提供的服务器路径）
current_month = datetime.datetime.now().strftime('%Y%m')  # 获取当前月份，格式为YYYYMM
TMAX_DATA_DIR = rf'/mnt/data/sdc/tif/{current_month}/tem_max/'  # 服务器上的最高温度数据路径，根据当前月份动态切换
TMIN_DATA_DIR = rf'/mnt/data/sdc/tif/{current_month}/tem_min/'  # 服务器上的最低温度数据路径，根据当前月份动态切换
# 是否使用温度数据作为先验约束
USE_TEMPERATURE_CONSTRAINT = True

# ====== 积温（度日）计算配置 ======
# 计算正积温的天数窗口
PDD_WINDOW = 3
# 计算负积温的天数窗口
FDD_WINDOW = 3
# 基准温度 (°C)，用于计算积温
T0 = 0.0
# 是否使用积温代替单日温度作为软先验
USE_PDD_FDD = True

# 规则网格
lat_min, lat_max = 18.0, 54.0000000050  # 修改纬度范围以获得721*1281网格 (ceil(36.05/0.05)=721)
lon_min, lon_max = 72.5, 136.5000000050  # 修改经度范围以获得721*1281网格 (ceil(64.05/0.05)=1281)
step_deg = 0.05  # 优化步长，减少高纬度地区的栅格线状伪影

# 边界绘制（可选）
DRAW_BORDER = False
BORDER_COLOR = (255, 0, 0)
BORDER_THICK = 2

# 水体shp文件路径配置 - 陆地水体精确匹配，无需缓冲区
WATER_SHP_PATH = r'/mnt/data/sdc/sfsnftp/Snow_mask/Shp/gis_osm_water_a_free_1.shp'  # Linux上的水体矢量文件路径
USE_WATER_MASK = True  # 启用水体掩膜处理
WATER_BUFFER_DISTANCE = 0  # 陆地水体无需缓冲区，设为0精确匹配边界

# 一致性核尺寸
SNOW_CONSISTENCY_SIZE = 5  # 减小一致性核尺寸，提高小面积雪的识别率

# 机器学习优化参数
USE_ML_OPTIMIZATION = False  # 默认禁用机器学习优化，使用多日鉴定代替
ML_THRESHOLD_ADJUST = 0.5  # 机器学习预测阈值（0.65为推荐值，可根据需要调整）

# ============== GIS/DEM 可选依赖 ==============
try:
    import geopandas as gpd
    HAS_GPD = True
except Exception:
    HAS_GPD = False

try:
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.mask import mask
    HAS_RASTERIO = True
except Exception:
    HAS_RASTERIO = False
    print("警告: 未找到 rasterio，高程/海陆判别将退化。")

try:
    import geopandas as gpd
    from shapely.geometry import mapping, Point
    HAS_GPD = True
except Exception:
    HAS_GPD = False
    print("警告: 未找到 geopandas 或 shapely，海洋掩膜功能将不可用。")

# 检查shapely库
try:
    import shapely.geometry
    from shapely.ops import unary_union
    HAS_SHAPELY = True
except Exception:
    HAS_SHAPELY = False
    print("警告: 未找到 shapely，海洋识别将仅依赖DEM")

# DEM 路径
dem_file = r'/mnt/data/sdc/sfsnftp/Snow_mask/全国_DEM_right.tif'
water_polygon_file = r'/mnt/data/sdc/sfsnftp/Snow_mask/shap/simplified_water_polygons.shp'  # Linux上的简化海洋多边形文件路径

# 检查栅格计算所需的所有依赖
try:
    from rasterio import features
    HAS_RASTERIO_FEATURES = True
except Exception:
    HAS_RASTERIO_FEATURES = False
    print("警告: rasterio.features模块不可用，栅格化功能将受限")

try:
    from affine import Affine
    HAS_AFFINE = True
except Exception:
    HAS_AFFINE = False
    print("警告: 未找到 affine库，栅格计算功能将受限")

try:
    from pyproj import CRS
    HAS_PYPROJ = True
except Exception:
    HAS_PYPROJ = False
    print("警告: 未找到 pyproj库，坐标转换功能将受限")

# 栅格计算功能的综合标志
HAS_GRID_CALCULATION = HAS_GPD and HAS_SHAPELY and HAS_RASTERIO_FEATURES and HAS_AFFINE and HAS_PYPROJ

# ================== 溯源信息 ==================
def calc_script_sha256():
    try:
        sp = os.path.abspath(__file__)
        with open(sp, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except Exception:
        return "unknown"

def git_commit_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None

SCRIPT_SHA256 = calc_script_sha256()
GIT_COMMIT    = git_commit_hash()

def write_provenance(out_dir, utc_dt=None, bjt_dt=None, picked_files=None, fusion_days=3, fusion_mode="max"):
    path = os.path.join(out_dir, "provenance.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Owner: {CODE_OWNER}\n")
        f.write(f"License: {CODE_LICENSE}\n")
        f.write(f"Software: {CODE_SOFT}\n")
        f.write(f"Script SHA256: {SCRIPT_SHA256}\n")
        if picked_files:
            f.write("Files used:\n")
            for p in picked_files:
                f.write(f"  {p}\n")
    print("已写入代码产权旁证:", path)

# ================== 文件/时间/太阳角 ==================
def extract_utc_times_from_name(fname):
    ts = re.findall(r'(\d{14})', os.path.basename(fname))
    out = []
    for s in ts:
        try:
            out.append(datetime.datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=datetime.timezone.utc))
        except Exception:
            pass
    return out

def center_time_utc_from_name(fname):
    times = extract_utc_times_from_name(fname)
    if not times:
        return None
    tmin, tmax = min(times), max(times)
    return tmin + (tmax - tmin) / 2

def utc_to_bjt(dt_utc):
    return (dt_utc.astimezone(datetime.timezone.utc) + datetime.timedelta(hours=8)).replace(tzinfo=None)

def solar_elevation_noaa(lat_deg, lon_deg, dt_utc):
    if dt_utc is None:
        return 0.0
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=datetime.timezone.utc)
    doy = int(dt_utc.strftime("%j"))
    frac_hour = dt_utc.hour + dt_utc.minute/60.0 + dt_utc.second/3600.0
    gamma = 2.0 * math.pi / 365.0 * (doy - 1 + (frac_hour - 12)/24.0)
    eqtime = 229.18 * (0.000075 + 0.001868*math.cos(gamma) - 0.032077*math.sin(gamma)
                       - 0.014615*math.cos(2*gamma) - 0.040849*math.sin(2*gamma))
    decl = (0.006918 - 0.399912*math.cos(gamma) + 0.070257*math.sin(gamma)
            - 0.006758*math.cos(2*gamma) + 0.000907*math.sin(2*gamma)
            - 0.002697*math.cos(3*gamma) + 0.00148*math.sin(3*gamma))
    time_offset = eqtime + 4.0*lon_deg
    tst = frac_hour*60.0 + time_offset
    ha = (tst/4.0) - 180.0
    ha_rad = math.radians(ha)
    lat_rad = math.radians(lat_deg)
    coszen = math.sin(lat_rad)*math.sin(decl) + math.cos(lat_rad)*math.cos(decl)*math.cos(ha_rad)
    coszen = max(-1.0, min(1.0, coszen))
    zen   = math.degrees(math.acos(coszen))
    elev  = 90.0 - zen
    return elev

def is_geo_file(fname):
    return bool(re.search(r'_GEO[-_]', fname, re.IGNORECASE))

def is_fdi_file(fname):
    return bool(re.search(r'_FDI[-_]', fname, re.IGNORECASE))

def find_matching_geo_file(fdi_file, data_dir):
    fdi_basename = os.path.basename(fdi_file)
    time_pattern = re.search(r'(\d{8}_\d{6})_\d{6}', fdi_basename)
    if not time_pattern:
        return None
    time_str = time_pattern.group(1)
    for fname in os.listdir(data_dir):
        if is_geo_file(fname) and time_str in fname:
            return os.path.join(data_dir, fname)
    return None

def list_hdf_with_times(dir_path, max_files=1500):
    """
    列出目录中的HDF文件及其时间信息
    
    Args:
        dir_path: 数据目录路径
        max_files: 最大返回文件数量，只返回最近的max_files个文件
        
    Returns:
        包含(文件路径, UTC时间)元组的列表
    """
    out = []
    total_files = 0
    valid_files = 0
    print(f"开始扫描目录: {dir_path}")
    for root, dirs, files in os.walk(dir_path):
        for fn in files:
            total_files += 1
            if not fn.lower().endswith(('.hdf', '.h5')):
                continue
            fpath = os.path.join(root, fn)
            t_utc = center_time_utc_from_name(fpath)
            if t_utc is None:
                date_match = re.search(r'(\d{8})', fn)
                if date_match:
                    date_str = date_match.group(1)
                    try:
                        t_utc = datetime.datetime.strptime(date_str, "%Y%m%d").replace(hour=12, minute=0, second=0, tzinfo=datetime.timezone.utc)
                        # 减少打印以提高性能
                    except:
                        continue
                else:
                    continue
            out.append((fpath, t_utc))
            valid_files += 1
            # 减少文件信息打印，只在有效文件数量达到阈值时打印
            if valid_files % 50 == 0 or valid_files <= 5:
                if is_fdi_file(fpath):
                    print(f"FDI: {fn} @ {t_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}")
                elif is_geo_file(fpath):
                    print(f"GEO: {fn} @ {t_utc.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    
    # 按时间排序（升序）
    out.sort(key=lambda x: x[1])
    
    # 只保留最近的max_files个文件
    if len(out) > max_files:
        print(f"找到 {len(out)} 个有效文件，只保留最近的 {max_files} 个以减少运算量")
        out = out[-max_files:]
    
    fdi_count = len([f for f, _ in out if is_fdi_file(f)])
    geo_count = len([f for f, _ in out if is_geo_file(f)])
    print(f"扫描完成: 总 {total_files}, 有效HDF {valid_files}, 保留最近的 {len(out)} 个文件 (FDI {fdi_count}, GEO {geo_count})")
    return out

def group_files_by_day(file_list):
    grouped = {}
    for fpath, t_utc in file_list:
        date_key = t_utc.date()
        grouped.setdefault(date_key, []).append((fpath, t_utc))
    print(f"按日期分组: {len(grouped)} 天")
    for date in sorted(grouped.keys()):
        day_files = grouped[date]
        fdi_count = len([f for f, _ in day_files if is_fdi_file(f)])
        geo_count = len([f for f, _ in day_files if is_geo_file(f)])
        print(f"  {date}: {len(day_files)} (FDI {fdi_count}, GEO {geo_count})")
    return grouped

def pick_daytime_files_for_fusion(dir_path, lat_c, lon_c, fusion_days=FUSION_DAYS, elev_min=DAY_ELEV_MIN, process_all_day_files=False, max_files_per_day=None):
    """
    选择文件进行融合处理
    
    Args:
        dir_path: 数据目录路径
        lat_c: 中心点纬度
        lon_c: 中心点经度
        fusion_days: 融合天数
        elev_min: 太阳高度角最小值
        process_all_day_files: 是否处理指定日期的所有文件（而不仅仅是每天选一个）
        max_files_per_day: 测试模式：限制每天处理的最大文件数（None表示不限制）
    
    Returns:
        选中的文件列表
    """
    # 添加北京时间白天时间范围常量
    DAYTIME_START_HOUR = 8  # 北京时间8:00开始
    DAYTIME_END_HOUR = 18   # 北京时间18:00结束
    
    print(f"\n===== 文件选择开始 =====")
    print(f"处理模式: {'处理白天所有文件' if process_all_day_files else '每天选择一个最优文件'}")
    print(f"数据目录: {dir_path}")
    print(f"中心点: ({lat_c:.2f}, {lon_c:.2f})")
    print(f"融合天数: {fusion_days}")
    print(f"北京时间白天筛选范围: {DAYTIME_START_HOUR:02d}:00 - {DAYTIME_END_HOUR:02d}:00")
    if TARGET_DATE:
        print(f"目标日期筛选: {TARGET_DATE} (北京时间)")
    if TARGET_DATE and PROCESS_ALL_TARGET_DATE_FILES:
        print("  - 处理指定日期的所有文件（忽略白天筛选）")
    else:
        print("目标日期筛选: 无限制")
    
    if not (CHINA_LAT_MIN <= lat_c <= CHINA_LAT_MAX and CHINA_LON_MIN <= lon_c <= CHINA_LON_MAX):
        print(f"警告：中心点 ({lat_c:.2f}, {lon_c:.2f}) 不在中国范围")
    
    # 当设置了TARGET_DATE时，增加文件数量限制以确保能获取到指定日期的文件
    if TARGET_DATE:
        # 设置较大的值以确保能包含指定日期的文件
        scan_max_files = 1500  # 增大值以确保能找到目标日期的文件
        print(f"由于设置了目标日期，增加扫描文件数量限制到: {scan_max_files}")
    else:
        scan_max_files = 1500  # 默认限制，增加到1500以支持一次读取更多文件
    
    all_files = list_hdf_with_times(dir_path, max_files=scan_max_files)
    print(f"扫描到的最近文件数: {len(all_files)}")
    
    if not all_files:
        print(f"目录 {dir_path} 无有效HDF")
        return []
    
    # 过滤文件
    filtered_files = []
    target_date_obj = None
    
    # 如果设置了目标日期，解析为日期对象
    if TARGET_DATE is not None:
        try:
            target_date_obj = datetime.datetime.strptime(TARGET_DATE, '%Y-%m-%d').date()
            print(f"解析目标日期: {target_date_obj}")
        except Exception as e:
            print(f"警告：无法解析目标日期 {TARGET_DATE}: {e}")
    
    for fpath, t_utc in all_files:
        bjt = utc_to_bjt(t_utc)
        file_date_bjt = bjt.date()
        
        # 如果设置了目标日期，处理该日期及往前2天的文件（总共3天）
        if target_date_obj is not None:
            # 计算日期差
            delta_days = (target_date_obj - file_date_bjt).days
            # 保留目标日期及往前2天的文件
            if not (0 <= delta_days <= fusion_days):
                continue
        
        # 如果是处理目标日期的所有文件，直接添加（适用于目标日期范围内的文件）
        if target_date_obj is not None and PROCESS_ALL_TARGET_DATE_FILES:
            filtered_files.append((fpath, t_utc))
        # 否则只添加白天文件
        elif DAYTIME_START_HOUR <= bjt.hour < DAYTIME_END_HOUR:
            filtered_files.append((fpath, t_utc))
    
    # 重命名变量以保持代码一致性
    daytime_files = filtered_files
    
    print(f"北京时间白天文件数: {len(daytime_files)}")
    
    # 打印找到的文件信息
    print("\n白天文件列表:")
    for fpath, t_utc in daytime_files[:5]:  # 最多显示前5个文件
        bjt = utc_to_bjt(t_utc)
        fname = os.path.basename(fpath)
        elev = solar_elevation_noaa(lat_c, lon_c, t_utc)
        print(f"  - {fname} | UTC={t_utc.strftime('%Y-%m-%d %H:%M:%S')}, BJT={bjt.strftime('%Y-%m-%d %H:%M:%S')}, 太阳高度角={elev:.1f}°")
    if len(daytime_files) > 5:
        print(f"  ... 还有 {len(daytime_files) - 5} 个文件")
    
    grouped_files = group_files_by_day(daytime_files)
    sorted_dates = sorted(grouped_files.keys())
    print(f"\n按日期分组后的数据:")
    for date in sorted_dates:
        day_files = grouped_files[date]
        print(f"  - {date.strftime('%Y-%m-%d')}: {len(day_files)} 个文件")
    
    # 优先处理最新日期的一整天文件
    # 倒序遍历日期，从最新的开始
    target_dates = []
    days_collected = 0
    # 当TARGET_DATE为None时，最多处理2天；当指定TARGET_DATE时，保持原逻辑
    if TARGET_DATE is None:
        max_days_to_process = min(fusion_days, 2)  # 最多处理2天
    else:
        max_days_to_process = min(fusion_days, 3)  # 最多处理3天
    
    # 如果设置了目标日期，优先确保目标日期被包含在处理范围内
    if target_date_obj is not None:
        print(f"\n目标日期模式：处理 {TARGET_DATE} 及往前 {fusion_days} 天的数据")
        # 确保目标日期在sorted_dates中
        if target_date_obj in sorted_dates:
            # 收集目标日期及其往前的日期（总共fusion_days+1天）
            target_idx = sorted_dates.index(target_date_obj)
            # 计算需要包含的起始索引（往前fusion_days天，但不小于0）
            start_idx = max(0, target_idx - fusion_days)
            # 收集日期范围内的所有日期
            for date in sorted_dates[start_idx:target_idx+1]:
                day_files = grouped_files[date]
                fdi_files_count = len([f for f, _ in day_files if is_fdi_file(f)])
                
                if fdi_files_count >= 1:
                    target_dates.append(date)
                    days_collected += 1
                    print(f"选择日期 {date.strftime('%Y-%m-%d')} 进行处理（包含 {fdi_files_count} 个FDI文件）")
            
            # 如果目标日期没有足够的文件，尝试使用所有可用日期
            if not target_dates:
                print(f"警告：目标日期 {TARGET_DATE} 没有足够的FDI文件，尝试使用所有可用日期")
        else:
            print(f"警告：目标日期 {TARGET_DATE} 没有可用文件")
    
    # 如果没有设置目标日期，或者目标日期模式下没有找到足够的文件，则使用标准逻辑
    if not target_dates:
        if len(sorted_dates) < max_days_to_process:
            print(f"警告：可用天数 {len(sorted_dates)} < 需要 {max_days_to_process}")
        
        # 从最新的日期开始，优先选择白天文件数量较多的完整日期
        for date in sorted_dates[::-1]:  # 倒序遍历
            day_files = grouped_files[date]
            fdi_files_count = len([f for f, _ in day_files if is_fdi_file(f)])
            
            # 检查是否有足够的FDI文件（至少有一个）
            if fdi_files_count >= 1:
                target_dates.append(date)
                days_collected += 1
                print(f"选择日期 {date.strftime('%Y-%m-%d')} 进行处理（包含 {fdi_files_count} 个FDI文件）")
                
                # 如果已经收集了足够的天数，则停止
                if days_collected >= max_days_to_process:
                    break
        
        # 如果没有收集到足够的天数，使用原始的最近N天策略
        if days_collected < max_days_to_process and len(sorted_dates) >= max_days_to_process:
            print(f"\n未能从最新日期收集足够的有效数据，使用最近 {max_days_to_process} 天的策略")
            target_dates = sorted_dates[-max_days_to_process:]
    
    # 确保日期按升序排列（从旧到新）
    target_dates.sort()
    fusion_files = []
    
    # 记录用于融合的所有日期
    all_fusion_dates = target_dates.copy()
    
    # 设置输出日期
    if target_date_obj is not None:
        # 目标日期模式：优先输出目标日期
        if target_date_obj in target_dates:
            output_dates = [target_date_obj]
            print("\n融合数据使用日期:", ", ".join([date.strftime('%Y-%m-%d') for date in all_fusion_dates]))
            print("最终输出日期:", output_dates[0].strftime('%Y-%m-%d'))
            target_dates = output_dates
        elif target_dates:  # 如果目标日期没有文件但有其他日期，输出最新的
            output_dates = [target_dates[-1]]
            print("\n融合数据使用日期:", ", ".join([date.strftime('%Y-%m-%d') for date in all_fusion_dates]))
            print(f"目标日期 {TARGET_DATE} 无可用文件，最终输出最新日期:", output_dates[0].strftime('%Y-%m-%d'))
            target_dates = output_dates
    elif len(target_dates) > 1:
        # 标准模式：只输出最近一天
        output_dates = [target_dates[-1]]
        print("\n融合数据使用日期:", ", ".join([date.strftime('%Y-%m-%d') for date in all_fusion_dates]))
        print("最终输出日期:", output_dates[0].strftime('%Y-%m-%d'))
        target_dates = output_dates
    else:
        print("\n选择融合日期:", ", ".join([date.strftime('%Y-%m-%d') for date in target_dates]))
    print(f"筛选条件: {'处理白天所有文件' if process_all_day_files else f'太阳高度角 > {elev_min}°（仅用于优先）'}")

    for date in target_dates:
        if date not in grouped_files:
            print(f"{date}: 无文件")
            continue
        
        day_files = grouped_files[date]
        fdi_files = [(f, t) for f, t in day_files if is_fdi_file(f)]
        geo_files = [(f, t) for f, t in day_files if is_geo_file(f)]
        geo_paths = [f for f, _ in geo_files]
        
        print(f"\n处理 {date}：FDI {len(fdi_files)}，GEO {len(geo_files)}")

        if not fdi_files:
            day_str = date.strftime("%Y%m%d")
            fdi_files = [(f, t) for f, t in all_files if day_str in os.path.basename(f) and is_fdi_file(f)]
            print(f"  跨组检索FDI：{len(fdi_files)}")

        # 如果需要处理当天所有文件
        if process_all_day_files:
            day_file_count = 0
            for fpath, t_utc in fdi_files:
                # 测试模式：限制每天处理的文件数
                if max_files_per_day is not None and day_file_count >= max_files_per_day:
                    print(f"  测试模式：已达到每天最大文件数限制 ({max_files_per_day})，停止添加更多文件")
                    break
                
                elev = solar_elevation_noaa(lat_c, lon_c, t_utc)
                bjt = utc_to_bjt(t_utc)
                
                # 检查是否在北京时间白天范围内
                if DAYTIME_START_HOUR <= bjt.hour < DAYTIME_END_HOUR:
                    # 查找匹配的GEO文件
                    geo_file = None
                    base = os.path.basename(fpath)
                    # 策略1：时间片段匹配
                    m = re.search(r'NOM_(\d{12,14})_(\d{12,14})', base)
                    if m:
                        start_time_str = m.group(1)
                        g = next((gf for gf in geo_paths if start_time_str in os.path.basename(gf)), None)
                        if g: geo_file = g
                    # 策略2：前缀替换
                    if geo_file is None and '_FDI_' in base:
                        prefix = base.split('_NOM_')[0].replace('_FDI_', '_GEO_')
                        g = next((gf for gf in geo_paths if prefix in os.path.basename(gf)), None)
                        if g: geo_file = g
                    # 策略3：文件时间最邻近
                    if geo_file is None and geo_files:
                        fdi_time = os.path.getmtime(fpath)
                        best_g, best_dt = None, 1e18
                        for gf, _ in geo_files:
                            dt = abs(os.path.getmtime(gf) - fdi_time)
                            if dt < best_dt:
                                best_dt = dt; best_g = gf
                        if best_g: geo_file = best_g
                    
                    fusion_files.append((fpath, t_utc, elev, bjt, geo_file))
                    day_file_count += 1
                    print(f"  添加文件: {os.path.basename(fpath)} | BJT={bjt.strftime('%H:%M:%S')}, UTC={t_utc.strftime('%H:%M:%S')}, 太阳高度角={elev:.1f}°")
            
            print(f"  当天共添加 {day_file_count} 个白天文件")
        else:
            # 优先选择北京时间中午（11:00-13:00）的数据源，以提高真色彩输出的清晰度
            best = None
            max_score = -float('inf')
            best_geo_file = None

            # 定义中午时间范围（北京时间）
            NOON_HOUR_START = 11  # 中午开始时间
            NOON_HOUR_END = 13    # 中午结束时间
            NOON_SCORE_BONUS = 100  # 中午时间的分数加成

            for fpath, t_utc in fdi_files:
                elev = solar_elevation_noaa(lat_c, lon_c, t_utc)
                bjt = utc_to_bjt(t_utc)
                geo_file = None
                base = os.path.basename(fpath)
                # 策略1：时间片段匹配
                m = re.search(r'NOM_(\d{12,14})_(\d{12,14})', base)
                if m:
                    start_time_str = m.group(1)
                    g = next((gf for gf in geo_paths if start_time_str in os.path.basename(gf)), None)
                    if g: geo_file = g
                # 策略2：前缀替换
                if geo_file is None and '_FDI_' in base:
                    prefix = base.split('_NOM_')[0].replace('_FDI_', '_GEO_')
                    g = next((gf for gf in geo_paths if prefix in os.path.basename(gf)), None)
                    if g: geo_file = g
                # 策略3：文件时间最邻近
                if geo_file is None and geo_files:
                    fdi_time = os.path.getmtime(fpath)
                    best_g, best_dt = None, 1e18
                    for gf, _ in geo_files:
                        dt = abs(os.path.getmtime(gf) - fdi_time)
                        if dt < best_dt:
                            best_dt = dt; best_g = gf
                    if best_g: geo_file = best_g

                # 放宽为任意太阳角（用于保证至少有候选）
                temp_elev_min = -5.0  # 允许更低的太阳高度角
                if elev > temp_elev_min:
                    # 计算综合评分：太阳高度角 + 中午时间加成
                    score = elev
                    # 如果在中午时间范围内，增加分数加成
                    if NOON_HOUR_START <= bjt.hour < NOON_HOUR_END:
                        score += NOON_SCORE_BONUS
                        
                    # 如果是中午时段的文件，优先选择太阳高度角较高的
                    # 如果不是中午时段，仍选择太阳高度角最大的
                    if score > max_score:
                        max_score = score
                        best = (fpath, t_utc, elev, bjt, geo_file)
                        best_geo_file = geo_file

            if best:
                fusion_files.append(best)
                print(f"  选中: {os.path.basename(best[0])} | elev={best[2]:.1f}°, GEO={os.path.basename(best_geo_file) if best_geo_file else 'None'}")
            else:
                print("  当天无可用FDI文件")

    print(f"\n融合文件选择完成: {len(fusion_files)} 个")
    return fusion_files

# ================== 星下点经度 λD/投影参数 ==================
def parse_lambda_from_fname(fname: str) -> float:
    m = re.search(r'_(\d{4})([EW])_', os.path.basename(fname))
    if not m:
        return 105.0
    val = float(m.group(1)) / 10.0
    return val if m.group(2) == 'E' else -val

ea = 6378.137
eb = 6356.7523
h  = 42164.0

COFF = {"0500M": 10991.5, "1000M": 5495.5, "2000M": 2747.5, "4000M": 1373.5}
CFAC = {"0500M": 81865099, "1000M": 40932549, "2000M": 20466274, "4000M": 10233137}
LOFF, LFAC = COFF, CFAC
RES = "4000M"

def get_latitude_adjustment(lat):
    """根据纬度获取阈值调整值 - 连续平滑处理
    
    Args:
        lat: 纬度值或纬度网格 (numpy数组)
    """
    lat0, lat1 = LAT_SOFT["lat0"], LAT_SOFT["lat1"]
    k = SOFTSAT.get("k_lat", 6.0)
    # 增强高纬度地区的调整幅度，确保东三省地区有足够宽松的阈值
    return {
        "ndsi":  _softsat_map(lat, lat0, lat1, *LAT_SOFT["ndsi"],  k=k) * 1.2,  # 增强纬度对NDSI的调整
        "vis":   _softsat_map(lat, lat0, lat1, *LAT_SOFT["vis"],   k=k) * 1.2,  # 增强纬度对VIS的调整
        "btmax": _softsat_map(lat, lat0, lat1, *LAT_SOFT["btmax"], k=k) * 1.2,  # 增强纬度对BTmax的调整
        "swir":  _softsat_map(lat, lat0, lat1, *LAT_SOFT["swir"],  k=k) * 1.2,  # 增强纬度对SWIR的调整
        "btdabs": _softsat_map(lat, lat0, lat1, *LAT_SOFT["btdabs"], k=k) * 1.2,  # 增强纬度对BTDabs的调整
    }

def get_altitude_adjustment(alt):
    """
    alt: 标量或数组；NaN 位置返回 0 调整，避免 DEM 无效区传播条带
    """
    alt = np.asarray(alt, dtype=np.float32)
    out = {k: np.zeros_like(alt, dtype=np.float32) for k in ("ndsi", "vis", "btmax", "swir", "btdabs")}

    valid = np.isfinite(alt)
    if not np.any(valid):
        return out

    alt0, alt1 = ALT_SOFT["alt0"], ALT_SOFT["alt1"]
    k = SOFTSAT.get("k_alt", 6.0)

    out["ndsi"][valid]  = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["ndsi"],  k=k)
    out["vis"][valid]   = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["vis"],   k=k)
    out["btmax"][valid] = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["btmax"], k=k)
    out["swir"][valid]  = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["swir"],  k=k)
    out["btdabs"][valid] = _softsat_map(alt[valid], alt0, alt1, *ALT_SOFT["btdabs"], k=k)
    return out

def latlon2linecolumn(lat_deg, lon_deg, resolution="4000M", lambdaD=105.0):
    """地理坐标到FY4B卫星图像坐标的转换，优化了高纬度地区的计算精度"""
    λD = deg2rad(lambdaD)
    lat = deg2rad(lat_deg)
    lon = deg2rad(lon_deg)
    eb2_ea2 = (eb ** 2) / (ea ** 2)
    φe = np.arctan(eb2_ea2 * np.tan(lat))
    cosφe = np.cos(φe)
    re_ = eb / np.sqrt(1 - (1 - eb2_ea2) * (cosφe ** 2))
    λe_λD = lon - λD
    
    # 避免除零错误，优化数值稳定性
    if isinstance(λe_λD, np.ndarray):
        # 处理数组情况
        λe_λD = np.where(np.abs(λe_λD) > np.pi, np.sign(λe_λD) * 2 * np.pi - λe_λD, λe_λD)
    else:
        # 处理标量情况
        if abs(λe_λD) > np.pi:
            λe_λD = np.sign(λe_λD) * 2 * np.pi - λe_λD
    
    r1 = h - re_ * cosφe * np.cos(λe_λD)
    r2 = -re_ * cosφe * np.sin(λe_λD)
    r3 = re_ * np.sin(φe)
    rn = np.sqrt(r1 ** 2 + r2 ** 2 + r3 ** 2)
    
    # 处理r1接近零的情况，避免计算不稳定
    if isinstance(r1, np.ndarray):
        # 数组情况
        x = np.where(np.abs(r1) > 1e-10, rad2deg(np.arctan(-r2 / r1)), 
                    np.where(r2 > 0, -90.0, 90.0) * np.ones_like(r1))
    else:
        # 标量情况
        if abs(r1) > 1e-10:
            x = rad2deg(np.arctan(-r2 / r1))
        else:
            x = -90.0 if r2 > 0 else 90.0
    
    y = rad2deg(np.arcsin(np.clip(-r3 / rn, -1.0, 1.0)))
    
    col = COFF[resolution] + x * (2 ** -16) * CFAC[resolution]
    lin = LOFF[resolution] + y * (2 ** -16) * LFAC[resolution]
    
    return np.rint(lin).astype(np.int16), np.rint(col).astype(np.int16)

# ============== 读取与判别（单景处理） ==============
def process_single_file_to_masks(fpath, geo_file=None):
    """返回: rgb(float32 0-1), cloud(uint8 0/1), snow(uint8 0/1), ndsi(float), BT13(float), solar_elevation(array or None)"""
    global lat_grid, lon_grid, USE_PDD_FDD, HIGH_ALTITUDE_THRESHOLD
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"FDI文件不存在: {fpath}")

    # 获取文件中心时间并判断是否为冬季
    t_utc0 = center_time_utc_from_name(fpath)
    t_bjt0 = utc_to_bjt(t_utc0) if t_utc0 else None
    is_winter = (t_bjt0 is not None) and (t_bjt0.month in (11, 12, 1, 2, 3))
    
    # 加载温度数据（如果启用温度约束）
    tmax_c = None
    tmin_c = None
    pdd = None
    fdd = None
    if (USE_TEMPERATURE_CONSTRAINT or USE_PDD_FDD) and t_bjt0 is not None:
        # 获取文件日期
        file_date = t_bjt0.date()
        
        if USE_PDD_FDD:
            # 加载多日温度数据用于计算积温
            print(f"\n===== 加载多日温度数据 (日期: {file_date}, 窗口: {PDD_WINDOW}天) =====")
            tmax_stack, tmin_stack = load_multiday_temperature(file_date, lat_grid, lon_grid, PDD_WINDOW, unit='C')
            
            if tmax_stack is not None and tmin_stack is not None:
                print(f"  成功加载多日温度数据，形状: {tmax_stack.shape}")
                # 计算正积温和负积温
                pdd, fdd, _ = calculate_pdd_fdd(tmax_stack, tmin_stack)
                print(f"  成功计算积温数据，PDD形状: {pdd.shape}, FDD形状: {fdd.shape}")
                # 使用当天的温度数据
                tmax_c = tmax_stack[0]  # 第一天是当前日期
                tmin_c = tmin_stack[0]  # 第一天是当前日期
            else:
                print("  无法加载足够的多日温度数据")
                # 回退到加载当天温度数据
                USE_PDD_FDD = False
        
        if not USE_PDD_FDD and USE_TEMPERATURE_CONSTRAINT:
            # 加载最高温度数据
            if os.path.exists(TMAX_DATA_DIR):
                print(f"\n===== 加载最高温度数据 (日期: {file_date}) =====")
                tmax_array = load_temperature_for_date(file_date, lat_grid, lon_grid, TMAX_DATA_DIR, unit='C')
                if tmax_array is not None:
                    print(f"  成功加载最高温度数据，形状: {tmax_array.shape}")
                    tmax_c = tmax_array
                else:
                    print("  未找到最高温度数据")
            
            # 加载最低温度数据（如果有）
            if os.path.exists(TMIN_DATA_DIR):
                print(f"\n===== 加载最低温度数据 (日期: {file_date}) =====")
                tmin_array = load_temperature_for_date(file_date, lat_grid, lon_grid, TMIN_DATA_DIR, unit='C')
                if tmin_array is not None:
                    print(f"  成功加载最低温度数据，形状: {tmin_array.shape}")
                    tmin_c = tmin_array
                else:
                    print("  未找到最低温度数据")

    lambdaD = parse_lambda_from_fname(fpath)
    solar_elevation = None
    geo_data_status = "未使用"

    # ---- GEO 太阳天顶角（可用则读）
    if geo_file and os.path.exists(geo_file):
        try:
            with h5py.File(geo_file, 'r') as geo_h5f:
                if 'Navigation' in geo_h5f and 'NOMSunZenith' in geo_h5f['Navigation']:
                    solar_zenith = geo_h5f['Navigation']['NOMSunZenith'][:].astype(np.float32)
                    solar_zenith[solar_zenith == 65535] = np.nan
                    solar_elevation = 90.0 - solar_zenith
                    solar_elevation[np.isnan(solar_elevation)] = 0
                    solar_elevation = np.clip(solar_elevation, 0, 90)
                    # 重采样到当前网格
                    if solar_elevation.shape != lat_grid.shape:
                        solar_elevation = cv2.resize(solar_elevation, (lat_grid.shape[1], lat_grid.shape[0]), interpolation=cv2.INTER_LINEAR)
                    geo_data_status = "使用中"
                else:
                    geo_data_status = "缺失Navigation/NOMSunZenith"
        except Exception as e:
            print(f"  处理GEO失败: {e}")
            geo_data_status = f"处理错误: {e}"
    else:
        print(f"  未提供有效GEO: {geo_file}")

    # ---- ML 模型加载（局部函数，按需使用）
    def load_ml_model():
        model_path  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snow_ml_model.joblib')
        scaler_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snow_scaler.joblib')
        try:
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                model  = joblib.load(model_path)
                scaler = joblib.load(scaler_path)
                return model, scaler
            else:
                # 首次运行提示如何生成模型
                print("  提示: ML模型文件不存在 (snow_ml_model.joblib, snow_scaler.joblib)")
                print("  请使用以下方法之一获取模型:")
                print("  1. 复制现有模型文件到脚本目录")
                print("  2. 使用generate_snow_ml_model.py脚本训练模型")
                print("  3. 设置USE_ML_OPTIMIZATION = False禁用机器学习优化")
        except Exception as e:
            print(f"  加载ML模型失败: {e}")
        return None, None
    
    # 使用机器学习优化雪识别
    def optimize_snow_with_ml(snow_mask, ndsi, bt13, swir, vis, btd):
        if not USE_ML_OPTIMIZATION:
            return snow_mask
            
        model, scaler = load_ml_model()
        if model is None or scaler is None:
            print("  ML优化: 模型不可用，跳过优化")
            return snow_mask
        
        try:
            # 准备特征数据
            # 只对未被识别为雪的区域进行优化判断
            non_snow_mask = snow_mask == 0
            if np.sum(non_snow_mask) == 0:
                return snow_mask
            
            # 提取特征
            y_coords, x_coords = np.where(non_snow_mask)
            features = np.column_stack([
                ndsi[y_coords, x_coords],
                bt13[y_coords, x_coords],
                swir[y_coords, x_coords],
                vis[y_coords, x_coords],
                btd[y_coords, x_coords]
            ])
            
            # 标准化特征
            features_scaled = scaler.transform(features)
            
            # 预测
            snow_proba = model.predict_proba(features_scaled)[:, 1]  # 雪的概率
            
            # 应用预测结果
            ml_snow_mask = snow_proba > ML_THRESHOLD_ADJUST
            new_snow_count = np.sum(ml_snow_mask)
            
            if new_snow_count > 0:
                snow_mask_updated = snow_mask.copy()
                snow_mask_updated[y_coords[ml_snow_mask], x_coords[ml_snow_mask]] = 1
                print(f"  ML优化: 额外识别 {new_snow_count} 个雪像元")
                return snow_mask_updated
            
            return snow_mask
        except Exception as e:
            print(f"  ML优化失败: {e}")
            return snow_mask

    try:
        with h5py.File(fpath, 'r') as f:
            g_data  = f['Data']
            g_calib = f['Calibration']
            ch_need = {
                'NOMChannel01': None, 'NOMChannel02': None, 'NOMChannel03': None,
                'NOMChannel05': None, 'NOMChannel13': None, 'NOMChannel14': None
            }
            for ch in ch_need.keys():
                dn = g_data[ch][:]
                H, W = dn.shape
                li, cj = latlon2linecolumn(lat_grid, lon_grid, RES, lambdaD)
                li = np.clip(li, 0, H - 1); cj = np.clip(cj, 0, W - 1)
                ch_need[ch] = dn[li, cj].astype(np.int32)

            coef = g_calib['CALIBRATION_COEF(SCALE+OFFSET)'][:]
            # ---- 校正后的反射率（保持你的读取方式不变）---- 
            B  = ch_need['NOMChannel01'] * coef[0, 0] + coef[0, 1]  # 0.47 μm (蓝)
            R  = ch_need['NOMChannel02'] * coef[1, 0] + coef[1, 1]  # 0.65 μm (红)
            NIR  = ch_need['NOMChannel03'] * coef[2, 0] + coef[2, 1]  # 0.83 μm (近红外)
            SW = ch_need['NOMChannel05'] * coef[4, 0] + coef[4, 1]  # 1.6 μm (SWIR)
            
            # 对反射率进行裁剪和归一化
            BLUE = np.clip(B, 0.0, 1.0).astype(np.float32)
            RED  = np.clip(R, 0.0, 1.0).astype(np.float32)
            NIR  = np.clip(NIR, 0.0, 1.0).astype(np.float32)
            SWIR = np.clip(SW, 0.0, 1.0).astype(np.float32)
            
            # 合成绿 (≈0.55 μm)：比直接拿 RED 当 G 要靠谱得多
            Gsyn = 0.6 * BLUE + 0.4 * RED
            
            # 为了保持兼容性，重新定义G和Rv变量
            G = Gsyn
            Rv = NIR

            cal13 = g_calib['CALChannel13'][:]
            cal14 = g_calib['CALChannel14'][:]
            BT13  = cal13[ch_need['NOMChannel13']]
            BT14  = cal14[ch_need['NOMChannel14']]
            BTD   = BT13 - BT14
            BTabs = np.abs(BTD)
            
            # 先计算基本指数，用于云判别器
            ndvi   = (NIR  - RED ) / (NIR  + RED  + 1e-6)
            ndsci  = (NIR  - SWIR) / (NIR  + SWIR + 1e-6)          # 雪 vs 云 的强区分
            white  = (BLUE + Gsyn + RED) / 3.0                     # "白度"
            brsi   = (BLUE - RED ) / (BLUE + RED + 1e-6)           # 可见光蓝红坡度（雪略偏"蓝"）
            ndsi   = (Gsyn - SWIR) / (Gsyn + SWIR + 1e-6)          # NDSI
            ndsi   = np.clip(ndsi.astype(np.float32), -1.0, 1.0)
            
            # ======= 云判别器（热 + 分裂窗 + SWIR + 形态 + 雪特征）=======
            # —— 云型光谱（经验上：云常见 ndsci 低、SWIR 不低；雪常见 ndsci 高、SWIR 低）——
            cloud_like = (ndsci < 0.25) & (SWIR > 0.18) & (ndsi < 0.25)
            snow_like  = (ndsci > 0.30) & (SWIR < 0.22) & (ndsi > 0.18)

            cold_ice_cloud = (((BT13 < 258.0) | (BTD < -1.5)) & cloud_like)
            thick_cloud    = (((BT13 < 245.0) | (BTabs > 3.0)) & (ndsci < 0.20) & (SWIR > 0.18) & (ndsi < 0.20))
            warm_liq_cloud = (SWIR > 0.23) & (ndsi < 0.25) & (white > 0.45) & (BT13 < 285.0)
            thin_cloud     = (BTabs > 1.8) & (ndsci < 0.25) & (SWIR > 0.18) & (ndsi < 0.25) & (ndvi < 0.35)

            cloud_mask_new = (cold_ice_cloud | thick_cloud | warm_liq_cloud | thin_cloud).astype(np.uint8)

            # ====== 赎回：高纬森林覆雪容易被判成云（ndsi 偏低）======
            forest_ctx = (lat_grid >= 40.0) & (ndvi > 0.35)   # 粗略森林/植被背景
            snow_like_forest = forest_ctx & (ndsci > 0.22) & (SWIR < 0.30) & (BT13 < 282.0)

            # 原先只赎回 snow_like；这里把 snow_like_forest 也赎回
            cloud_mask_new = (cloud_mask_new & (~snow_like) & (~snow_like_forest)).astype(np.uint8)

            # 轻微闭运算，收口云边（避免边缘误判为雪）
            if SNOW_CONSISTENCY_SIZE > 1:
                ksz = max(1, SNOW_CONSISTENCY_SIZE - 2)
                kernel = np.ones((ksz, ksz), np.uint8)
                cloud_mask_new = cv2.morphologyEx(cloud_mask_new, cv2.MORPH_CLOSE, kernel)
        
        # 指数已在前面计算，这里不再重复
        
        # 覆盖原 cloud_mask：使用新云判别器
        cloud_mask = cloud_mask_new
        
        # ======= 真彩用于可视化（增强亮度和对比度）=======
        mask_over_red = (Gsyn > 1e-6) & ((RED / (Gsyn + 1e-6)) > 2.0)
        Rv_ = np.where(mask_over_red, RED * 0.4, RED)
        rgb = np.stack([Rv_, Gsyn, BLUE], axis=-1).astype(np.float32)
        
        # 改进的图像增强：先进行对比度拉伸
        # 计算95%和5%分位数作为拉伸范围
        p2, p98 = np.percentile(rgb, (2, 98))
        rgb = exposure.rescale_intensity(rgb, in_range=(p2, p98))
        
        # 对数变换增强暗部细节
        rgb = exposure.adjust_log(rgb, inv=True)
        
        # 降低gamma值，进一步提高亮度（gamma值越小，亮度越高）
        rgb = exposure.adjust_gamma(rgb, 0.6)
        
        # 最后进行裁剪
        rgb = np.clip(rgb, 0.0, 1.0)

        # 已在前面计算ndsi，这里不再重复计算

        # DEM 加载（用于海陆和高海拔）
        dem_data = None
        if HAS_RASTERIO and os.path.exists(dem_file):
            try:
                with rasterio.open(dem_file) as src:
                    min_lon, max_lon = float(np.min(lon_grid)), float(np.max(lon_grid))
                    min_lat, max_lat = float(np.min(lat_grid)), float(np.max(lat_grid))
                    dst_h, dst_w = lat_grid.shape
                    dem_data = np.zeros((dst_h, dst_w), dtype=np.float32)
                    dst_transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, dst_w, dst_h)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dem_data,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs='EPSG:4326',
                        resampling=Resampling.bilinear
                    )
                    dem_data[dem_data < 0] = np.nan
            except Exception as e:
                print(f"  DEM 读取/重投影失败: {e}")
        
        # 构造冬季高海拔掩码
        plateau_mask = None
        if (dem_data is not None) and is_winter:
            # 青藏冬季：alt>=2500 且 lat>=27
            plateau_mask = (dem_data >= 2500) & (lat_grid >= 27.0) & np.isfinite(dem_data)

        # ======== 雪判：灵敏度 + 自动回退 ========
        preset = SENS_PRESETS.get(SENSITIVITY, SENS_PRESETS['very_loose'])  # 默认使用最宽松档位
        thr = dict(preset)

        # 太阳高度角 -> 放宽 VIS（不要提高 NDSI）
        if solar_elevation is not None:
            vis_min_eff = np.full_like(G, thr['VIS'], dtype=np.float32)
            # 更宽松的太阳高度角适应性调整
            vis_min_eff[solar_elevation <= 10] = max(0.03, thr['VIS'] - 0.04)  # 极低太阳角更宽松
            vis_min_eff[(solar_elevation > 10) & (solar_elevation <= 20)] = max(0.04, thr['VIS'] - 0.03)
            vis_min_eff[(solar_elevation > 20) & (solar_elevation <= 30)] = max(0.05, thr['VIS'] - 0.02)
            
            # 夜间处理逻辑：当太阳高度角小于等于3度时，应用更宽松的雪判标准
            temp_night_mask = solar_elevation <= 3.0
            if np.any(temp_night_mask):
                print(f"  检测到夜间数据：太阳高度角 <= 3.0度的像元占比：{np.mean(temp_night_mask)*100:.2f}%")
                # 夜间特殊处理：为VIS阈值创建单独的夜间调整版本
                vis_min_eff_night = vis_min_eff.copy()
                # 夜间进一步降低VIS阈值要求
                vis_min_eff_night[temp_night_mask] = max(0.01, thr['VIS'] - 0.06)
                # 使用夜间专用的VIS阈值
                vis_min_eff = vis_min_eff_night
        else:
            vis_min_eff = thr['VIS']
            print("  未获取到太阳高度角数据，使用默认阈值")
            
        # 预计算纬度和海拔调整（与阈值无关，只计算一次）
        if dem_data is not None:
            # 获取每个位置的纬度调整
            lat_adjust = get_latitude_adjustment(lat_grid)
            # 获取每个位置的海拔调整
            alt_adjust = get_altitude_adjustment(dem_data)
            
            # 预先计算阈值调整量
            ndsi_adjust_total = lat_adjust['ndsi'] + alt_adjust['ndsi']
            vis_adjust_total = lat_adjust['vis'] + alt_adjust['vis']
            btmax_adjust_total = lat_adjust['btmax'] + alt_adjust['btmax']
            swir_adjust_total = lat_adjust['swir'] + alt_adjust['swir']
            btdabs_adjust_total = lat_adjust['btdabs'] + alt_adjust['btdabs']
        else:
            # 仅使用纬度调整
            lat_adjust = get_latitude_adjustment(lat_grid)
            ndsi_adjust_total = lat_adjust['ndsi']
            vis_adjust_total = lat_adjust['vis']
            btmax_adjust_total = lat_adjust['btmax']
            swir_adjust_total = lat_adjust['swir']
            btdabs_adjust_total = lat_adjust['btdabs']
        
        # 预计算夜间掩码（与阈值无关，只计算一次）
        night_mask = None
        if solar_elevation is not None:
            night_mask = solar_elevation <= 3.0
        
        # 定义雪掩膜阈值函数（使用预计算的调整量）
        def _snow_mask_by_thr(thr_local, tmin_c=None, tmax_c=None, pdd=None, fdd=None):
            # 创建动态阈值数组（初始化为基础阈值）
            ndsi_threshold = np.full_like(lat_grid, thr_local['NDSI'], dtype=np.float32)
            vis_threshold = np.full_like(lat_grid, thr_local['VIS'], dtype=np.float32)
            btmax_threshold = np.full_like(lat_grid, thr_local['BTmax'], dtype=np.float32)
            swir_threshold = np.full_like(lat_grid, thr_local['SWIR'], dtype=np.float32)
            btdabs_threshold = np.full_like(lat_grid, thr_local['BTDabs'], dtype=np.float32)
            
            # 应用预计算的调整量
            ndsi_threshold = ndsi_threshold + ndsi_adjust_total
            vis_threshold = vis_threshold + vis_adjust_total
            btmax_threshold = btmax_threshold + btmax_adjust_total
            swir_threshold = swir_threshold + swir_adjust_total
            btdabs_threshold = btdabs_threshold + btdabs_adjust_total
            
            # 夜间特殊处理：为太阳高度角<=3度的区域应用更宽松的阈值
            if night_mask is not None and np.any(night_mask):
                # 夜间降低NDSI阈值要求
                ndsi_threshold[night_mask] = ndsi_threshold[night_mask] - 0.08
                # 夜间提高BTmax阈值要求（允许更高的温度）
                btmax_threshold[night_mask] = btmax_threshold[night_mask] + 3.0
                # 夜间放宽SWIR阈值要求
                swir_threshold[night_mask] = swir_threshold[night_mask] + 0.06
            
            # ====== 低纬低海拔防误判闸门：限制 RELAX 把阈值放得过松 ======
            if dem_data is not None:
                fp_zone = (dem_data < 1200.0) & (lat_grid < 35.0) & (lon_grid > 102.0) & (lon_grid < 113.0)
            else:
                fp_zone = (lat_grid < 35.0) & (lon_grid > 102.0) & (lon_grid < 113.0)

            # 原代码的固定clip下限改成“随纬度变化”的下限
            high_lat = (lat_grid >= 40.0)
            
            ndsi_floor = np.where(high_lat, 0.05, 0.12).astype(np.float32)
            vis_floor  = np.where(high_lat, 0.005, 0.01).astype(np.float32)
            
            ndsi_threshold = np.clip(ndsi_threshold, ndsi_floor, 0.55)
            vis_threshold  = np.clip(vis_threshold,  vis_floor,  0.25)
            btmax_threshold = np.clip(btmax_threshold, 265.0, 288.0)
            swir_threshold  = np.clip(swir_threshold,  0.05, 0.40)
            btdabs_threshold = np.clip(btdabs_threshold, 0.5, 3.5)
            
            # 对低纬低海拔防误判闸门进行阈值限制
            if np.any(fp_zone):
                # 关键：低纬区不允许 SWIR/BTmax/BTDabs 被放到“云雾可通过”的范围
                # 增强湖北地区的防误判限制
                ndsi_threshold[fp_zone]   = np.maximum(ndsi_threshold[fp_zone], 0.35)  # 提高NDSI阈值要求
                swir_threshold[fp_zone]   = np.minimum(swir_threshold[fp_zone], 0.25)  # 降低SWIR阈值上限
                btmax_threshold[fp_zone]  = np.minimum(btmax_threshold[fp_zone], 277.0)  # 降低BTmax阈值上限
                btdabs_threshold[fp_zone] = np.minimum(btdabs_threshold[fp_zone], 1.5)  # 降低BTDabs阈值上限
                # 增加额外的VIS阈值限制
                vis_threshold[fp_zone]    = np.maximum(vis_threshold[fp_zone], 0.05)  # 提高VIS阈值下限
            
            # 冬季高海拔额外放宽（在梯度调整基础上再松一点）
            if plateau_mask is not None and np.any(plateau_mask):
                ndsi_threshold[plateau_mask] -= 0.05
                vis_threshold[plateau_mask] -= 0.01
                btmax_threshold[plateau_mask] += 2.0
                swir_threshold[plateau_mask] += 0.08
                btdabs_threshold[plateau_mask] += 0.60
            
            # 温度/分裂窗（随纬度和海拔动态调整）
            snow_temp_ok = (BT13 <= btmax_threshold) & (np.abs(BTD) <= btdabs_threshold)
            swir_snow_ok = (SWIR <= swir_threshold)

            # 可见光最低亮度阈值（随太阳高度角和地理位置放宽）
            # 低太阳角下使用更宽松的阈值
            if solar_elevation is not None:
                low_sun = solar_elevation <= 20.0
                vis_threshold_eff = np.where(low_sun, np.minimum(vis_threshold, vis_min_eff),
                                             np.maximum(vis_threshold, vis_min_eff))
            else:
                vis_threshold_eff = np.maximum(vis_threshold, vis_min_eff)
            vis_ok = (Gsyn > vis_threshold_eff)

            # NDSI 基线（随地理位置动态调整）
            ndsi_ok = (ndsi >= ndsi_threshold)

            # 一阶雪候选
            snow_raw_local = ndsi_ok & vis_ok & swir_snow_ok & snow_temp_ok

            # 允许“强雪证据”覆盖云掩膜（避免冷薄雪被云吃掉）
            strong_snow = (ndsi >= (ndsi_threshold + 0.10)) & (ndsci > 0.30) & (SWIR <= (swir_threshold + 0.03))
            snow_raw_local = snow_raw_local & ((cloud_mask_new == 0) | strong_snow)
            
            # 添加温度先验约束（如果有温度数据）
            if USE_TEMPERATURE_CONSTRAINT:
                if tmax_c is not None:
                    # 计算川西高原掩膜（用于特殊处理）
                    if SICHUAN_WEST_TMAX_EXEMPT:
                        sichuan_west_mask = (
                            (lon_grid >= SICHUAN_WEST_LON_MIN) & 
                            (lon_grid <= SICHUAN_WEST_LON_MAX) &
                            (lat_grid >= SICHUAN_WEST_LAT_MIN) & 
                            (lat_grid <= SICHUAN_WEST_LAT_MAX)
                        )
                        # 如果有DEM数据，进一步限制为高海拔区域
                        if dem_data is not None:
                            sichuan_west_mask = sichuan_west_mask & (dem_data >= SICHUAN_WEST_ALTITUDE_THRESHOLD)
                    else:
                        sichuan_west_mask = np.zeros_like(tmax_c, dtype=bool)
                    
                    # 温度太高（>5°C）的区域不可能有雪，直接排除
                    # 但川西高原使用更宽松的温度阈值（8°C）
                    too_warm_global = (tmax_c > 5.0)
                    too_warm_sichuan = (tmax_c > SICHUAN_WEST_TMAX_THRESHOLD) & sichuan_west_mask
                    too_warm = too_warm_global & ~too_warm_sichuan
                    
                    snow_raw_local[too_warm] = False
                    if np.any(too_warm):
                        print(f"  温度先验: 排除 {np.sum(too_warm)} 个过热像元")
                        if SICHUAN_WEST_TMAX_EXEMPT and np.any(too_warm_sichuan):
                            print(f"  川西高原豁免: 保留 {np.sum(too_warm_sichuan)} 个川西高温像元（因在高海拔区域）")
                    
                    if tmin_c is not None:
                        # 温度适中（-5°C ~ 5°C）的区域，需要更高的NDSI阈值
                        moderate_temp = (tmin_c > -5.0) & (tmax_c < 5.0) & (tmax_c is not None)
                        if np.any(moderate_temp):
                            # 对川西高原区域放宽温度适中区域的NDSI阈值要求
                            if SICHUAN_WEST_TMAX_EXEMPT and np.any(sichuan_west_mask):
                                # 川西高原区域的NDSI阈值放宽到0.35
                                ndsi_too_low = (ndsi[moderate_temp] < 0.4)
                                snow_raw_local[moderate_temp][ndsi_too_low] = False
                                
                                # 恢复川西高原区域的NDSI稍低像元
                                sichuan_moderate = moderate_temp & sichuan_west_mask
                                if np.any(sichuan_moderate):
                                    ndsi_sichuan_ok = (ndsi[sichuan_moderate] >= 0.35) & (ndsi[sichuan_moderate] < 0.4)
                                    snow_raw_local[sichuan_moderate][ndsi_sichuan_ok] = True
                                    if np.sum(ndsi_sichuan_ok) > 0:
                                        print(f"  川西高原豁免: 恢复 {np.sum(ndsi_sichuan_ok)} 个中温NDSI稍低像元")
                            else:
                                # 非川西高原区域，保持原阈值0.4
                                ndsi_too_low = (ndsi[moderate_temp] < 0.4)
                                snow_raw_local[moderate_temp][ndsi_too_low] = False
                                
                            if np.sum(ndsi_too_low) > 0:
                                print(f"  温度先验: 排除 {np.sum(ndsi_too_low)} 个NDSI不足的中温像元")
                
                # 添加基于积温的软先验否决机制（如果有积温数据）
                if USE_PDD_FDD and pdd is not None:
                    # 定义弱证据掩膜：雪证据较弱的区域
                    # 1. NDSI接近阈值
                    weak_ndsi = (ndsi >= ndsi_threshold) & (ndsi < ndsi_threshold + 0.1)
                    # 2. BT13接近阈值（温度较高）
                    weak_bt = (BT13 >= btmax_threshold - 2.0) & (BT13 <= btmax_threshold)
                    # 3. NDSI和SWIR都较弱
                    weak_swir = (SWIR >= swir_threshold - 0.05) & (SWIR <= swir_threshold)
                    # 综合弱证据掩膜
                    weak_evidence = weak_ndsi | weak_bt | (weak_ndsi & weak_swir)
                    
                    # 定义融化潜势高的区域：PDD较大（连续暖）
                    melt_potential_high = (pdd > 2.0)  # PDD>2°C·day表示有明显融化潜势
                    
                    # 对川西高原区域放宽融化潜势阈值
                    if SICHUAN_WEST_TMAX_EXEMPT and np.any(sichuan_west_mask):
                        # 川西高原的融化潜势阈值放宽到4.0
                        melt_potential_high = np.where(sichuan_west_mask, (pdd > 4.0), (pdd > 2.0))
                    
                    # 只对弱证据区域应用融化潜势否决
                    if np.any(weak_evidence & melt_potential_high):
                        vetoed_pixels = weak_evidence & melt_potential_high
                        snow_raw_local[vetoed_pixels] = False
                        print(f"  积温先验: 排除 {np.sum(vetoed_pixels)} 个弱证据+高融化潜势像元")
                    
                    # 对冷量积累大的区域（FDD较大），放宽雪判别条件
                    if fdd is not None:
                        # 川西高原的冷量积累阈值放宽到8.0
                        if SICHUAN_WEST_TMAX_EXEMPT and np.any(sichuan_west_mask):
                            cold_accumulation_high = np.where(sichuan_west_mask, (fdd > 8.0), (fdd > 10.0))
                        else:
                            cold_accumulation_high = (fdd > 10.0)  # FDD>10°C·day表示有明显冷量积累
                        
                        if np.any(cold_accumulation_high):
                            # 这些区域可以适当降低NDSI阈值
                            # 川西高原区域进一步放宽NDSI阈值
                            if SICHUAN_WEST_TMAX_EXEMPT and np.any(sichuan_west_mask):
                                # 非川西高原区域NDSI放宽0.05
                                ndsi_relaxed = (ndsi >= ndsi_threshold - 0.05) & (~snow_raw_local)
                                # 川西高原区域NDSI额外放宽0.03
                                sichuan_cold = cold_accumulation_high & sichuan_west_mask
                                if np.any(sichuan_cold):
                                    ndsi_sichuan_relaxed = (ndsi[sichuan_cold] >= ndsi_threshold[sichuan_cold] - 0.08) & (~snow_raw_local[sichuan_cold])
                                    snow_raw_local[sichuan_cold][ndsi_sichuan_relaxed] = True
                                    print(f"  川西高原豁免: 恢复 {np.sum(ndsi_sichuan_relaxed)} 个冷积累+NDSI低像元")
                            else:
                                ndsi_relaxed = (ndsi >= ndsi_threshold - 0.05) & (~snow_raw_local)
                            
                            snow_raw_local[ndsi_relaxed & cold_accumulation_high] = True
                            print(f"  积温先验: 恢复 {np.sum(ndsi_relaxed & cold_accumulation_high)} 个冷积累+NDSI稍低像元")

                # 二阶约束阈值：默认（低海拔/非冬季）严格，冬季高海拔放宽
                ndsci_thr = 0.38
                ndvi_max  = 0.25
                white_min = 0.25
                brsi_min  = -0.05

                if plateau_mask is not None:
                    # 冬季青藏/高海拔：薄雪、阴影、风尘雪更常见
                    ndsci_thr = np.where(plateau_mask, 0.22, ndsci_thr)
                    ndvi_max  = np.where(plateau_mask, 0.38, ndvi_max)
                    white_min = np.where(plateau_mask, 0.15, white_min)
                    brsi_min  = np.where(plateau_mask, -0.12, brsi_min)

                snow_raw_local = snow_raw_local & (ndsci > ndsci_thr) & (ndvi < ndvi_max)
                snow_raw_local = snow_raw_local & (white > white_min) & (brsi > brsi_min)
                
                # ====== 高纬森林覆雪候选通道（允许低 NDSI / 低白度 / 较高 NDVI）======
                forest_ctx = high_lat & (ndvi > 0.35)
                
                # VIS 更宽松：林冠覆雪反射率低
                vis_ok_forest = (Gsyn > np.minimum(vis_threshold_eff, 0.005))
                
                forest_snow = (
                    forest_ctx & 
                    vis_ok_forest & 
                    (ndsci > 0.22) & 
                    (SWIR <= (swir_threshold + 0.03)) & 
                    (BT13 <= (btmax_threshold + 2.0)) & 
                    (np.abs(BTD) <= (btdabs_threshold + 0.4)) & 
                    (ndsi >= (ndsi_threshold - 0.12))
                )
                
                # 同样遵循云掩膜逻辑（允许 strong_snow 赎回）
                forest_snow = forest_snow & ((cloud_mask_new == 0) | strong_snow)
                
                snow_raw_local = (snow_raw_local | forest_snow)


                # ====== DEM/纬度条件（避免把低纬低海拔高反射地物当雪）======
                if dem_data is not None:
                    # 改进的水体掩码：使用负值和接近0的值来识别水体
                    # 负值明确是海洋，接近0的值可能是湖泊或河流
                    water_mask = (dem_data < 0) | (dem_data < 10) & (dem_data >= 0)
                    land_mask = ~water_mask
                    snow_raw_local = snow_raw_local & land_mask
                    
                    # 极低海拔区域（如沙漠、平原）在低纬度地区仍然需要额外约束
                    # 但使用更平滑的过渡而不是硬阈值
                    low_lat_low_alt = (lat_grid < 25.0) & (dem_data < 500) & land_mask
                    if np.any(low_lat_low_alt):
                        # 对于低纬低海拔地区，增加NDSI阈值要求
                        ndsi_ok_strengthen = (ndsi[low_lat_low_alt] >= (ndsi_threshold[low_lat_low_alt] + 0.08))
                        snow_raw_local[low_lat_low_alt] = snow_raw_local[low_lat_low_alt] & ndsi_ok_strengthen
                
                # 高海拔区域的额外宽松处理（保留但与梯度调整结合）
                if dem_data is not None:
                    ha = (dem_data >= HIGH_ALTITUDE_THRESHOLD)
                    if np.any(ha):
                        # 在梯度调整的基础上进一步放宽高海拔区域（川西高原特殊优化）
                        # 大幅放宽阈值，让川西高原的雪更容易被识别
                        snow_raw_local[ha] = (ndsi[ha] >= (ndsi_threshold[ha] - 0.15)) & \
                                            (Gsyn[ha] > max(0.005, np.min(vis_threshold)) - 0.08) & \
                                            (SWIR[ha] <= (swir_threshold[ha] + 0.20)) & \
                                            (BT13[ha] <= (btmax_threshold[ha] + 6.0)) & \
                                            (np.abs(BTD[ha]) <= (btdabs_threshold[ha] + 0.5))
                
                # 川西高原特殊处理：进一步放宽阈值，提高雪识别敏感度
                if dem_data is not None:
                    # 定义川西高原区域
                    sichuan_west_mask = (lon_grid >= SICHUAN_WEST_LON_MIN) & \
                                     (lon_grid <= SICHUAN_WEST_LON_MAX) & \
                                     (lat_grid >= SICHUAN_WEST_LAT_MIN) & \
                                     (lat_grid <= SICHUAN_WEST_LAT_MAX) & \
                                     (dem_data >= SICHUAN_WEST_ALTITUDE_THRESHOLD)
                    
                    if np.any(sichuan_west_mask):
                        # 对川西高原区域进一步放宽雪识别阈值
                        # 比普通高海拔区域更加宽松，专门优化川西高原雪识别
                        snow_raw_local[sichuan_west_mask] = (ndsi[sichuan_west_mask] >= (ndsi_threshold[sichuan_west_mask] - 0.25)) & \
                                                        (Gsyn[sichuan_west_mask] > max(0.005, np.min(vis_threshold)) - 0.12) & \
                                                        (SWIR[sichuan_west_mask] <= (swir_threshold[sichuan_west_mask] + 0.30)) & \
                                                        (BT13[sichuan_west_mask] <= (btmax_threshold[sichuan_west_mask] + 8.0)) & \
                                                        (np.abs(BTD[sichuan_west_mask]) <= (btdabs_threshold[sichuan_west_mask] + 1.0))
                
                # 东三省地区特殊处理：高纬度低海拔区域，增强雪像元识别（平滑过渡）
                # 为纬度创建平滑权重：38°N-42°N之间从0过渡到1，52°N-56°N之间从1过渡到0
                lat_weight = _softsat_map(lat_grid, 38.0, 42.0, 0.0, 1.0, k=6.0) * _softsat_map(lat_grid, 52.0, 56.0, 1.0, 0.0, k=6.0)
                
                # 为经度创建平滑权重：118°E-122°E之间从0过渡到1，133°E-137°E之间从1过渡到0
                lon_weight = _softsat_map(lon_grid, 118.0, 122.0, 0.0, 1.0, k=6.0) * _softsat_map(lon_grid, 133.0, 137.0, 1.0, 0.0, k=6.0)
                
                # 综合地理权重
                geo_weight = lat_weight * lon_weight
                
                # 为海拔创建平滑权重：800m-1200m之间从1过渡到0
                alt_weight = np.ones_like(geo_weight, dtype=np.float32)
                if dem_data is not None:
                    alt_weight = _softsat_map(dem_data, 800.0, 1200.0, 1.0, 0.0, k=6.0)
                
                # 最终综合权重
                northeast_weight = geo_weight * alt_weight
                
                # 只处理权重>0的区域
                if np.any(northeast_weight > 0.0):
                    # 动态计算宽松阈值调整量，根据权重从0到最大调整量平滑过渡
                    ndsi_relax = northeast_weight * (-0.05)
                    vis_relax = northeast_weight * (-0.02)
                    swir_relax = northeast_weight * (0.05)
                    
                    # 为BTmax和BTDabs创建平滑的宽松调整量
                    btmax_relax = northeast_weight * (2.0)
                    btdabs_relax = northeast_weight * (0.2)
                    
                    # 应用平滑的宽松条件到所有像元
                    relaxed_condition = (
                        (ndsi >= (ndsi_threshold + ndsi_relax)) & 
                        (Gsyn > (vis_threshold + vis_relax)) & 
                        (SWIR <= (swir_threshold + swir_relax)) & 
                        (BT13 <= (btmax_threshold + btmax_relax)) & 
                        (np.abs(BTD) <= (btdabs_threshold + btdabs_relax))
                    )
                    
                    # 将满足宽松条件的像元添加到雪像元结果中
                    snow_raw_local = snow_raw_local | relaxed_condition
                
                # ====== 中部地区和东部沿海地区严格判别逻辑 ======
                # 中部地区：经度100°E-120°E，纬度20°N-38°N（扩大范围，确保覆盖所有中部区域）
                # 创建中部地区的平滑权重：经度98°E-102°E之间从0过渡到1，118°E-122°E之间从1过渡到0
                central_lon_weight = _softsat_map(lon_grid, 98.0, 102.0, 0.0, 1.0, k=6.0) * _softsat_map(lon_grid, 118.0, 122.0, 1.0, 0.0, k=6.0)
                # 纬度18°N-22°N之间从0过渡到1，36°N-40°N之间从1过渡到0
                central_lat_weight = _softsat_map(lat_grid, 18.0, 22.0, 0.0, 1.0, k=6.0) * _softsat_map(lat_grid, 36.0, 40.0, 1.0, 0.0, k=6.0)
                # 综合中部地区权重
                central_weight = central_lon_weight * central_lat_weight
                
                # 川西地区（95°E-105°E, 25°N-35°N）不应用严格条件，保留真实积雪
                sichuan_west_region = (lon_grid >= 95.0) & (lon_grid <= 105.0) & (lat_grid >= 25.0) & (lat_grid <= 35.0)
                
                # 川东地区（105°E-110°E, 25°N-35°N）直接删除积雪识别结果
                sichuan_east_region = (lon_grid >= 105.0) & (lon_grid <= 110.0) & (lat_grid >= 25.0) & (lat_grid <= 35.0)
                
                # 东南部地区（105°E-120°E, 20°N-30°N）直接删除积雪识别结果
                southeast_region = (lon_grid >= 105.0) & (lon_grid <= 120.0) & (lat_grid >= 20.0) & (lat_grid <= 30.0)
                
                # 东部沿海地区：经度115°E-130°E，纬度18°N-37°N（扩大范围）
                # 创建东部沿海地区的平滑权重：经度113°E-117°E之间从0过渡到1，128°E-132°E之间从1过渡到0
                coastal_lon_weight = _softsat_map(lon_grid, 113.0, 117.0, 0.0, 1.0, k=6.0) * _softsat_map(lon_grid, 128.0, 132.0, 1.0, 0.0, k=6.0)
                # 纬度16°N-20°N之间从0过渡到1，35°N-39°N之间从1过渡到0
                coastal_lat_weight = _softsat_map(lat_grid, 16.0, 20.0, 0.0, 1.0, k=6.0) * _softsat_map(lat_grid, 35.0, 39.0, 1.0, 0.0, k=6.0)
                # 综合东部沿海地区权重
                coastal_weight = coastal_lon_weight * coastal_lat_weight
                
                # 合并两个区域的权重
                strict_region_weight = central_weight + coastal_weight
                # 确保权重在0-1范围内
                strict_region_weight = np.clip(strict_region_weight, 0.0, 1.0)
                
                # 对严格区域应用更严格的阈值
                if np.any(strict_region_weight > 0.0):
                    # 动态计算严格阈值调整量，根据权重从0到最大调整量平滑过渡
                    # 进一步提高阈值严格程度以减少误判
                    ndsi_strict = strict_region_weight * (0.15)  # NDSI阈值提高更多
                    vis_strict = strict_region_weight * (0.10)   # VIS阈值提高更多
                    swir_strict = strict_region_weight * (-0.10)  # SWIR阈值降低更多
                    btmax_strict = strict_region_weight * (-4.0)  # BTmax阈值降低更多
                    btdabs_strict = strict_region_weight * (-0.6)  # BTDabs阈值降低更多
                    
                    # 应用严格条件到严格区域内的像元
                    strict_condition = (
                        (ndsi >= (ndsi_threshold + ndsi_strict)) & 
                        (Gsyn > (vis_threshold + vis_strict)) & 
                        (SWIR <= (swir_threshold + swir_strict)) & 
                        (BT13 <= (btmax_threshold + btmax_strict)) & 
                        (np.abs(BTD) <= (btdabs_threshold + btdabs_strict))
                    )
                    
                    # 只保留同时满足严格条件的像元
                    snow_raw_local = snow_raw_local & (~((strict_region_weight > 0.0) & (~strict_condition)))
                    
                    # 直接删除川东地区和东南部地区的积雪识别结果
                snow_raw_local = snow_raw_local & (~sichuan_east_region) & (~southeast_region)
                
                # 保留川西地区的积雪，不应用额外的严格条件
                snow_raw_local[sichuan_west_region] = snow_raw_local[sichuan_west_region]  # 保持川西地区的原始识别结果
            
            # 一致性滤波（小一点的核，保留更多细节）
                if SNOW_CONSISTENCY_SIZE > 1:
                    kernel = np.ones((SNOW_CONSISTENCY_SIZE, SNOW_CONSISTENCY_SIZE), np.uint8)
                    snow_consistency = cv2.morphologyEx(snow_raw_local.astype(np.uint8), cv2.MORPH_OPEN, kernel)
                    # 保留一些独立的雪像元，提高稀疏雪识别率
                    snow_consistency = np.logical_or(snow_consistency, snow_raw_local & (ndsi > thr_local['NDSI'] + 0.1))
                    return snow_consistency.astype(np.uint8)
                return snow_raw_local.astype(np.uint8)

        # 执行迭代放宽
        snow_mask = _snow_mask_by_thr(thr, tmin_c=tmin_c, tmax_c=tmax_c, pdd=pdd, fdd=fdd)
        snow_count = np.sum(snow_mask)
        snow_pct = snow_count / (snow_mask.size + 1e-6)
        print(f"  初始雪像元: {snow_count}, {snow_pct*100:.2f}%")

        relax_round = 0
        while relax_round < MAX_RELAX_ROUNDS and snow_count < MIN_SNOW_PIX and snow_pct < MIN_SNOW_PCT:
            relax_round += 1
            print(f"  回退轮次 {relax_round}/{MAX_RELAX_ROUNDS}:")
            # 放宽所有阈值
            for k in thr:
                if k in RELAX_DELTA:
                    old_val = thr[k]
                    thr[k] = old_val + RELAX_DELTA[k]
                    print(f"    {k}: {old_val:.4f} → {thr[k]:.4f}")
            
            # 特殊调整：更低的NDSI阈值限制
            if thr['NDSI'] < 0.15:
                thr['NDSI'] = 0.15
                print(f"    限制NDSI最小值: {thr['NDSI']:.4f}")
            
            # 重新计算雪掩膜
            snow_mask = _snow_mask_by_thr(thr, tmin_c=tmin_c, tmax_c=tmax_c, pdd=pdd, fdd=fdd)
            snow_count = np.sum(snow_mask)
            snow_pct = snow_count / (snow_mask.size + 1e-6)
            print(f"    新雪像元: {snow_count}, {snow_pct*100:.2f}%")

        # 云判（简化，主要用于辅助）
        # 川西高原使用更宽松的云检测条件
        if SICHUAN_WEST_CLOUD_EXEMPT:
            # 计算川西高原掩膜
            sichuan_west_mask = (
                (lon_grid >= SICHUAN_WEST_LON_MIN) & 
                (lon_grid <= SICHUAN_WEST_LON_MAX) &
                (lat_grid >= SICHUAN_WEST_LAT_MIN) & 
                (lat_grid <= SICHUAN_WEST_LAT_MAX)
            )
            # 如果有DEM数据，进一步限制为高海拔区域
            if dem_data is not None:
                sichuan_west_mask = sichuan_west_mask & (dem_data >= SICHUAN_WEST_ALTITUDE_THRESHOLD)
            
            # 川西高原使用宽松的云检测阈值
            cloud_global = ((B < 0.05) & (G < 0.05) & (Rv < 0.05))
            cloud_sichuan = (
                (B < SICHUAN_WEST_CLOUD_B_THRESHOLD) & 
                (G < SICHUAN_WEST_CLOUD_G_THRESHOLD) & 
                (Rv < SICHUAN_WEST_CLOUD_RV_THRESHOLD)
            ) & sichuan_west_mask
            cloud_mask = (cloud_global & ~sichuan_west_mask) | cloud_sichuan
            cloud_mask = cloud_mask.astype(np.uint8)
        else:
            cloud_mask = ((B < 0.05) & (G < 0.05) & (Rv < 0.05)).astype(np.uint8)

        # 应用机器学习优化
        original_snow_count = snow_count
        snow_mask = optimize_snow_with_ml(snow_mask, ndsi, BT13, SWIR, Gsyn, BTD)
        snow_count = np.sum(snow_mask)
        snow_pct = snow_count / (snow_mask.size + 1e-6)
        
        print(f"  最终雪像元: {snow_count}, {snow_pct*100:.2f}%")
        if snow_count > original_snow_count:
            print(f"  ML优化后额外识别: {snow_count - original_snow_count} 个雪像元")
        print(f"  GEO状态: {geo_data_status}")
        return rgb, cloud_mask, snow_mask, ndsi, BT13, solar_elevation, SWIR
    except Exception as e:
        print(f"处理文件失败 {fpath}: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None, None

# ============== 边界绘制 ==============
def draw_sc_border_on_rgb(rgb_u8, gdf, color=BORDER_COLOR, thickness=BORDER_THICK):
    """绘制软边界而非硬边界，使用渐变效果"""
    if HAS_GPD and gdf is not None:
        try:
            from shapely.geometry import mapping
            # 创建一个临时的边界掩码
            h, w = rgb_u8.shape[:2]
            border_mask = np.zeros((h, w), dtype=np.float32)
            
            for geom in gdf.geometry:
                if geom.is_empty:
                    continue
                coords = list(geom.exterior.coords)
                for i in range(len(coords) - 1):
                    lon1, lat1 = coords[i]
                    lon2, lat2 = coords[i+1]
                    # 坐标转行列
                    y1, x1 = latlon2linecolumn(lat1, lon1)
                    y2, x2 = latlon2linecolumn(lat2, lon2)
                    # 检查是否在图像范围内
                    if 0 <= y1 < h and 0 <= x1 < w and 0 <= y2 < h and 0 <= x2 < w:
                        # 在边界掩码上绘制线条
                        cv2.line(border_mask, (x1, y1), (x2, y2), 1.0, thickness * 3)  # 更宽的线条用于渐变
            
            # 创建渐变效果：使用高斯模糊使边界变柔和
            if np.any(border_mask > 0):
                # 对边界掩码应用高斯模糊
                blurred_border = cv2.GaussianBlur(border_mask, (15, 15), 0)
                # 归一化到0-1范围
                blurred_border = cv2.normalize(blurred_border, None, 0, 1, cv2.NORM_MINMAX)
                
                # 将渐变边界应用到原始图像
                # 创建彩色边界数组
                color_array = np.array(color, dtype=np.float32) / 255.0
                border_color = np.zeros_like(rgb_u8, dtype=np.float32)
                for i in range(3):
                    border_color[:,:,i] = color_array[i]
                
                # 将RGB转换为float32进行混合
                rgb_float = rgb_u8.astype(np.float32) / 255.0
                # 混合原始图像和边界颜色，基于模糊后的边界掩码
                for i in range(3):
                    rgb_float[:,:,i] = rgb_float[:,:,i] * (1 - blurred_border) + border_color[:,:,i] * blurred_border
                
                # 转换回uint8
                rgb_u8 = (rgb_float * 255).astype(np.uint8)
        except Exception as e:
            print(f"绘制边界失败: {e}")
    return rgb_u8

# ============== 多日融合 ==============
def _utm_crs_from_lonlat(lon, lat):
    """
    根据经纬度计算UTM投影带
    """
    zone = int((lon + 180) / 6) + 1
    hemisphere = 'north' if lat >= 0 else 'south'
    crs_str = f"EPSG:326{zone:02d}" if hemisphere == 'north' else f"EPSG:327{zone:02d}"
    return CRS(crs_str)

def fast_water_mask_from_shp(lat_grid, lon_grid, shp_path, buffer_km=3.0, simplify_m=60.0, margin_deg=0.10, all_touched=False):
    """
    使用高效栅格化方法从shp文件生成水体掩膜
    """
    import time
    import geopandas as gpd
    from shapely.geometry import box
    from rasterio.features import geometry_mask
    
    rows, cols = lat_grid.shape
    mask = np.zeros((rows, cols), dtype=np.uint8)
    
    try:
        # 读取shp文件
        gdf = gpd.read_file(shp_path)
        if gdf.crs is None:
            gdf = gdf.set_crs('EPSG:4326')
        
        # 计算数据范围
        min_lon, max_lon = float(np.min(lon_grid)), float(np.max(lon_grid))
        min_lat, max_lat = float(np.min(lat_grid)), float(np.max(lat_grid))
        
        # 创建AOI并筛选数据
        aoi = box(min_lon - margin_deg, min_lat - margin_deg, max_lon + margin_deg, max_lat + margin_deg)
        aoi_gdf = gpd.GeoDataFrame(geometry=[aoi], crs='EPSG:4326')
        
        # 筛选相交的要素
        gdf = gdf[gdf.intersects(aoi)]
        if len(gdf) == 0:
            return mask
        
        # 转换到UTM投影进行缓冲区计算
        center_lon, center_lat = (min_lon + max_lon) / 2, (min_lat + max_lat) / 2
        utm_crs = _utm_crs_from_lonlat(center_lon, center_lat)
        gdf_utm = gdf.to_crs(utm_crs)
        
        # 应用缓冲区
        buffer_m = buffer_km * 1000
        if buffer_m > 0:
            gdf_utm['geometry'] = gdf_utm.geometry.buffer(buffer_m)
        
        # 简化几何形状以提高性能
        if simplify_m > 0:
            gdf_utm['geometry'] = gdf_utm.geometry.simplify(simplify_m)
        
        # 合并几何
        merged_geom = unary_union(gdf_utm.geometry)
        
        # 转换回WGS84
        merged_gdf = gpd.GeoDataFrame(geometry=[merged_geom], crs=utm_crs)
        merged_gdf = merged_gdf.to_crs('EPSG:4326')
        
        # 创建转换
        transform = Affine.translation(min_lon, max_lat) * Affine.scale(
            (max_lon - min_lon) / cols,
            (min_lat - max_lat) / rows
        )
        
        # 生成几何掩码
        if not merged_gdf.empty:
            mask = geometry_mask(
                [merged_gdf.geometry.iloc[0]],
                out_shape=(rows, cols),
                transform=transform,
                invert=True,
                all_touched=all_touched
            )
            mask = mask.astype(np.uint8)
    
    except Exception as e:
        print(f"  高效栅格化生成水体掩膜失败: {e}")
    
    return mask

def create_ocean_mask(lat_grid, lon_grid, buffer_km=3, use_preprocessed=True):
    """
    创建海洋掩膜（1=海洋，0=陆地）
    - 优先加载预生成的海洋掩膜TIFF文件（服务器路径：/mnt/data/sdc/sfsnftp/Snow_mask/Shp/oceanChina.tif）
    - 如果栅格文件不存在或尺寸不匹配，则使用DEM负值法作为备选
    
    参数:
        lat_grid: 纬度网格数组
        lon_grid: 经度网格数组
        buffer_km: 海洋边界缓冲距离（公里）- 此参数保留但不再使用（栅格掩膜已内置）
        use_preprocessed: 是否优先使用预生成的栅格掩膜
    
    返回:
        ocean_mask: 海洋掩膜数组（1=海洋，0=陆地）
    """
    print(f"\n===== 创建海洋掩膜（使用栅格掩膜文件）=====")
    rows, cols = lat_grid.shape
    ocean_mask = np.zeros((rows, cols), dtype=np.uint8)
    start_time = datetime.datetime.now()
    
    # 服务器上的栅格海洋掩膜路径
    raster_ocean_mask_path = "/mnt/data/sdc/sfsnftp/Snow_mask/Shp/oceanChina.tif"
    
    # 优先使用栅格掩膜文件
    if use_preprocessed and os.path.exists(raster_ocean_mask_path):
        try:
            print(f"  [方法1] 加载栅格海洋掩膜: {raster_ocean_mask_path}")
            load_start = time.time()
            
            import rasterio
            with rasterio.open(raster_ocean_mask_path) as src:
                # 读取掩膜数据
                pre_mask = src.read(1)
                
                # 如果尺寸匹配，直接使用
                if pre_mask.shape == (rows, cols):
                    ocean_mask = (pre_mask > 0).astype(np.uint8)
                    print(f"  ✓ 栅格掩膜加载成功")
                    print(f"  ✓ 海洋像元数: {np.sum(ocean_mask):,}")
                    load_time = time.time() - load_start
                    print(f"  ✓ 加载耗时: {load_time:.3f}秒")
                    print(f"  海洋掩膜创建完成，总耗时: {(datetime.datetime.now() - start_time).total_seconds():.2f}秒")
                    return ocean_mask
                else:
                    print(f"  ✗ 栅格掩膜尺寸不匹配: 期望 {cols}x{rows}, 实际 {pre_mask.shape[1]}x{pre_mask.shape[0]}")
        except Exception as e:
            print(f"  ✗ 加载栅格掩膜失败: {e}")
            print("  将使用DEM方法作为备选...")
    else:
        if not use_preprocessed:
            print("  [提示] 已禁用预生成栅格掩膜，将使用DEM方法")
        else:
            print(f"  [提示] 栅格掩膜文件不存在: {raster_ocean_mask_path}")
            print("  将使用DEM方法作为备选...")
    
    # 备选方法：基于DEM的海洋识别
    dem_ocean = np.zeros((rows, cols), dtype=np.uint8)
    if os.path.exists(dem_file):
        try:
            print("  [方法2] 基于DEM进行海洋识别...")
            dem_start_time = time.time()
            
            import rasterio
            from rasterio.warp import reproject, Resampling
            
            with rasterio.open(dem_file) as src:
                min_lon, max_lon = float(np.min(lon_grid)), float(np.max(lon_grid))
                min_lat, max_lat = float(np.min(lat_grid)), float(np.max(lat_grid))
                dst_transform = rasterio.transform.from_bounds(min_lon, min_lat, max_lon, max_lat, cols, rows)
                dem_data = np.zeros((rows, cols), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dem_data,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs='EPSG:4326',
                    resampling=Resampling.bilinear
                )
                # DEM负值=海洋
                dem_ocean[np.isfinite(dem_data) & (dem_data < -1.0)] = 1
                print(f"  DEM识别海洋像元数: {np.sum(dem_ocean):,}")
                print(f"  DEM处理耗时: {time.time() - dem_start_time:.2f}秒")
            
            ocean_mask = dem_ocean
            
        except Exception as e:
            print(f"  ✗ DEM海洋识别失败: {e}")
            ocean_mask = np.zeros((rows, cols), dtype=np.uint8)
    else:
        print("  [提示] DEM文件不存在，无法使用DEM方法识别海洋")
    
    print(f"  海洋掩膜创建完成，总耗时: {(datetime.datetime.now() - start_time).total_seconds():.2f}秒")
    return ocean_mask

def apply_water_mask_to_array(data, transform, crs, water_shapefile, buffer_distance=5000):
    """
    用水体矢量直接生成像元掩膜（geometry_mask），将水体及其缓冲区像元置零。
    不再使用 MemoryFile + rasterio.mask.mask，避免 bbox 直边"阴影"。
    """
    if not HAS_GPD or not HAS_RASTERIO:
        print("警告: 缺少必要的库，无法应用水体掩膜")
        return data
    if not os.path.exists(water_shapefile):
        print(f"警告: 中国水体矢量文件不存在: {water_shapefile}")
        return data
    
    print(f"开始应用水体掩膜，使用文件: {water_shapefile}")

    try:
        import geopandas as gpd
        from shapely.geometry import box
        from rasterio.features import geometry_mask

        processed = data.copy()

        # 1) 读取中国水体矢量数据
        print(f"  读取水体矢量文件...")
        water_gdf = gpd.read_file(water_shapefile)
        print(f"  成功读取 {len(water_gdf)} 个水体要素")
        if water_gdf.crs is None:
            print("  提示: 水体数据无 CRS，假定 EPSG:4326")
            water_gdf = water_gdf.set_crs("EPSG:4326", allow_override=True)
        else:
            print(f"  水体数据坐标系: {water_gdf.crs}")

        # 2) 计算影像范围并筛选相交的水体要素
        print("  计算影像范围并筛选相交的水体要素...")
        height, width = processed.shape
        left, top = transform * (0, 0)            # 左上坐标
        right, bottom = transform * (width, height)  # 右下坐标
        # 规范化坐标（确保top > bottom）
        minx, maxx = min(left, right), max(left, right)
        miny, maxy = min(bottom, top), max(bottom, top)
        print(f"  影像范围: 经度 [{minx:.2f}, {maxx:.2f}], 纬度 [{miny:.2f}, {maxy:.2f}]")
        
        # 创建影像范围AOI
        aoi = gpd.GeoDataFrame(geometry=[box(minx, miny, maxx, maxy)], crs=crs)
        print(f"  AOI坐标系: {aoi.crs}")

        # 坐标转换以匹配水体数据
        if aoi.crs != water_gdf.crs:
            print(f"  转换AOI坐标系从 {aoi.crs} 到 {water_gdf.crs}")
            aoi = aoi.to_crs(water_gdf.crs)
        
        # 空间筛选相交的水体要素
        water_gdf = water_gdf[water_gdf.intersects(aoi.loc[0, 'geometry'])]
        print(f"  筛选后保留 {len(water_gdf)} 个相交的水体要素")

        if len(water_gdf) == 0:
            print("  无与影像相交的水体要素；跳过海洋掩膜")
            return processed

        # 3) 应用缓冲区处理
        print(f"  应用 {buffer_distance} 米缓冲区...")
        # 转换到Web Mercator (EPSG:3857)进行米单位的缓冲区计算
        water_3857 = water_gdf.to_crs("EPSG:3857")
        if buffer_distance and buffer_distance > 0:
            water_3857['geometry'] = water_3857.geometry.buffer(buffer_distance)
        # 转换回原始坐标系
        water_buf = water_3857.to_crs(crs)

        # 4) 生成水体掩膜
        print("  生成水体掩膜...")
        # 过滤空几何
        shapes = [geom for geom in water_buf.geometry if geom and not geom.is_empty]
        if len(shapes) == 0:
            print("  缓冲后无有效水体几何；跳过海洋掩膜")
            return processed

        water_mask = geometry_mask(
            [mapping(geom) for geom in shapes],
            transform=transform,
            invert=True,                # True → 几何覆盖处为 True
            out_shape=processed.shape,
            all_touched=False
        )

        # 5) 置零水体像元
        snow_before = int((processed > 0).sum())
        processed[water_mask] = 0
        snow_after = int((processed > 0).sum())
        removed = snow_before - snow_after
        if snow_before > 0:
            print(f"  水体掩膜完成：移除 {removed} 个像元（{removed*100.0/snow_before:.2f}%）")
        else:
            print("  水体掩膜完成：原本无雪像元")

        return processed

    except Exception as e:
        import traceback
        print(f"  应用海洋掩膜时出错: {e}")
        print(f"  详细错误信息:\n{traceback.format_exc()}")
        print(f"  使用的水体矢量文件: {water_shapefile}")
        return data  # 出错时返回原始数据


def visualize_time_consistency(out_dir, time_consistency, rgb_final, snow_mask_final):
    """可视化时间一致性分布
    
    参数:
        out_dir: 输出目录
        time_consistency: 时间一致性矩阵 (0-1)
        rgb_final: 真彩色图像
        snow_mask_final: 最终雪掩膜
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        
        # 设置matplotlib支持中文显示
        plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号
        
        # 创建时间一致性热力图
        plt.figure(figsize=(12, 10))
        
        # 使用蓝白色彩映射，白色表示高时间一致性
        colors = [(0.8, 0.8, 1), (0, 0, 1)]  # 浅蓝到深蓝
        cmap = LinearSegmentedColormap.from_list('time_consistency_cmap', colors, N=256)
        
        plt.subplot(2, 2, 1)
        plt.imshow(time_consistency, cmap=cmap, vmin=0, vmax=1)
        plt.colorbar(label='时间一致性')
        plt.title('雪识别时间一致性分布')
        plt.axis('off')
        
        # 原始真彩色图像
        plt.subplot(2, 2, 2)
        rgb_u8 = (rgb_final * 255).astype(np.uint8)
        plt.imshow(rgb_u8)
        plt.title('真彩色图像')
        plt.axis('off')
        
        # 雪掩膜叠加
        plt.subplot(2, 2, 3)
        snow_mask_overlay = rgb_u8.copy()
        snow_mask_expanded = np.expand_dims(snow_mask_final, axis=2)
        snow_mask_overlay = np.where(snow_mask_expanded > 0, 
                                     np.minimum(snow_mask_overlay + [0, 100, 0], 255), 
                                     snow_mask_overlay)
        plt.imshow(snow_mask_overlay)
        plt.title('雪识别结果')
        plt.axis('off')
        
        # 时间一致性阈值分割
        plt.subplot(2, 2, 4)
        threshold_overlay = np.zeros_like(rgb_u8)
        threshold_overlay[time_consistency >= MULTI_DAY_THRESHOLD] = [0, 255, 0]  # 绿色: 核心雪区
        threshold_overlay[(time_consistency >= SOFT_SNOW_THRESHOLD) & (time_consistency < MULTI_DAY_THRESHOLD)] = [255, 255, 0]  # 黄色: 边界雪区
        plt.imshow(threshold_overlay)
        plt.title('时间一致性阈值分割\n(绿色: 核心雪区, 黄色: 边界雪区)')
        plt.axis('off')
        
        plt.tight_layout()
        plt.close()
    except Exception as e:
        print(f"  时间一致性可视化失败: {e}")

# 声明全局变量用于存储中间结果
weighted_vote_global = None

def fuse_multiday_data(fusion_files, fusion_mode=FUSION_MODE):
    if not fusion_files:
        return None, None, None, None

    print(f"\n开始多日融合: {len(fusion_files)} 日, 模式={fusion_mode}")
    rgb_list = []
    snow_mask_list = []
    ndsi_list = []
    bt13_list = []
    swir_list = []  # 添加SWIR列表，用于正确的ML特征计算
    weight_list = []
    
    # 初始化一个标志，表示是否已经创建了经纬度网格
    lat_grid_created = False
    lat_grid = None

    for idx, (fpath, t_utc, elev_deg, t_bjt, geo_file) in enumerate(fusion_files):
        print(f"\n处理第 {idx+1}/{len(fusion_files)} 个文件:")
        print(f"  路径: {fpath}")
        print(f"  时间: UTC={t_utc}, BJT={t_bjt}")
        print(f"  太阳高度角: {elev_deg}°")
        
        # 计算权重（基于太阳高度角，更宽松的权重计算）
        weight = 1.0
        if elev_deg is not None:
            # 更平缓的权重曲线，允许更低太阳高度角的数据有一定权重
            if elev_deg < 0:
                weight = 0.3  # 给负角度数据一个基础权重
            elif elev_deg < 10:
                weight = 0.5 + elev_deg * 0.05  # 10度时达到0.5
            elif elev_deg < 30:
                weight = 0.5 + (elev_deg - 10) * 0.025  # 30度时达到0.75
            else:
                weight = 0.75 + (elev_deg - 30) * 0.0083  # 60度时达到1.0
        print(f"  权重: {weight:.2f}")
        
        rgb, cloud_mask, snow_mask, ndsi, bt13, solar_elevation, swir = process_single_file_to_masks(fpath, geo_file)
        
        if rgb is None:
            print(f"  ⚠️ 文件处理失败，跳过")
            continue
        
        rgb_list.append(rgb)
        snow_mask_list.append(snow_mask)
        ndsi_list.append(ndsi)
        bt13_list.append(bt13)
        weight_list.append(weight)
        swir_list.append(swir)  # 使用process_single_file_to_masks返回的实际SWIR数据
        
        # 如果还没有创建经纬度网格，在处理第一个文件后创建它
        if not lat_grid_created and snow_mask is not None:
            # 获取雪掩膜的尺寸
            h, w = snow_mask.shape
            
            # 创建经纬度网格（基于全局的经纬度范围和步长）
            # 从lat_min到lat_max，步长为step_deg
            lats = np.linspace(lat_max, lat_min, h)
            
            # 从lon_min到lon_max，步长为step_deg
            lons = np.linspace(lon_min, lon_max, w)
            
            # 创建网格
            lon_grid, lat_grid = np.meshgrid(lons, lats)
            lat_grid_created = True
            print(f"  经纬度网格已创建: 高度={h}, 宽度={w}")

    if not snow_mask_list:
        return None, None, None, None
    
    # 归一化权重
    total_weight = sum(weight_list)
    if total_weight > 0:
        weight_list = [w / total_weight for w in weight_list]
    else:
        weight_list = [1.0 / len(weight_list)] * len(weight_list)
    
    print(f"\n执行融合: {fusion_mode}")
    
    # RGB 融合（加权平均）
    rgb_final = np.zeros_like(rgb_list[0])
    for rgb, w in zip(rgb_list, weight_list):
        rgb_final += rgb * w
    rgb_final = np.clip(rgb_final, 0.0, 1.0)
    
    # 雪掩膜融合
    if fusion_mode == "and":
        snow_mask_final = np.ones_like(snow_mask_list[0], dtype=np.uint8)
        for mask in snow_mask_list:
            snow_mask_final = snow_mask_final & mask
    elif fusion_mode == "or":
        snow_mask_final = np.zeros_like(snow_mask_list[0], dtype=np.uint8)
        for mask in snow_mask_list:
            snow_mask_final = snow_mask_final | mask
    elif fusion_mode == "max":
        # 取最大值融合
        snow_mask_final = np.zeros_like(snow_mask_list[0], dtype=np.uint8)
        for mask in snow_mask_list:
            snow_mask_final = np.maximum(snow_mask_final, mask)
    else:  # majority
        # 加权多数投票
        weighted_vote = np.zeros_like(snow_mask_list[0], dtype=np.float32)
        for mask, w in zip(snow_mask_list, weight_list):
            weighted_vote += mask * w
        # 更宽松的多数阈值：只要加权和>0.3就认为是雪
        snow_mask_final = (weighted_vote > 0.3).astype(np.uint8)
    
    # NDSI、BT13 和 SWIR 加权平均
    ndsi_final = np.zeros_like(ndsi_list[0], dtype=np.float32)
    bt13_final = np.zeros_like(bt13_list[0], dtype=np.float32)
    swir_final = np.zeros_like(ndsi_list[0], dtype=np.float32)
    for ndsi, bt13, swir, w in zip(ndsi_list, bt13_list, swir_list, weight_list):
        ndsi_final += ndsi * w
        bt13_final += bt13 * w
        swir_final += swir * w
    
    # 纬度梯度调整已在前面的阈值计算中通过get_latitude_adjustment函数完成
    # 使用连续平滑的纬度处理代替硬编码的高纬度区域处理，避免产生明显断层
    pass
    
    # 多日鉴定优化 - 基于时间一致性的雪检测
    if USE_MULTI_DAY_VERIFICATION and len(snow_mask_list) > 1:
        # 计算每个像元在多少天中被识别为雪（加权）
        daily_presence = np.zeros_like(snow_mask_final, dtype=np.float32)
        for mask, w in zip(snow_mask_list, weight_list):
            daily_presence += mask * w
        
        # 计算原始加权投票分数（归一化到0-1）
        weighted_vote_score = daily_presence / sum(weight_list)
        
        # 定义时间一致性指标
        time_consistency = weighted_vote_score
        
        # 根据NDSI值进一步优化 - 高NDSI值的像元更容易被确认为雪
        # 纬度自适应的NDSI质量映射：让高纬接受更低NDSI
        high_lat = (lat_grid >= 40.0)
        ndsi_q0 = np.where(high_lat, 0.05, 0.20).astype(np.float32)
        ndsi_q1 = np.where(high_lat, 0.30, 0.50).astype(np.float32)
        ndsi_quality = np.clip((ndsi_final - ndsi_q0) / (ndsi_q1 - ndsi_q0 + 1e-6), 0, 1)
        
        # 结合时间一致性和NDSI质量进行综合判断
        combined_score = (1 - TIME_CONSISTENCY_WEIGHT) * ndsi_quality + TIME_CONSISTENCY_WEIGHT * time_consistency
        
        # 只识别核心雪区，不包含边界雪区
        # 纬度自适应的阈值场：低纬更严格、高纬更宽松
        core_thr_map = np.where(lat_grid < 35.0, 0.22,
                        np.where(lat_grid >= 42.0, 0.08, MULTI_DAY_THRESHOLD)).astype(np.float32)
        
        core_snow = time_consistency >= core_thr_map
        
        # 更新最终雪掩膜 - 只保留核心雪区
        new_snow_mask = core_snow.astype(np.uint8)
        
        # 统计变化
        original_snow_count = np.sum(snow_mask_final)
        new_snow_count = np.sum(new_snow_mask)
        added_snow_count = np.sum((new_snow_mask == 1) & (snow_mask_final == 0))
        removed_snow_count = np.sum((new_snow_mask == 0) & (snow_mask_final == 1))
        
        # 应用优化结果
        snow_mask_final = new_snow_mask
        
        # 删除了北京地区特殊处理，所有地区使用统一的雪判定标准
        
        print(f"  多日鉴定优化结果：")
        print(f"    原始雪像元: {original_snow_count}")
        print(f"    优化后雪像元: {np.sum(snow_mask_final)}")
        print(f"    新增雪像元: {added_snow_count}")
        print(f"    移除雪像元: {removed_snow_count}")
        print(f"    时间一致性阈值: {MULTI_DAY_THRESHOLD}")
        print(f"    软雪边界阈值: {SOFT_SNOW_THRESHOLD}")
        
        # 保存时间一致性可视化
        visualize_time_consistency(out_dir, time_consistency, rgb_final, snow_mask_final)
    
    # 保存原始投票结果，用于分析
    global weighted_vote_global
    weighted_vote_global = daily_presence if 'daily_presence' in locals() else None
    
    # 融合后应用机器学习优化
    if USE_ML_OPTIMIZATION:
        try:
            # 加载ML模型（全局函数版本）
            def load_ml_model_global():
                model_path  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snow_ml_model.joblib')
                scaler_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snow_scaler.joblib')
                try:
                    if os.path.exists(model_path) and os.path.exists(scaler_path):
                        model  = joblib.load(model_path)
                        scaler = joblib.load(scaler_path)
                        return model, scaler
                except Exception as e:
                    print(f"  融合ML模型加载失败: {e}")
                return None, None
            
            model, scaler = load_ml_model_global()
            if model is not None and scaler is not None:
                # 准备特征数据
                non_snow_mask = snow_mask_final == 0
                if np.sum(non_snow_mask) > 0:
                    y_coords, x_coords = np.where(non_snow_mask)
                    
                    # 对于融合结果，使用加权平均特征
                    swir_final = np.zeros_like(ndsi_final)
                    vis_final = np.zeros_like(ndsi_final)
                    btd_final = np.zeros_like(ndsi_final)
                    
                    # 收集所有文件的VIS和BTD数据
                    vis_final = np.zeros_like(ndsi_final)
                    for rgb, w in zip(rgb_list, weight_list):
                        vis_final += rgb[..., 1] * w   # 假设G通道是VIS
                    # SWIR数据已在前面计算加权平均
                    
                    # 准备特征
                    features = np.column_stack([
                        ndsi_final[y_coords, x_coords],
                        bt13_final[y_coords, x_coords],
                        swir_final[y_coords, x_coords],  # 使用正确的SWIR加权平均
                        vis_final[y_coords, x_coords],
                        (bt13_final - bt13_final.mean())[y_coords, x_coords]  # 简化的BTD近似
                    ])
                    
                    # 预测
                    features_scaled = scaler.transform(features)
                    snow_proba = model.predict_proba(features_scaled)[:, 1]
                    
                    # 应用结果
                    fusion_ml_threshold = ML_THRESHOLD_ADJUST + 0.05  # 融合结果使用稍高阈值
                    ml_snow_mask = snow_proba > fusion_ml_threshold
                    new_snow_count = np.sum(ml_snow_mask)
                    
                    if new_snow_count > 0:
                        snow_mask_final[y_coords[ml_snow_mask], x_coords[ml_snow_mask]] = 1
                        print(f"  融合后ML优化: 额外识别 {new_snow_count} 个雪像元")
        except Exception as e:
            print(f"  融合后ML优化失败: {e}")
    
    snow_count = np.sum(snow_mask_final)
    snow_pct = snow_count / (snow_mask_final.size + 1e-6)
    print(f"\n融合结果: 雪像元 {snow_count}, {snow_pct*100:.2f}%")
    
    return rgb_final, snow_mask_final, ndsi_final, bt13_final



# ================== 主流程 ==================

# 规则网格初始化
rows = int(math.ceil((lat_max - lat_min) / step_deg))
cols = int(math.ceil((lon_max - lon_min) / step_deg))
lat_vals = np.linspace(lat_max, lat_min, rows)  # 北->南
lon_vals = np.linspace(lon_min, lon_max, cols)
lat_grid, lon_grid = np.meshgrid(lat_vals, lon_vals, indexing='ij')
print(f'网格: {rows} x {cols} | 范围: [{lat_min},{lat_max}]×[{lon_min},{lon_max}]')

# 计算中心点
lat_c = 0.5 * (lat_min + lat_max)
lon_c = 0.5 * (lon_min + lon_max)
fusion_files = []

# 处理模式开关：控制是否处理所有白天文件还是每天只选一个最优文件
# 设置为True确保每天所有满足太阳高度角条件的白天文件都被处理
PROCESS_ALL_DAY_FILES = True  # True: 处理所有白天文件, False: 每天只选一个最优文件

# 测试模式：限制每天处理的文件数（用于快速测试）
# 注意：此变量现在仅在命令行参数中使用，不在模块级别定义
# TEST_MAX_FILES_PER_DAY = None  # None表示不限制，设置为整数如2表示每天只处理2个文件

# 数据准备
if os.path.isdir(data_path):
        print(f"处理模式: {'每天处理所有白天文件' if PROCESS_ALL_DAY_FILES else '每天只选一个最优文件'}")
        # 测试模式：max_files_per_day 将在 main 块中通过 args.test 设置
        # 这里暂时传入 None，在 main 块中会更新全局变量
        fusion_files = pick_daytime_files_for_fusion(data_path, lat_c, lon_c, FUSION_DAYS, DAY_ELEV_MIN, process_all_day_files=PROCESS_ALL_DAY_FILES, max_files_per_day=None)
        if not fusion_files:
            print("未找到可用于融合的白天FDI文件"); sys.exit(0)
        
        # 获取最后一天的北京时间日期用于输出文件名
        if fusion_files:
            # 找到最大的北京时间日期
            latest_bjt = max([file_info[3] for file_info in fusion_files if file_info[3] is not None])
            bjt_date_str = latest_bjt.strftime('%Y%m%d')
            print(f"\n使用北京时间日期 {bjt_date_str} 作为输出文件名基础")
else:
    t_utc = center_time_utc_from_name(data_path)
    if t_utc is not None:
        elev_deg = solar_elevation_noaa(lat_c, lon_c, t_utc)
        t_bjt = utc_to_bjt(t_utc)
        geo_file = find_matching_geo_file(data_path, os.path.dirname(data_path)) if os.path.isdir(os.path.dirname(data_path)) else None
        # 所有区域使用统一的中国区域参数
        rlat_min, rlat_max = CHINA_LAT_MIN, CHINA_LAT_MAX
        rlon_min, rlon_max = CHINA_LON_MIN, CHINA_LON_MAX
        region_name = "中国"
        in_region = (rlat_min <= lat_c <= rlat_max and rlon_min <= lon_c <= rlon_max)
        print(f'当前单文件: UTC={t_utc.strftime("%Y-%m-%d %H:%M:%S")}, BJT={t_bjt.strftime("%Y-%m-%d %H:%M:%S")}, elev={elev_deg:.1f}°, 区域={region_name if in_region else "非目标"}')
        if in_region and elev_deg <= DAY_ELEV_MIN:
            print(f"{region_name}低太阳角(≤{DAY_ELEV_MIN}°)，按策略跳过。"); sys.exit(0)
        if not in_region:
            print(f"非{region_name}范围，跳过。"); sys.exit(0)
        fusion_files = [(data_path, t_utc, elev_deg, t_bjt, geo_file)]
    else:
        print('警告：无法从文件名解析UTC时间'); fusion_files = [(data_path, None, None, None, None)]

# 验证GEO
print("\n===== 验证GEO =====")
valid_geo = False
for idx, fi in enumerate(fusion_files):
    if len(fi) >= 5 and fi[4]:
        gf = fi[4]
        print(f"验证GEO {idx+1}/{len(fusion_files)}: {os.path.basename(gf)}")
        try:
            with h5py.File(gf, 'r') as f:
                if 'Navigation' in f and 'NOMSunZenith' in f['Navigation']:
                    ds = f['Navigation']['NOMSunZenith']
                    _ = ds[0:2, 0:2]
                    print("✅ GEO包含 Navigation/NOMSunZenith")
                    valid_geo = True
                    break
                else:
                    print("❌ 缺少 Navigation/NOMSunZenith")
        except Exception as e:
            print(f"GEO访问失败: {e}")
if not valid_geo:
     print("提示: GEO 验证未通过，将继续尝试。")

# 执行融合
print("\n开始融合 ...")
rgb_final, snow_mask_final, ndsi_final, bt13_final = fuse_multiday_data(fusion_files, FUSION_MODE)
if rgb_final is None:
    print("融合失败"); sys.exit(0)

# 处理后记录
picked_files = [fp for fp, _, _, _, _ in fusion_files]
t_utc_ref = fusion_files[0][1] if fusion_files and fusion_files[0][1] else None
t_bjt_ref = fusion_files[0][3] if fusion_files and fusion_files[0][3] else None

# 确定输出文件名中的日期部分
date_part = ""
# 尝试从fusion_files中找到最大的北京时间日期
try:
    latest_bjt = max([file_info[3] for file_info in fusion_files if file_info[3] is not None])
    date_part = latest_bjt.strftime('%Y%m%d')
except (ValueError, TypeError):
    # 如果找不到有效的北京时间，则使用当前时间
    date_part = datetime.datetime.now().strftime('%Y%m%d')

suffix = f"_{date_part}_Fusion{len(fusion_files)}d_{FUSION_MODE}"

# 只保存栅格掩膜，不保存RGB真彩图像

# 应用水体掩膜
if USE_WATER_MASK and HAS_GPD and HAS_RASTERIO:
    if HAS_RASTERIO:
        from rasterio.transform import from_bounds
        transform = from_bounds(lon_min, lat_min, lon_max, lat_max, cols, rows)
        crs = 'EPSG:4326'  # WGS84坐标系
        # 应用水体掩膜到雪掩膜
        snow_mask_final = apply_water_mask_to_array(
            snow_mask_final,
            transform,
            crs,
            WATER_SHP_PATH,
            buffer_distance=WATER_BUFFER_DISTANCE
        )

# 应用海洋掩膜
if HAS_RASTERIO:
    try:
        print("\n===== 应用海洋掩膜 =====")
        # 确保lat_grid和lon_grid已经定义
        if lat_grid is None or lon_grid is None:
            # 如果没有定义，重新生成
            lats = np.linspace(lat_max, lat_min, rows)
            lons = np.linspace(lon_min, lon_max, cols)
            lat_grid, lon_grid = np.meshgrid(lats, lons, indexing='ij')
        
        # 创建海洋掩膜
        ocean_mask = create_ocean_mask(lat_grid, lon_grid, buffer_km=3)
        
        # 应用海洋掩膜到雪掩膜（将海洋区域的雪像元置零）
        snow_pixels_before = np.sum(snow_mask_final)
        snow_mask_final[ocean_mask == 1] = 0
        snow_pixels_after = np.sum(snow_mask_final)
        removed_pixels = snow_pixels_before - snow_pixels_after
        removed_pct = (removed_pixels / snow_pixels_before * 100) if snow_pixels_before > 0 else 0
        
        print(f"  应用海洋掩膜前雪像元数: {snow_pixels_before:,}")
        print(f"  应用海洋掩膜后雪像元数: {snow_pixels_after:,}")
        print(f"  海洋区域移除雪像元数: {removed_pixels:,} ({removed_pct:.2f}%)")
    except Exception as e:
        print(f"  应用海洋掩膜失败: {e}")
        import traceback
        traceback.print_exc()

# 保存雪掩膜
snow_mask = snow_mask_final
tif_snow = os.path.join(out_dir, f'Snow_{datetime_part}.tif')
tiff.imwrite(tif_snow, (snow_mask * 255).astype(np.uint8))
print('已保存:', tif_snow)


# 保存带坐标系的TIFF

def save_with_coordinates(file_path, data, transform, crs):
    try:
        with rasterio.open(
            file_path,
            'w',
            driver='GTiff',
            height=data.shape[0],
            width=data.shape[1],
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
            compress='lzw'
        ) as dst:
            dst.write(data, 1)
        print(f"✅ 已保存带坐标系的TIFF: {file_path}")
        return True
    except Exception as e:
        print(f"❌ 保存带坐标系的TIFF失败: {e}")
        return False

# 使用rasterio保存带坐标系的文件
if HAS_RASTERIO:
    from rasterio.transform import from_bounds
    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, cols, rows)
    crs = 'EPSG:4326'  # WGS84坐标系
    
    # 保存雪掩膜
    if not save_with_coordinates(tif_snow, (snow_mask * 255).astype(np.uint8), transform, crs):
        # 降级方案
        tiff.imwrite(tif_snow, (snow_mask * 255).astype(np.uint8))
else:
    # 不使用rasterio的保存方式
    pass

# 写入溯源信息
write_provenance(out_dir, utc_dt=t_utc_ref, bjt_dt=t_bjt_ref,
                 picked_files=picked_files, fusion_days=len(fusion_files), fusion_mode=FUSION_MODE)

print('融合处理完成。')

if __name__ == '__main__':
    # 添加命令行参数解析
    import argparse
    parser = argparse.ArgumentParser(description='FY4B Snow Detection')
    parser.add_argument('--once', action='store_true', help='只运行一次')
    parser.add_argument('--date', type=str, help='指定处理日期 (YYYY-MM-DD)')
    parser.add_argument('--gen-mask', action='store_true', help='生成预处理的海洋掩膜文件')
    parser.add_argument('--test', type=int, default=0, help='测试模式：限制每天处理的文件数 (例如: --test 2 表示每天只处理2个文件)')
    args = parser.parse_args()
    
    # 测试模式设置 - 更新全局变量
    TEST_MAX_FILES_PER_DAY = args.test if args.test > 0 else None
    if TEST_MAX_FILES_PER_DAY:
        print(f"🧪 测试模式已启用：每天最多处理 {TEST_MAX_FILES_PER_DAY} 个文件")
    
    # 处理 --gen-mask 参数：生成预处理的海洋掩膜
    if args.gen_mask:
        print("=" * 60)
        print("生成预处理的海洋掩膜文件")
        print("=" * 60)
        
        try:
            from rasterio.warp import reproject, Resampling
            from rasterio.transform import from_bounds
            from shapely.geometry import box
            from shapely.ops import unary_union
            from rasterio.features import geometry_mask
            from affine import Affine
        except ImportError as e:
            print(f"错误: 缺少必要的库 - {e}")
            sys.exit(1)
        
        # 计算网格
        rows = int(np.ceil((CHINA_LAT_MAX - CHINA_LAT_MIN) / STEP_DEG))
        cols = int(np.ceil((CHINA_LON_MAX - CHINA_LON_MIN) / STEP_DEG))
        lat_vals = np.linspace(CHINA_LAT_MAX, CHINA_LAT_MIN, rows)
        lon_vals = np.linspace(CHINA_LON_MIN, CHINA_LON_MAX, cols)
        lat_grid, lon_grid = np.meshgrid(lat_vals, lon_vals, indexing='ij')
        
        print(f"网格大小: {rows} x {cols}")
        
        # 创建空掩膜
        ocean_mask = np.zeros((rows, cols), dtype=np.uint8)
        
        # 方法1: 基于DEM的海洋识别
        if os.path.exists(dem_file):
            print(f"\n[1/2] 基于DEM识别海洋...")
            try:
                with rasterio.open(dem_file) as src:
                    transform = from_bounds(CHINA_LON_MIN, CHINA_LAT_MIN, 
                                           CHINA_LON_MAX, CHINA_LAT_MAX, cols, rows)
                    dem_data = np.zeros((rows, cols), dtype=np.float32)
                    reproject(
                        source=rasterio.band(src, 1),
                        destination=dem_data,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        dst_transform=transform,
                        dst_crs='EPSG:4326',
                        resampling=Resampling.bilinear
                    )
                    ocean_mask[np.isfinite(dem_data) & (dem_data < -1.0)] = 1
                    print(f"  DEM识别海洋像元: {np.sum(ocean_mask):,}")
            except Exception as e:
                print(f"  DEM处理失败: {e}")
        
        # 方法2: 基于矢量shp文件的海洋识别
        if HAS_GPD and os.path.exists(water_polygon_file):
            print(f"\n[2/2] 基于矢量文件识别海洋...")
            try:
                gdf = gpd.read_file(water_polygon_file)
                if gdf.crs is None:
                    gdf = gdf.set_crs('EPSG:4326')
                
                # 筛选中国区域内的水体
                aoi = box(CHINA_LON_MIN - 0.1, CHINA_LAT_MIN - 0.1,
                         CHINA_LON_MAX + 0.1, CHINA_LAT_MAX + 0.1)
                gdf = gdf[gdf.intersects(aoi)]
                print(f"  筛选到 {len(gdf)} 个水体要素")
                
                if len(gdf) > 0:
                    gdf['geometry'] = gdf.geometry.simplify(50)
                    merged_geom = unary_union(gdf.geometry)
                    
                    transform = Affine.translation(CHINA_LON_MIN, CHINA_LAT_MAX) * Affine.scale(
                        (CHINA_LON_MAX - CHINA_LON_MIN) / cols,
                        (CHINA_LAT_MIN - CHINA_LAT_MAX) / rows
                    )
                    
                    shp_mask = geometry_mask(
                        [merged_geom],
                        out_shape=(rows, cols),
                        transform=transform,
                        invert=True,
                        all_touched=False
                    ).astype(np.uint8)
                    
                    ocean_mask = np.logical_or(ocean_mask, shp_mask).astype(np.uint8)
                    print(f"  矢量识别海洋像元: {np.sum(shp_mask):,}")
            except Exception as e:
                print(f"  矢量处理失败: {e}")
        
        # 保存为TIFF
        output_file = os.path.join(data_path, 'ocean_mask_preprocessed.tif')
        print(f"\n保存海洋掩膜到: {output_file}")
        try:
            with rasterio.open(
                output_file,
                'w',
                driver='GTiff',
                height=rows,
                width=cols,
                count=1,
                dtype=np.uint8,
                crs='EPSG:4326',
                transform=from_bounds(CHINA_LON_MIN, CHINA_LAT_MIN, 
                                     CHINA_LON_MAX, CHINA_LAT_MAX, cols, rows)
            ) as dst:
                dst.write(ocean_mask, 1)
            
            print(f"✅ 成功保存! 海洋像元总数: {np.sum(ocean_mask):,}")
            print(f"文件大小: {os.path.getsize(output_file) / 1024:.1f} KB")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
            sys.exit(1)
        
        sys.exit(0)
    
    # 正常处理逻辑
    if '--once' not in sys.argv:
        print("启动定时任务调度器...")
        if not HAS_SCHEDULE:
            print("未检测到 schedule 包，请先安装依赖：pip install schedule")
            sys.exit(1)
        
        def _run_once_subprocess():
            try:
                cmd = [sys.executable, os.path.abspath(__file__), "--once"]
                print(f"调度器触发：开始运行一次处理 → {cmd}")
                subprocess.run(cmd, check=True)
                print("本次处理完成")
            except subprocess.CalledProcessError as e:
                print(f"处理失败，返回码: {e.returncode}")
            except Exception as e:
                print(f"处理触发异常: {e}")
        
        schedule.every().day.at("04:00").do(_run_once_subprocess)
        print("定时任务已设置：")
        print("  - 每天 04:00 执行积雪提取任务")
        print("\n按 Ctrl+C 停止调度器\n")
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(60)
        except KeyboardInterrupt:
            print("已停止调度器")
            sys.exit(0) 