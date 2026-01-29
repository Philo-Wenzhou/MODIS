import os
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.mask import mask
from shapely.geometry import mapping, Point

def clip_tiff_with_water_mask(input_dir, water_shapefile, output_dir, buffer_distance=5000):
    """
    使用水体矢量边界剪裁TIFF文件，将水体区域及向外延伸的缓冲区设为0
    
    参数:
        input_dir: 输入TIFF文件所在目录
        water_shapefile: 水体矢量边界文件路径
        output_dir: 输出处理后文件的目录
        buffer_distance: 水体向外扩展的缓冲区距离（米），默认为500米
    """
    # 确保输入目录存在
    if not os.path.exists(input_dir):
        print(f"错误: 输入目录 {input_dir} 不存在")
        return
    
    # 确保输出目录存在，如果不存在则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")
    
    # 读取水体矢量数据
    try:
        water_gdf = gpd.read_file(water_shapefile)
        print(f"成功读取水体矢量数据，共包含 {len(water_gdf)} 个水体多边形")
        
        # 确保数据有坐标系
        if water_gdf.crs is None:
            print("警告: 水体矢量数据没有坐标系信息，假设使用WGS84")
            water_gdf.crs = "EPSG:4326"
        
        # 检查坐标系是否为投影坐标系（米为单位）
        if water_gdf.crs.is_geographic:
            print(f"将地理坐标系 {water_gdf.crs} 转换为UTM坐标系以添加缓冲区...")
            # 获取数据中心点的经纬度
            centroid = water_gdf.geometry.unary_union.centroid
            # 根据中心点的经度确定UTM带号
            utm_zone = int((centroid.x + 180) / 6) + 1
            # 创建UTM坐标系EPSG代码
            utm_crs = f"EPSG:{32600 + utm_zone}" if centroid.y >= 0 else f"EPSG:{32700 + utm_zone}"
            # 转换到UTM坐标系
            water_gdf_utm = water_gdf.to_crs(utm_crs)
            print(f"转换到UTM坐标系: {utm_crs}")
            
            # 添加缓冲区
            water_gdf_utm['geometry'] = water_gdf_utm.buffer(buffer_distance)
            print(f"已添加 {buffer_distance} 米缓冲区")
            
            # 将数据转回原始坐标系
            water_gdf = water_gdf_utm.to_crs(water_gdf.crs)
        else:
            # 如果已经是投影坐标系，直接添加缓冲区
            print(f"数据已使用投影坐标系: {water_gdf.crs}")
            water_gdf['geometry'] = water_gdf.buffer(buffer_distance)
            print(f"已添加 {buffer_distance} 米缓冲区")
            
    except Exception as e:
        print(f"读取或处理水体矢量数据时出错: {e}")
        return
    
    # 获取所有TIFF文件
    tiff_files = [f for f in os.listdir(input_dir) if f.endswith('.tif')]
    
    if not tiff_files:
        print(f"错误: 输入目录 {input_dir} 中没有找到TIFF文件")
        return
    
    print(f"找到 {len(tiff_files)} 个TIFF文件，开始处理...")
    
    # 处理每个TIFF文件
    for filename in tiff_files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        try:
            # 打开TIFF文件
            with rasterio.open(input_path) as src:
                # 确保矢量数据与栅格数据的坐标系一致
                if water_gdf.crs != src.crs:
                    print(f"坐标系不匹配，正在转换...")
                    water_gdf = water_gdf.to_crs(src.crs)
                
                # 将GeoDataFrame转换为GeoJSON格式
                water_geometries = [mapping(geom) for geom in water_gdf.geometry]
                
                # 创建水体掩码
                # 使用rasterio.mask计算水体区域的掩码
                # 由于我们希望保留原始图像，但将水体区域设为0，所以使用all_touched=False获取精确掩码
                try:
                    # 使用mask函数获取水体区域
                    out_image, out_transform = mask(src, water_geometries, crop=False, all_touched=False, invert=False)
                    # 创建水体掩码：水体区域为True，其他区域为False
                    water_mask = out_image[0] != src.nodata if src.nodata is not None else out_image[0] != 0
                    
                    # 读取完整的原始图像
                    original_data = src.read(1)
                    
                    # 将水体区域的值设为0
                    # 先复制原始数据
                    processed_data = original_data.copy()
                    # 将水体区域的值设为0
                    processed_data[water_mask] = 0
                    
                    # 更新元数据
                    profile = src.profile
                    
                    # 写入处理后的图像
                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(processed_data, 1)
                    
                    print(f"已处理: {filename}")
                    
                except Exception as e:
                    print(f"使用mask函数处理文件 {filename} 时出错: {e}")
                    # 如果mask函数失败，尝试使用另一种方法
                    print("尝试使用替代方法处理...")
                    
                    # 读取完整的原始图像
                    original_data = src.read(1)
                    processed_data = original_data.copy()
                    
                    # 创建一个空的掩码数组，初始化为False
                    water_mask = np.zeros_like(original_data, dtype=bool)
                    
                    # 对于每个水体多边形，更新掩码
                    for geom in water_gdf.geometry:
                        try:
                            # 获取多边形的边界框
                            bounds = geom.bounds
                            # 将边界框坐标转换为像素坐标
                            row_start, col_start = src.index(bounds[0], bounds[3])
                            row_end, col_end = src.index(bounds[2], bounds[1])
                            
                            # 确保坐标在有效范围内
                            row_start = max(0, row_start)
                            row_end = min(src.height, row_end + 1)
                            col_start = max(0, col_start)
                            col_end = min(src.width, col_end + 1)
                            
                            # 对于边界框内的每个像素，检查是否在多边形内
                            for row in range(row_start, row_end):
                                for col in range(col_start, col_end):
                                    # 将像素坐标转换为地理坐标
                                    x, y = src.xy(row, col)
                                    # 检查该点是否在多边形内
                                    if geom.contains(Point(x, y)):
                                        water_mask[row, col] = True
                        except Exception as e2:
                            print(f"处理多边形时出错: {e2}")
                    
                    # 将水体区域的值设为0
                    processed_data[water_mask] = 0
                    
                    # 写入处理后的图像
                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(processed_data, 1)
                    
                    print(f"已使用替代方法处理: {filename}")
        
        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")
    
    print("\n所有TIFF文件处理完成！")

if __name__ == "__main__":
    # 设置输入目录、水体矢量文件和输出目录
    input_directory = r"E:\MODISPro\data\MYD10C1\processed_output"
    water_shapefile = r"E:\MODISPro\data\MYD10C1\output\shap\simplified_water_polygons.shp"
    output_directory = r"E:\MODISPro\data\MYD10C1\output\processed_output"
    
    # 执行处理
    clip_tiff_with_water_mask(input_directory, water_shapefile, output_directory)