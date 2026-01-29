import os
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import rasterize
import affine

# 严格定义的中国范围网格
LAT_MIN, LAT_MAX = 18.0, 54.0000000050
LON_MIN, LON_MAX = 72.5, 136.5000000050
RES_X, RES_Y = 0.049960968, 0.049930652

def create_mask():
    inland_shp = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\gis_osm_water_a_free_1\gis_osm_water_a_free_1.shp"
    ocean_shp = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\gis_osm_water_a_free_1\china_water_polygons.shp"
    output_mask = r"E:\MODISPro\data\MYD10C1_61-20260128_081035\snow_result\china_standard_water_mask_500m.tif"
    
    os.makedirs(os.path.dirname(output_mask), exist_ok=True)

    # 1. 定义目标几何属性
    width = int(round((LON_MAX - LON_MIN) / RES_X))
    height = int(round((LAT_MAX - LAT_MIN) / RES_Y))
    transform = affine.Affine(RES_X, 0.0, LON_MIN, 0.0, -RES_Y, LAT_MAX)
    crs = "EPSG:4326"

    mask_data = np.zeros((height, width), dtype=np.uint8)

    # 2. 处理矢量
    for shp in [inland_shp, ocean_shp]:
        if not os.path.exists(shp): continue
        print(f">>> 正在处理水体并计算500m缓冲: {os.path.basename(shp)}")
        gdf = gpd.read_file(shp)
        
        # 精确500m缓冲逻辑
        utm_gdf = gdf.to_crs(gdf.estimate_utm_crs())
        utm_gdf['geometry'] = utm_gdf.buffer(500)
        gdf = utm_gdf.to_crs(crs)
        
        geoms = [(geom, 1) for geom in gdf.geometry if not geom.is_empty]
        rasterize(geoms, out_shape=(height, width), transform=transform, 
                  out=mask_data, fill=0, default_value=1)

    # 3. 存储
    profile = {
        'driver': 'GTiff', 'height': height, 'width': width, 'count': 1,
        'dtype': 'uint8', 'crs': crs, 'transform': transform, 'nodata': 0
    }
    with rasterio.open(output_mask, 'w', **profile) as dst:
        dst.write(mask_data, 1)
    print(f"标准化掩码已生成: {output_mask}")

if __name__ == "__main__":
    create_mask()