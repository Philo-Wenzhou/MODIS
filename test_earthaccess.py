#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试 earthaccess 库的基本功能
用于验证是否能正常搜索和下载 MODIS 数据
"""

import os
import earthaccess

def test_earthaccess():
    """测试 earthaccess 库的基本功能"""
    print("测试 earthaccess 库...")
    
    # 1. 使用提供的登录信息登录
    print("\n1. 尝试登录 NASA Earth Data...")
    try:
        # 创建 .netrc 文件
        import os
        netrc_path = os.path.expanduser("~/.netrc")
        with open(netrc_path, "w") as f:
            f.write("machine urs.earthdata.nasa.gov\n")
            f.write(f"  login wenxingyi\n")
            f.write(f"  password 799123ywxSC@2026\n")
        
        # 登录
        auth = earthaccess.login()
        if auth:
            print("✓ 登录成功！")
        else:
            print("✗ 登录失败")
            return False
    except Exception as e:
        print(f"✗ 登录时出错: {e}")
        return False
    
    # 2. 搜索 MODIS MYD10C1 数据 (2025年)
    print("\n2. 搜索 MODIS MYD10C1 数据 (2025年)...")
    try:
        # 搜索 2025 年的数据
        results = earthaccess.search_data(
            short_name="MYD10C1",
            version="061",
            start_date="2025-01-01",
            end_date="2025-12-31"
        )
        
        print(f"✓ 搜索完成")
        
        # 3. 尝试搜索 MODIS MOD11A1 产品作为备选
        if not results:
            print("\n3. 尝试搜索 MODIS MOD11A1 产品...")
            results = earthaccess.search_data(
                short_name="MOD11A1",
                version="061",
                start_date="2025-01-01",
                end_date="2025-01-07"
            )
        
        print(f"✓ 最终找到 {len(results)} 个结果")
        
        if results and len(results) > 0:
            print("\n4. 显示前3个搜索结果:")
            for i, item in enumerate(results[:3]):
                print(f"  {i+1}. {item['title']}")
                print(f"     URL: {item['links'][0]['href']}")
            
            # 5. 下载最新的一个文件
            print("\n5. 下载最新的文件...")
            latest_file = results[0]
            print(f"   正在下载: {latest_file['title']}")
            
            # 下载到当前目录
            files = earthaccess.download(latest_file, '.')
            print(f"✓ 下载完成: {files}")
            return True
        else:
            print("✗ 未找到数据")
            return False
    except Exception as e:
        print(f"✗ 搜索时出错: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_earthaccess()
    if success:
        print("\n✓ earthaccess 测试通过！")
    else:
        print("\n✗ earthaccess 测试失败")
