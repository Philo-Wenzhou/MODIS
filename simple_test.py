#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单测试 earthaccess 库
"""

import earthaccess

def main():
    print("测试 earthaccess 库...")
    
    # 登录
    print("\n1. 登录 NASA Earth Data...")
    auth = earthaccess.login()
    if not auth:
        print("登录失败")
        return
    print("登录成功！")
    
    # 查看可用的搜索参数
    print("\n2. 测试搜索功能...")
    
    # 尝试不同的参数组合
    try:
        # 方法1：只指定产品名称
        print("\n尝试方法1：只指定产品名称")
        results = earthaccess.search_data(
            short_name="MOD11A1"
        )
        print(f"找到 {len(results)} 个结果")
        
        if results:
            print(f"第一个结果: {results[0]['title']}")
            # 下载
            print("\n下载第一个结果...")
            files = earthaccess.download(results[0], '.')
            print(f"下载完成: {files}")
    except Exception as e:
        print(f"方法1出错: {e}")
    
    try:
        # 方法2：使用 collection_concept_id
        print("\n尝试方法2：使用 collection_concept_id")
        # MOD11A1 的概念 ID
        results = earthaccess.search_data(
            collection_concept_id="C1000000246-LPDAAC_ECS"
        )
        print(f"找到 {len(results)} 个结果")
    except Exception as e:
        print(f"方法2出错: {e}")

if __name__ == "__main__":
    main()
