@echo off
:: 运行 MYD10C1 更新检查脚本

:: 设置工作目录
cd /d "E:\MODISPro\data\MYD10C1_61-20260128_081035"

:: 激活 conda 环境
call "C:\anaconda3\Scripts\activate.bat" "C:\anaconda3\envs\modis_env"

:: 运行检查脚本
python check_updates.py

:: 暂停以便查看结果（可选）
:: pause
