#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ReasonTreeKB - 智能知识库管理系统
一键启动脚本
"""

import os
import sys
import subprocess

def main():
    print("="*60)
    print("   ReasonTreeKB - 智能知识库管理系统")
    print("="*60)
    
    # 检查Python版本
    if sys.version_info < (3, 8):
        print("❌ 需要Python 3.8或更高版本")
        sys.exit(1)
    
    # 检查依赖
    print("\n📦 检查依赖...")
    try:
        import flask
        print("  ✅ Flask已安装")
    except ImportError:
        print("  ❌ Flask未安装，正在安装...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    
    # 检查模型路径
    print("\n🔍 检查模型配置...")
    kb_path = os.path.join("src", "reason_tree_kb_multidoc.py")
    if os.path.exists(kb_path):
        print("  ✅ 知识库模块已就绪")
    else:
        print("  ❌ 知识库模块不存在")
    
    # 创建必要目录
    print("\n📁 创建必要目录...")
    for dir_name in ["kb_workspace", "uploads", "templates"]:
        os.makedirs(dir_name, exist_ok=True)
        print(f"  ✅ {dir_name}/")
    
    # 启动Web服务器
    print("\n🚀 启动Web服务器...")
    print("📍 访问地址: http://localhost:5000")
    print("⌨️  按 Ctrl+C 停止服务器\n")
    print("="*60)
    
    web_app = os.path.join("src", "web_app_multidoc.py")
    subprocess.run([sys.executable, web_app])

if __name__ == "__main__":
    main()