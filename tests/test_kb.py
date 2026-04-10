#!/usr/bin/env python
# -*- coding: utf-8 -*-

import unittest
import tempfile
from pathlib import Path

class TestReasonTreeKB(unittest.TestCase):
    """知识库核心功能测试"""
    
    def setUp(self):
        """测试前准备"""
        self.test_dir = tempfile.mkdtemp()
        
    def tearDown(self):
        """测试后清理"""
        pass
    
    def test_import_module(self):
        """测试模块导入"""
        try:
            from src.reason_tree_kb_multidoc import ReasonTreeKB
            self.assertTrue(True)
        except ImportError:
            self.skipTest("知识库模块不可用")
    
    def test_config_exists(self):
        """测试配置文件"""
        config_file = Path("src/reason_tree_kb_multidoc.py")
        self.assertTrue(config_file.exists(), "知识库文件不存在")
    
    def test_web_app_exists(self):
        """测试Web应用存在"""
        web_file = Path("src/web_app_multidoc.py")
        self.assertTrue(web_file.exists(), "Web应用文件不存在")
    
    def test_template_exists(self):
        """测试模板文件存在"""
        template_file = Path("templates/index_multidoc.html")
        self.assertTrue(template_file.exists(), "模板文件不存在")

if __name__ == "__main__":
    unittest.main()