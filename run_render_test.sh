#!/bin/bash

# 运行 Gomoku 渲染测试

echo "运行 Gomoku 环境渲染测试..."
cd "$(dirname "$0")"

python tests/test_render.py
