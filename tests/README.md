# Tests 文件夹

这个文件夹包含 Gomoku RL 项目的单元测试和集成测试。

## 测试文件

- `test_render.py` - 测试 Gomoku 环境的渲染功能（包括 human 和 rgb_array 模式）

## 运行测试

### 运行所有渲染测试
```bash
python tests/test_render.py
```

或使用提供的脚本：
```bash
./run_render_test.sh
```

### 运行特定测试
```python
# 在 Python 中
from tests.test_render import test_render_human, test_render_rgb_array

test_render_human()
test_render_rgb_array()
```

## 注意事项

- `test/` 文件夹用于机器学习的训练和测试数据
- `tests/` 文件夹用于代码的单元测试和集成测试
