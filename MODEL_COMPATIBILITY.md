# 模型兼容性说明

## ⚠️ 重要提示

所有 `mcts_9.0.2` 系列模型都是用 **9x9 棋盘**训练的！

运行时必须指定正确的棋盘大小，否则会遇到模型加载错误。

---

## 🎯 正确使用方法

### 使用默认模型（推荐）

```bash
# 默认已配置为 9x9 棋盘
python human_vs_ai.py --mode gui
```

### 使用快速启动脚本

```bash
./play_vs_ai.sh
```

### 手动指定参数

```bash
python human_vs_ai.py --board_size 9 --mode gui
```

---

## 📦 模型列表

| 模型文件 | 棋盘大小 | 训练轮次 | 命令示例 |
|---------|---------|---------|---------|
| `mcts_9.0.2.pth` | 9x9 | 主模型 | `python human_vs_ai.py --board_size 9 --mode gui` |
| `mcts_9.0.2_episode_10.pth` | 9x9 | 10 | `python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_10.pth --mode gui` |
| `mcts_9.0.2_episode_20.pth` | 9x9 | 20 | `python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_20.pth --mode gui` |
| `mcts_9.0.2_episode_30.pth` | 9x9 | 30 | `python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_30.pth --mode gui` |
| `mcts_9.0.2_episode_40.pth` | 9x9 | 40 | `python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_40.pth --mode gui` |
| `mcts_9.0.2_episode_50.pth` | 9x9 | 50 | `python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_50.pth --mode gui` |

---

## ❌ 常见错误

### 错误1：棋盘大小不匹配

```
✗ 模型加载失败：棋盘大小不匹配！
size mismatch for act_fc1.weight: copying a param with shape torch.Size([81, 324])...
```

**原因**：使用了错误的棋盘大小（如 15x15）加载 9x9 训练的模型

**解决**：
```bash
# 错误 ❌
python human_vs_ai.py --board_size 15 --mode gui

# 正确 ✅
python human_vs_ai.py --board_size 9 --mode gui
```

---

## 🔍 如何确定模型的棋盘大小？

### 方法1：从文件名推断

```
mcts_9.0.2.pth  → 9x9 棋盘（第一个数字）
mcts_15.0.1.pth → 15x15 棋盘
```

### 方法2：查看训练脚本

在 `train/train_mcts.py` 中查看：
```python
board_size = 9  # ← 训练时使用的棋盘大小
```

### 方法3：错误提示

如果加载失败，程序会自动提示正确的棋盘大小：
```
💡 提示：
   当前使用的棋盘大小: 15x15
   模型训练时的棋盘大小可能是: 9x9

🔧 解决方法：
   python human_vs_ai.py --board_size 9 --mode gui
```

---

## 🎮 完整示例

### 示例1：基础对战

```bash
# 使用默认设置（9x9棋盘，GUI模式）
python human_vs_ai.py --mode gui
```

### 示例2：选择不同模型

```bash
# 使用第50轮训练的模型
python human_vs_ai.py \
    --board_size 9 \
    --model_path ../models/mcts_9.0.2_episode_50.pth \
    --mode gui
```

### 示例3：调整AI难度

```bash
# 降低难度（减少MCTS模拟次数）
python human_vs_ai.py \
    --board_size 9 \
    --mcts_simulations 400 \
    --mode gui

# 提高难度（增加MCTS模拟次数）
python human_vs_ai.py \
    --board_size 9 \
    --mcts_simulations 1600 \
    --mode gui
```

### 示例4：命令行模式

```bash
python human_vs_ai.py \
    --board_size 9 \
    --mode terminal
```

---

## 📝 训练新模型时的注意事项

如果你想训练不同棋盘大小的模型：

1. **修改训练脚本** (`train/train_mcts.py`):
```python
board_size = 15  # 修改为你想要的大小
```

2. **保存模型时包含棋盘大小信息**:
```python
save_path = f"../models/mcts_{board_size}.0.1"  # 文件名包含棋盘大小
```

3. **使用时指定正确的棋盘大小**:
```bash
python human_vs_ai.py --board_size 15 --model_path ../models/mcts_15.0.1.pth --mode gui
```

---

## 💡 最佳实践

1. ✅ 始终在文件名中包含棋盘大小（如 `mcts_9.0.2.pth`）
2. ✅ 使用相同的棋盘大小进行训练和加载
3. ✅ 在保存模型时包含配置信息（棋盘大小、训练轮次等）
4. ✅ 使用快速启动脚本避免手动指定参数

---

## 🆘 需要帮助？

如果遇到问题：

1. 检查错误信息中的提示
2. 确认使用的棋盘大小与模型一致
3. 参考本文档中的示例命令
4. 查看 [QUICK_START.md](QUICK_START.md) 快速开始指南
5. 查看 [HUMAN_VS_AI_GUIDE.md](HUMAN_VS_AI_GUIDE.md) 完整使用指南
