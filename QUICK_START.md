# 五子棋人机对战 - 快速开始

## 🎮 三种启动方式

### 方式1：交互式模型选择器（最便捷）

```bash
python select_model.py
```

**特点**：
- 📋 显示所有可用模型列表
- 🔍 查看模型大小和训练信息
- ⚡ 快速选择并启动游戏

---

### 方式2：快速启动脚本

```bash
./play_vs_ai.sh
```

**特点**：
- 🎯 交互式选择模式（GUI/终端）
- 🤖 交互式选择AI模型
- 🚀 一键启动游戏

---

### 方式3：直接命令行

```bash
# 使用默认模型（推荐）
python human_vs_ai.py --mode gui

# 指定特定模型
python human_vs_ai.py --model_path ../models/mcts_9.0.2.pth --mode gui
```

---

## 📦 可用模型说明

| 模型文件 | 说明 | 棋盘大小 | 推荐度 |
|---------|------|---------|--------|
| `mcts_9.0.2.pth` | 主模型，默认选择 | 9x9 | ⭐⭐⭐⭐⭐ |
| `mcts_9.0.2_episode_10.pth` | 训练10轮 | 9x9 | ⭐⭐⭐ |
| `mcts_9.0.2_episode_20.pth` | 训练20轮 | 9x9 | ⭐⭐⭐⭐ |
| `mcts_9.0.2_episode_30.pth` | 训练30轮 | 9x9 | ⭐⭐⭐⭐ |
| `mcts_9.0.2_episode_40.pth` | 训练40轮 | 9x9 | ⭐⭐⭐⭐⭐ |
| `mcts_9.0.2_episode_50.pth` | 训练50轮 | 9x9 | ⭐⭐⭐⭐⭐ |

**⚠️ 重要提示**：
- 所有 `mcts_9.0.2` 系列模型都是用 **9x9** 棋盘训练的
- 运行时必须指定 `--board_size 9` 参数
- 训练轮次越多，AI通常越强，但不同模型可能有不同特点

---

## ⚙️ 常用命令速查

```bash
# 标准对战（默认模型，GUI模式，9x9棋盘）
python human_vs_ai.py --board_size 9 --mode gui

# 使用特定模型
python human_vs_ai.py --board_size 9 --model_path ../models/mcts_9.0.2_episode_50.pth --mode gui

# 命令行模式
python human_vs_ai.py --mode terminal

# 降低AI难度（快速模式）
python human_vs_ai.py --mcts_simulations 400

# 提高AI难度（专家模式）
python human_vs_ai.py --mcts_simulations 1600

# AI先手
python human_vs_ai.py --mode gui

# 查看所有选项
python human_vs_ai.py --help
```

---

## 📖 详细文档

查看完整使用指南：[HUMAN_VS_AI_GUIDE.md](HUMAN_VS_AI_GUIDE.md)

---

## 🎯 快速上手示例

### 新手玩家
```bash
# 使用简单模式
python human_vs_ai.py --board_size 9 --mcts_simulations 300 --mode gui
```

### 有经验玩家
```bash
# 使用默认设置（9x9棋盘）
python human_vs_ai.py --board_size 9 --mode gui
```

### 高手挑战
```bash
# 使用困难模式 + 高级模型
python human_vs_ai.py \
    --board_size 9 \
    --model_path ../models/mcts_9.0.2_episode_50.pth \
    --mcts_simulations 1600 \
    --mode gui
```

---

祝你游戏愉快！🎮
