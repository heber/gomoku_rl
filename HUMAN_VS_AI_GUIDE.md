# 五子棋人机对战 - 使用指南

## 快速开始

### 方法1：使用快速启动脚本（推荐）

```bash
cd /home/hbshao/Workspace/projects/rl_learnings/wuziqi/gomoku_rl
./play_vs_ai.sh
```

然后按提示选择交互模式：
- **选项1**: GUI图形界面（推荐） - 点击鼠标下棋
- **选项2**: 命令行终端 - 输入坐标下棋

### 方法2：直接运行Python脚本

#### GUI模式（图形界面）

```bash
# 使用默认模型
python human_vs_ai.py --mode gui --human_first

# 或指定特定模型
python human_vs_ai.py \
    --model_path ../models/mcts_9.0.2_episode_50.pth \
    --mode gui \
    --human_first
```

**操作方式**：
- 用鼠标点击棋盘上的空位落子
- 等待AI思考和落子
- 关闭窗口退出游戏

#### Terminal模式（命令行）

```bash
python human_vs_ai.py \
    --model_path ../models/mcts_9.0.2_episode_50.pth \
    --mode terminal \
    --human_first
```

**操作方式**：
- 输入坐标格式：`行,列`（如 `7,7`）
- 输入 `q` 退出游戏
- 棋盘符号：
  - `◉` 黑子
  - `◯` 白子
  - `●` 黑子最后一步（高亮）
  - `○` 白子最后一步（高亮）
  - `·` 空位

---

## 命令行参数详解

```bash
python human_vs_ai.py [OPTIONS]
```

### 基础参数

| 参数            | 类型 | 默认值                                | 说明                          |
| --------------- | ---- | ------------------------------------- | ----------------------------- |
| `--model_path`  | str  | `../models/mcts_9.0.2_episode_50.pth` | AI模型文件路径                |
| `--board_size`  | int  | `15`                                  | 棋盘大小（15x15）             |
| `--win_len`     | int  | `5`                                   | 获胜所需连子数                |
| `--human_first` | flag | `True`                                | 人类是否先手（默认先手）      |
| `--mode`        | str  | `gui`                                 | 交互模式：`gui` 或 `terminal` |
| `--device`      | str  | `cuda/cpu`                            | 计算设备（自动检测）          |

### AI参数（高级）

| 参数                 | 类型  | 默认值  | 说明                             |
| -------------------- | ----- | ------- | -------------------------------- |
| `--mcts_simulations` | int   | `800`   | MCTS每步模拟次数，越大越强但越慢 |
| `--mcts_c_puct`      | float | `5.0`   | MCTS探索系数，越大越倾向探索     |
| `--mcts_tau`         | float | `0.001` | MCTS温度参数，越小越确定性       |

---

## 使用示例

### 示例1：标准对战（人类先手，GUI模式）

```bash
python human_vs_ai.py --mode gui
```

### 示例2：AI先手，让AI更强

```bash
python human_vs_ai.py \
    --mode gui \
    --mcts_simulations 1600 \
    --mcts_c_puct 5.0
```

### 示例3：快速测试（降低AI强度）

```bash
python human_vs_ai.py \
    --mode gui \
    --mcts_simulations 400
```

### 示例4：命令行模式，人类后手

```bash
python human_vs_ai.py \
    --mode terminal \
    --board_size 15 \
    --win_len 5
```

### 示例5：使用特定模型

```bash
python human_vs_ai.py \
    --model_path ../models/mcts_9.0.2_episode_30.pth \
    --mode gui
```

---

## AI强度调整

### 强度等级

| 级别   | MCTS模拟次数 | 预计每步时间 | 适合对象   |
| ------ | ------------ | ------------ | ---------- |
| 🟢 简单 | 200-400      | 1-3秒        | 初学者     |
| 🟡 中等 | 400-800      | 3-6秒        | 有经验玩家 |
| 🔴 困难 | 800-1600     | 6-15秒       | 高手挑战   |
| 🔥 专家 | 1600+        | 15秒+        | 专家模式   |

**调整方法**：
```bash
# 简单模式
python human_vs_ai.py --mcts_simulations 300

# 困难模式
python human_vs_ai.py --mcts_simulations 1200

# 专家模式
python human_vs_ai.py --mcts_simulations 2000
```

---

## 游戏规则

1. **标准五子棋规则**：
   - 黑子先手，白子后手
   - 轮流在棋盘空位落子
   - 先形成连续5子（横/竖/斜）者获胜
   - 棋盘下满无胜者为平局

2. **操作提示**（GUI模式）：
   - ✅ 点击空位落子
   - ❌ 点击已有棋子的位置无效
   - 🔄 等待AI计算时不要关闭窗口

3. **操作提示**（Terminal模式）：
   - 坐标从 `0,0`（左上角）到 `14,14`（右下角）
   - 中心位置为 `7,7`
   - 输入后立即执行，无法撤销

---

## 常见问题

### Q1: 模型文件找不到？
**A**: 请检查 `--model_path` 参数是否指向正确的 `.pth` 文件。可用模型：
```
../models/mcts_9.0.2_episode_10.pth
../models/mcts_9.0.2_episode_20.pth
../models/mcts_9.0.2_episode_30.pth
../models/mcts_9.0.2_episode_40.pth
../models/mcts_9.0.2_episode_50.pth
```

**选择模型的方法**：
```bash
# 方法1：使用启动脚本（推荐）
./play_vs_ai.sh  # 会提示选择模型

# 方法2：直接指定模型
python human_vs_ai.py --model_path ../models/mcts_9.0.2.pth
```

### Q2: AI思考太慢？
**A**: 降低 `--mcts_simulations` 参数值：
```bash
python human_vs_ai.py --mcts_simulations 400  # 快速模式
```

### Q3: AI思考太快，想提高难度？
**A**: 增加 `--mcts_simulations` 参数值：
```bash
python human_vs_ai.py --mcts_simulations 1600  # 困难模式
```

### Q4: GUI模式无法显示？
**A**: 请确保已安装 pygame：
```bash
pip install pygame
```
或使用终端模式：
```bash
python human_vs_ai.py --mode terminal
```

### Q5: CUDA错误？
**A**: 使用CPU模式：
```bash
python human_vs_ai.py --device cpu
```

---

## 性能优化建议

### GPU加速（推荐）
```bash
# 自动使用GPU（如果可用）
python human_vs_ai.py --device cuda
```

### CPU模式
```bash
# 强制使用CPU
python human_vs_ai.py --device cpu --mcts_simulations 400
```

### 平衡模式（推荐配置）
```bash
python human_vs_ai.py \
    --mode gui \
    --mcts_simulations 800 \
    --mcts_c_puct 5.0 \
    --mcts_tau 0.001
```

---

## 技术说明

### 模型架构
- **网络**: Policy-Value Network (CNN)
- **搜索算法**: Monte Carlo Tree Search (MCTS)
- **输入**: 4通道棋盘状态（己方/对方/最后落子/玩家标识）
- **输出**: 动作概率分布 + 状态价值估计

### MCTS工作流程
1. **选择 (Selection)**: 使用PUCT公式选择最有潜力的节点
2. **扩展 (Expansion)**: 使用神经网络评估新状态
3. **模拟 (Simulation)**: 快速模拟到终局
4. **回传 (Backpropagation)**: 更新路径上所有节点价值

---

## 开发者信息

**项目路径**: `/home/hbshao/Workspace/projects/rl_learnings/wuziqi/gomoku_rl/`

**核心文件**:
- `human_vs_ai.py` - 人机对战主程序
- `play_vs_ai.sh` - 快速启动脚本
- `agents/mcts.py` - MCTS搜索算法
- `agents/net.py` - 神经网络模型
- `game/gomoku.py` - 五子棋环境

**依赖包**:
```bash
torch
numpy
pygame
gymnasium
```

---

## 祝你游戏愉快！🎮

有任何问题欢迎反馈！
