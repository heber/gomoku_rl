#!/bin/bash
# 五子棋人机对战快速启动脚本

echo "五子棋人机对战启动器"
echo "====================="
echo ""
echo "选择交互模式："
echo "1) GUI图形界面（推荐）"
echo "2) 命令行终端"
echo ""
read -p "请输入选项 (1 或 2): " choice

case $choice in
    1)
        MODE="gui"
        echo "启动GUI模式..."
        ;;
    2)
        MODE="terminal"
        echo "启动终端模式..."
        ;;
    *)
        echo "无效选项，默认使用GUI模式"
        MODE="gui"
        ;;
esac

# 显示可用模型
echo ""
echo "可用模型列表:"
echo "1) mcts_9.0.2.pth (默认推荐)"
echo "2) mcts_9.0.2_episode_10.pth"
echo "3) mcts_9.0.2_episode_20.pth"
echo "4) mcts_9.0.2_episode_30.pth"
echo "5) mcts_9.0.2_episode_40.pth"
echo "6) mcts_9.0.2_episode_50.pth"
echo ""
read -p "请选择模型 (1-6, 默认1): " model_choice

# 根据选择设置模型路径
case $model_choice in
    2)
        MODEL_PATH="../models/mcts_9.0.2_episode_10.pth"
        ;;
    3)
        MODEL_PATH="../models/mcts_9.0.2_episode_20.pth"
        ;;
    4)
        MODEL_PATH="../models/mcts_9.0.2_episode_30.pth"
        ;;
    5)
        MODEL_PATH="../models/mcts_9.0.2_episode_40.pth"
        ;;
    6)
        MODEL_PATH="../models/mcts_9.0.2_episode_50.pth"
        ;;
    *)
        MODEL_PATH="../models/mcts_9.0.2.pth"
        echo "使用默认模型: mcts_9.0.2.pth"
        ;;
esac

if [ ! -f "$MODEL_PATH" ]; then
    echo "警告: 模型文件不存在: $MODEL_PATH"
    echo "请确保模型文件存在，或修改脚本中的 MODEL_PATH"
    exit 1
fi

# 启动游戏
python human_vs_ai.py \
    --model_path "$MODEL_PATH" \
    --board_size 9 \
    --win_len 5 \
    --human_first \
    --mode "$MODE" \
    --mcts_simulations 800 \
    --mcts_c_puct 5.0 \
    --mcts_tau 0.001

echo ""
echo "游戏结束！"
