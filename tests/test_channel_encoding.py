"""
多通道编码详细示例
用 3×3 小棋盘展示 _preprocess_state() 如何将棋盘状态编码成 4 个 channel
"""

import os
import sys

import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def visualize_board_state(board_state, current_player_id, last_move_loc, board_size=3):
    """
    可视化原始棋盘状态

    Args:
        board_state: 棋盘状态，其中 1=黑棋, -1=白棋, 0=空
        current_player_id: 当前玩家 (1 或 -1)
        last_move_loc: 上一步的位置 (row, col) 或 None
        board_size: 棋盘大小
    """
    print("\n" + "=" * 60)
    print(f"原始棋盘状态 (当前玩家: {'黑' if current_player_id == 1 else '白'})")
    print("=" * 60)

    print("\n棋盘值编码：1=黑棋, -1=白棋, 0=空\n")

    # 打印顶部坐标
    print("     ", end="")
    for c in range(board_size):
        print(f"  c{c}  ", end="")
    print()

    # 打印棋盘
    for r in range(board_size):
        print(f"r{r}: ", end="")
        for c in range(board_size):
            val = board_state[r, c]
            if val == 1:
                symbol = "●黑"
            elif val == -1:
                symbol = "○白"
            else:
                symbol = "  ·"

            # 标记最后一步
            if last_move_loc and last_move_loc == (r, c):
                print(f"[{symbol}]", end="")
            else:
                print(f" {symbol} ", end="")
        print()

    if last_move_loc:
        print(f"\n上一步落子位置: ({last_move_loc[0]}, {last_move_loc[1]})")


def preprocess_state_detailed(
    board_state, current_player_id, last_move_loc, board_size=3, num_channels=4
):
    """
    详细的状态预处理，包含步骤解释
    """
    processed_state = np.zeros((num_channels, board_size, board_size), dtype=np.float32)

    print("\n" + "=" * 60)
    print("状态预处理过程")
    print("=" * 60)

    # Channel 0: 我方棋子
    print("\n【Channel 0】我方棋子 (当前玩家的棋子)")
    print(f"逻辑: (board_state == {current_player_id}).astype(float32)")
    processed_state[0] = (board_state == current_player_id).astype(np.float32)
    print_channel(processed_state[0], 0, f"我方棋子 (玩家{current_player_id})")

    # Channel 1: 对方棋子
    print("\n【Channel 1】对方棋子 (对手的棋子)")
    print(f"逻辑: (board_state == {-current_player_id}).astype(float32)")
    processed_state[1] = (board_state == -current_player_id).astype(np.float32)
    print_channel(processed_state[1], 1, f"对方棋子 (玩家{-current_player_id})")

    # Channel 2: 上一步位置
    print("\n【Channel 2】上一步落子位置")
    if last_move_loc:
        r, c = last_move_loc
        if 0 <= r < board_size and 0 <= c < board_size:
            processed_state[2, r, c] = 1.0
            print(f"逻辑: 在位置 ({r}, {c}) 设置 1.0，其余为 0.0")
    else:
        print("逻辑: 无上一步，全部为 0.0")
    print_channel(processed_state[2], 2, "上一步位置")

    # Channel 3: 玩家 ID
    print("\n【Channel 3】当前玩家 ID")
    if current_player_id == 1:
        processed_state[3] = np.full((board_size, board_size), 1.0, dtype=np.float32)
        print(f"逻辑: 玩家 ID = 1，所有位置设置 1.0")
    else:
        processed_state[3] = np.full((board_size, board_size), 0.0, dtype=np.float32)
        print(f"逻辑: 玩家 ID = -1，所有位置设置 0.0")
    print_channel(processed_state[3], 3, "玩家 ID")

    return processed_state


def print_channel(channel, channel_idx, description):
    """打印单个 channel 的内容"""
    print(f"\nChannel {channel_idx} 矩阵 ({description}):")
    print(channel.astype(int))  # 转为 int 便于查看


def print_stacked_visualization(processed_state, board_size=3):
    """
    打印堆叠视图：展示如何从多个 channel 组成完整的输入
    """
    print("\n" + "=" * 60)
    print("四通道堆叠可视化")
    print("=" * 60)

    print("\n将 4 个 Channel 堆叠成一个张量:")
    print(f"形状: (4, {board_size}, {board_size})")
    print()

    for ch in range(4):
        channel_names = ["我方棋子", "对方棋子", "上一步位置", "玩家ID"]
        print(f"【Channel {ch}: {channel_names[ch]}】")
        print(processed_state[ch].astype(int))
        print()


def compare_encoding_schemes(
    board_state, current_player_id, last_move_loc, board_size=3
):
    """
    对比不同的编码方案
    """
    print("\n" + "=" * 100)
    print("编码方案对比")
    print("=" * 100)

    # 方案 1：单值编码（不推荐）
    print("\n【方案 1】单值编码（不推荐）")
    print("编码规则: 0=空, 1=黑棋, -1=白棋, 2=上一步")
    single_value = np.zeros((board_size, board_size))
    single_value = board_state.copy()
    if last_move_loc:
        r, c = last_move_loc
        single_value[r, c] = 2
    print("缺点: 卷积核无法独立学习黑棋和白棋的特征")
    print("棋盘：")
    print(single_value.astype(int))

    # 方案 2：多通道编码（推荐）
    print("\n【方案 2】多通道编码（推荐）← 你的实现方式")
    print("4 个 Channel，每个都是二值 (0 或 1)")
    print("优点: 卷积核可以独立学习各种特征")
    processed = preprocess_state_detailed(
        board_state, current_player_id, last_move_loc, board_size
    )
    print("\n4 个 Channel 堆叠:")
    for ch in range(4):
        print(f"Channel {ch}: shape (3, 3)")


def example_1_simple_position():
    """
    例子 1：简单的局面
    黑棋在 (0,0), 白棋在 (2,2), 黑棋刚在 (1,1) 落子，轮到白棋
    """
    print("\n\n" + "#" * 100)
    print("# 例子 1：简单局面")
    print("#" * 100)

    board_state = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]])

    current_player_id = -1  # 轮到白棋
    last_move_loc = (1, 1)  # 黑棋上一步在 (1,1)

    visualize_board_state(board_state, current_player_id, last_move_loc)
    processed_state = preprocess_state_detailed(
        board_state, current_player_id, last_move_loc
    )
    print_stacked_visualization(processed_state)

    return processed_state


def example_2_complex_position():
    """
    例子 2：复杂的局面
    多个棋子的情况
    """
    print("\n\n" + "#" * 100)
    print("# 例子 2：复杂局面（更多棋子）")
    print("#" * 100)

    board_state = np.array([[1, -1, 1], [-1, 1, -1], [1, 0, 0]])

    current_player_id = 1  # 轮到黑棋
    last_move_loc = (2, 0)  # 白棋上一步在 (2,0)

    visualize_board_state(board_state, current_player_id, last_move_loc)
    processed_state = preprocess_state_detailed(
        board_state, current_player_id, last_move_loc
    )
    print_stacked_visualization(processed_state)

    return processed_state


def example_3_encoding_comparison():
    """
    例子 3：编码方案对比
    """
    print("\n\n" + "#" * 100)
    print("# 例子 3：编码方案对比")
    print("#" * 100)

    board_state = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]])

    current_player_id = 1
    last_move_loc = (2, 2)

    compare_encoding_schemes(board_state, current_player_id, last_move_loc)


def explain_channel_meaning():
    """
    详细解释每个 channel 的意义
    """
    print("\n" + "=" * 100)
    print("四个 Channel 的深层含义")
    print("=" * 100)

    explanations = [
        {
            "channel": 0,
            "name": "我方棋子",
            "formula": "(board_state == current_player_id)",
            "meaning": "标记棋盘上所有属于当前玩家的棋子位置",
            "example": "如果我是黑棋(ID=1)，channel 0 就标记所有黑棋",
        },
        {
            "channel": 1,
            "name": "对方棋子",
            "formula": "(board_state == -current_player_id)",
            "meaning": "标记棋盘上所有属于对手的棋子位置",
            "example": "如果我是黑棋(ID=1)，channel 1 就标记所有白棋(ID=-1)",
        },
        {
            "channel": 2,
            "name": "上一步位置",
            "formula": "在 last_move_loc 位置设置 1.0，其余 0.0",
            "meaning": "强调对手上一步的动作，帮助网络关注最近的威胁或机会",
            "example": "可能帮助网络防守或连接威胁",
        },
        {
            "channel": 3,
            "name": "玩家 ID",
            "formula": "全 1.0 if player_id==1, 全 0.0 if player_id==-1",
            "meaning": "告诉网络当前玩家的身份（先手黑还是后手白）",
            "example": "网络可以学习不同身份下的最优策略",
        },
    ]

    for exp in explanations:
        print(f"\n【Channel {exp['channel']}】{exp['name']}")
        print(f"  公式:  {exp['formula']}")
        print(f"  意义:  {exp['meaning']}")
        print(f"  例子:  {exp['example']}")


if __name__ == "__main__":
    print("\n")
    print("*" * 100)
    print("*" + " " * 98 + "*")
    print("*" + "  多通道编码详细示例".center(98) + "*")
    print("*" + " " * 98 + "*")
    print("*" * 100)

    # 解释 channel 含义
    explain_channel_meaning()

    # 例子 1
    example_1_simple_position()

    # 例子 2
    example_2_complex_position()

    # 例子 3
    example_3_encoding_comparison()

    print("\n" + "=" * 100)
    print("总结")
    print("=" * 100)
    print(
        """
你的 4 通道设计的工作原理：

输入棋盘状态: (board_size, board_size)
   ↓
经过 _preprocess_state() 处理
   ↓
输出: (4, board_size, board_size)
   = 4 个独立的二值图层堆叠

每个 Channel 代表棋盘的不同视角：
- Channel 0: "我在哪里？" (我方棋子位置)
- Channel 1: "对手在哪里？" (对方棋子位置)
- Channel 2: "对手刚才怎么动？" (上一步位置)
- Channel 3: "我是谁？" (玩家 ID)

卷积网络可以在每个 Channel 独立学习特征，然后组合这些特征做决策。
    """
    )
    print("=" * 100 + "\n")
