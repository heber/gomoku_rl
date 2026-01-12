"""
测试 Gomoku 环境的渲染功能
"""

import os
import sys
import time

import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from game.gomoku import Gomoku


def test_render_human():
    """
    测试人类可视化渲染模式
    创建一个简单的游戏并进行几步操作，然后渲染显示
    """
    print("测试人类渲染模式...")
    env = Gomoku(board_size=15, win_len=5, render_mode="human")

    # 重置环境
    obs, info = env.reset()
    print(f"环境已重置，当前玩家: {info['current_player']}")

    # 模拟几步对局
    moves = [
        (7, 7),  # 中心位置 - 黑棋
        (7, 8),  # 右侧 - 红棋
        (8, 7),  # 下方 - 黑棋
        (8, 8),  # 对角 - 红棋
        (6, 7),  # 上方 - 黑棋
        (6, 8),  # 上右 - 红棋
        (9, 7),  # 下方 - 黑棋
    ]

    for i, (row, col) in enumerate(moves):
        action = env._location_to_action[(row, col)]
        obs, reward, terminated, truncated, info = env.step(action)

        print(f"步骤 {i+1}: 玩家 {-info['current_player']} 在位置 ({row}, {col}) 落子")
        print(f"  奖励: {reward}, 结束: {terminated}, 胜者: {info['winner']}")

        # 渲染当前状态
        env.render()

        # 等待一会儿以便观察
        time.sleep(0.5)

        if terminated:
            print(f"游戏结束！胜者: {info['winner']}")
            break

    # 保持窗口打开几秒钟
    print("保持窗口打开3秒...")
    time.sleep(3)

    env.close()
    print("人类渲染模式测试完成\n")


def test_render_rgb_array():
    """
    测试 RGB 数组渲染模式
    验证渲染输出的格式和维度
    """
    print("测试 RGB 数组渲染模式...")
    env = Gomoku(board_size=15, win_len=5, render_mode="rgb_array")

    # 重置环境
    obs, info = env.reset()
    print(f"环境已重置，当前玩家: {info['current_player']}")

    # 执行几步并获取 RGB 数组
    moves = [(7, 7), (7, 8), (8, 7)]

    for i, (row, col) in enumerate(moves):
        action = env._location_to_action[(row, col)]
        obs, reward, terminated, truncated, info = env.step(action)

        # 获取 RGB 数组
        rgb_array = env.render()

        # 验证 RGB 数组的形状
        expected_shape = (env.screen_size, env.screen_size, 3)
        assert rgb_array is not None, "RGB 数组不应为 None"
        assert (
            rgb_array.shape == expected_shape
        ), f"RGB 数组形状不正确: 期望 {expected_shape}, 实际 {rgb_array.shape}"

        # 验证数组值范围
        assert (
            rgb_array.dtype == np.uint8
        ), f"RGB 数组类型应为 uint8, 实际为 {rgb_array.dtype}"
        assert (
            rgb_array.min() >= 0 and rgb_array.max() <= 255
        ), "RGB 数组值应在 0-255 范围内"

        print(
            f"步骤 {i+1}: RGB 数组形状 = {rgb_array.shape}, "
            f"最小值 = {rgb_array.min()}, 最大值 = {rgb_array.max()}"
        )

    env.close()
    print("RGB 数组渲染模式测试完成\n")


def test_render_with_winner():
    """
    测试游戏结束时的渲染
    模拟一个完整的游戏直到有人获胜
    """
    print("测试带胜利条件的渲染...")
    env = Gomoku(board_size=9, win_len=5, render_mode="human")

    # 重置环境
    obs, info = env.reset()

    # 创建一个必胜的棋局 (黑棋在一行连续5个)
    # 黑棋: (4,2), (4,3), (4,4), (4,5), (4,6)
    # 红棋: (5,2), (5,3), (5,4), (5,5)
    moves = [
        (4, 2),  # 黑
        (5, 2),  # 红
        (4, 3),  # 黑
        (5, 3),  # 红
        (4, 4),  # 黑
        (5, 4),  # 红
        (4, 5),  # 黑
        (5, 5),  # 红
        (4, 6),  # 黑 - 获胜
    ]

    for i, (row, col) in enumerate(moves):
        action = env._location_to_action[(row, col)]
        obs, reward, terminated, truncated, info = env.step(action)

        print(f"步骤 {i+1}: 在位置 ({row}, {col}) 落子")
        env.render()
        time.sleep(0.3)

        if terminated:
            print(f"游戏结束！胜者: {info['winner']}")
            print("显示最终棋局...")
            env.render()
            time.sleep(3)
            break

    env.close()
    print("带胜利条件的渲染测试完成\n")


def test_no_render():
    """
    测试不带渲染模式的环境
    """
    print("测试无渲染模式...")
    env = Gomoku(board_size=15, win_len=5, render_mode=None)

    obs, info = env.reset()

    # 执行几步
    action = env._location_to_action[(7, 7)]
    print(f"执行一步落子...{action}")
    obs, reward, terminated, truncated, info = env.step(action)

    # 调用 render 应该返回 None
    result = env.render()
    assert result is None, "无渲染模式下 render() 应返回 None"

    print("无渲染模式测试完成\n")
    env.close()


if __name__ == "__main__":
    print("=" * 60)
    print("开始测试 Gomoku 环境渲染功能")
    print("=" * 60 + "\n")

    # 运行所有测试
    try:
        test_no_render()
        test_render_rgb_array()
        test_render_human()
        test_render_with_winner()

        print("=" * 60)
        print("所有渲染测试通过！")
        print("=" * 60)
    except Exception as e:
        print(f"\n测试失败: {e}")
        import traceback

        traceback.print_exc()
