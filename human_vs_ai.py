#!/usr/bin/env python3
"""
五子棋人机对战脚本

支持两种交互方式：
1. 命令行输入：输入坐标（如 7,7）
2. 图形界面点击：在棋盘上点击鼠标下棋

使用方法：
    python human_vs_ai.py --model_path models/mcts_9.0.2_episode_50.pth --mode gui
    python human_vs_ai.py --model_path models/mcts_9.0.2_episode_50.pth --mode terminal
"""

import argparse
import sys

import numpy as np
import pygame
import torch
from agents.basic import Agent
from agents.mcts import MCTSAgent
from agents.net import PolicyValueNet
from game.gomoku import Gomoku


class HumanPlayer(Agent):
    """人类玩家代理"""

    def __init__(self, player_id, board_size, mode="gui"):
        super().__init__(board_size)
        self.player_id = player_id
        self.mode = mode  # 'gui' 或 'terminal'
        self.clicked_position = None
        self.board_size = board_size

    def take_action(self, state, valid_actions_mask=None):
        """
        选择行动。GUI模式下等待点击，Terminal模式下等待输入。

        Args:
            state: 当前棋盘状态（可选，GUI模式不需要）
            valid_actions_mask: 合法动作掩码

        Returns:
            action (int): 选择的动作编码
        """
        if self.mode == "gui":
            # GUI 模式：等待鼠标点击
            return self._wait_for_click()
        else:
            # 终端模式：等待键盘输入
            return self._wait_for_input(valid_actions_mask)

    def _wait_for_click(self):
        """GUI模式：等待玩家点击棋盘"""
        self.clicked_position = None
        while self.clicked_position is None:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.clicked_position = event.pos
                    return self._convert_click_to_action(self.clicked_position)

    def _convert_click_to_action(self, pos):
        """将鼠标点击位置转换为动作编码"""
        from game.gomoku import CELL_SIZE

        x, y = pos
        col = x // CELL_SIZE
        row = y // CELL_SIZE
        return row * self.board_size + col

    def _wait_for_input(self, valid_actions_mask):
        """终端模式：等待玩家输入坐标"""
        while True:
            try:
                user_input = input(
                    "\n请输入你的落子位置（格式：行,列，如 7,7）或输入 'q' 退出: "
                ).strip()
                if user_input.lower() == "q":
                    print("游戏退出。")
                    sys.exit()

                row, col = map(int, user_input.split(","))
                action = row * self.board_size + col

                # 检查是否合法
                if valid_actions_mask is not None and valid_actions_mask[action]:
                    return action
                else:
                    print(
                        f"非法落子！位置 ({row}, {col}) 已被占用或超出范围，请重新输入。"
                    )
            except (ValueError, IndexError):
                print("输入格式错误！请使用 '行,列' 格式，例如：7,7")
            except KeyboardInterrupt:
                print("\n游戏中断。")
                sys.exit()


class HumanVsAI:
    """人机对战管理器"""

    def __init__(
        self,
        model_path,
        board_size=15,
        win_len=5,
        human_first=True,
        mode="gui",
        device="cuda",
        mcts_simulations=800,
        mcts_c_puct=5.0,
        mcts_tau=1e-3,
    ):
        """
        初始化人机对战

        Args:
            model_path: 模型文件路径
            board_size: 棋盘大小
            win_len: 获胜所需连子数
            human_first: 人类是否先手
            mode: 'gui' 或 'terminal'
            device: 'cuda' 或 'cpu'
            mcts_simulations: MCTS 模拟次数
            mcts_c_puct: MCTS 探索系数
            mcts_tau: MCTS 温度参数
        """
        self.board_size = board_size
        self.win_len = win_len
        self.mode = mode
        self.device = device

        # 初始化环境
        render_mode = "human" if mode == "gui" else None
        self.env = Gomoku(
            board_size=board_size,
            win_len=win_len,
            first_hand=1 if human_first else -1,
            render_mode=render_mode,
        )

        # 玩家ID分配
        self.human_id = 1 if human_first else -1
        self.ai_id = -self.human_id

        # 初始化玩家
        self.human_player = HumanPlayer(self.human_id, board_size, mode=mode)

        # 加载AI模型
        self.ai_player = self._load_ai_agent(
            model_path, mcts_simulations, mcts_c_puct, mcts_tau
        )

        print(f"\n{'='*60}")
        print(f"五子棋人机对战")
        print(f"{'='*60}")
        print(f"棋盘大小: {board_size}x{board_size}")
        print(f"获胜条件: {win_len}连子")
        print(f"人类执: {'黑子(先手)' if human_first else '白子(后手)'}")
        print(f"AI执: {'白子(后手)' if human_first else '黑子(先手)'}")
        print(f"交互模式: {'图形界面' if mode == 'gui' else '命令行'}")
        print(f"AI模型: {model_path}")
        print(f"MCTS模拟次数: {mcts_simulations}")
        print(f"{'='*60}\n")

    def _load_ai_agent(self, model_path, mcts_simulations, mcts_c_puct, mcts_tau):
        """加载AI代理"""
        # 创建策略价值网络
        policy_value_net = PolicyValueNet(
            board_size=self.board_size, num_channels=4
        ).to(self.device)

        # 加载模型权重
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                policy_value_net.load_state_dict(checkpoint["model_state_dict"])
                print(f"✓ 成功加载模型: {model_path}")
                if "episode" in checkpoint:
                    print(f"  训练轮次: {checkpoint['episode']}")
            else:
                policy_value_net.load_state_dict(checkpoint)
                print(f"✓ 成功加载模型: {model_path}")
        except RuntimeError as e:
            error_msg = str(e)
            if "size mismatch" in error_msg:
                print(f"\n✗ 模型加载失败：棋盘大小不匹配！")
                print(f"   错误详情: {error_msg[:200]}...")
                print(f"\n💡 提示：")
                print(f"   当前使用的棋盘大小: {self.board_size}x{self.board_size}")
                
                # 尝试从文件名推断正确的棋盘大小
                import re
                match = re.search(r'mcts_(\d+)\.', model_path)
                if match:
                    inferred_size = int(match.group(1))
                    print(f"   模型训练时的棋盘大小可能是: {inferred_size}x{inferred_size}")
                    print(f"\n🔧 解决方法：")
                    print(f"   python human_vs_ai.py --board_size {inferred_size} --mode gui")
                else:
                    print(f"\n🔧 解决方法：")
                    print(f"   请使用 --board_size 参数指定正确的棋盘大小，例如：")
                    print(f"   python human_vs_ai.py --board_size 9 --mode gui  # 9x9棋盘")
                    print(f"   python human_vs_ai.py --board_size 15 --mode gui # 15x15棋盘")
            else:
                print(f"✗ 加载模型失败: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"✗ 加载模型失败: {e}")
            sys.exit(1)

        policy_value_net.eval()

        # 创建MCTS代理
        ai_agent = MCTSAgent(
            net=policy_value_net,
            n_simulations=mcts_simulations,
            c_puct=mcts_c_puct,
            temperature=mcts_tau,
            device=self.device,
            win_len=self.win_len,
            action_to_location_map=self.env.action_to_location,
        )

        return ai_agent

    def _process_state(self, board_state, current_player_id, last_move_loc):
        """处理状态为神经网络输入格式"""
        processed_state = np.zeros(
            (4, self.board_size, self.board_size), dtype=np.float32
        )
        # channel 0: 当前玩家的棋子
        processed_state[0] = (board_state == current_player_id).astype(np.float32)
        # channel 1: 对手的棋子
        processed_state[1] = (board_state == -current_player_id).astype(np.float32)
        # channel 2: 对手最后落子位置
        if last_move_loc:
            r, c = last_move_loc
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                processed_state[2, r, c] = 1.0
        # channel 3: 当前玩家标识 (全1表示当前玩家视角)
        processed_state[3] = np.ones_like(board_state, dtype=np.float32)

        return processed_state

    def _get_valid_actions_mask(self, board_state):
        """获取合法动作掩码"""
        return board_state.flatten() == 0

    def _print_board(self, board_state, last_move_loc=None):
        """在终端打印棋盘"""
        if self.mode != "terminal":
            return

        print("\n  ", end="")
        for i in range(self.board_size):
            print(f"{i:2d}", end=" ")
        print()

        for i in range(self.board_size):
            print(f"{i:2d} ", end="")
            for j in range(self.board_size):
                if last_move_loc and (i, j) == last_move_loc:
                    # 标记最后一步
                    if board_state[i, j] == 1:
                        print(" ●", end=" ")  # 黑子最后一步
                    elif board_state[i, j] == -1:
                        print(" ○", end=" ")  # 白子最后一步
                else:
                    if board_state[i, j] == 1:
                        print(" ◉", end=" ")  # 黑子
                    elif board_state[i, j] == -1:
                        print(" ◯", end=" ")  # 白子
                    else:
                        print(" ·", end=" ")  # 空位
            print()
        print()

    def play(self):
        """开始人机对战"""
        # 重置环境
        obs, info = self.env.reset()
        board_state = obs
        last_move_loc = None
        done = False
        step = 0

        # 打印初始棋盘（终端模式）
        if self.mode == "terminal":
            print("游戏开始！")
            self._print_board(board_state)

        while not done:
            current_player_id = self.env.current_player

            # 确定当前玩家
            if current_player_id == self.human_id:
                player_name = "人类玩家"
                player_symbol = "黑子" if self.human_id == 1 else "白子"
                current_agent = self.human_player
            else:
                player_name = "AI"
                player_symbol = "黑子" if self.ai_id == 1 else "白子"
                current_agent = self.ai_player

            # 渲染（GUI模式）
            if self.mode == "gui":
                self.env.render()

            # 显示当前回合信息
            if self.mode == "terminal":
                print(f"\n{'='*40}")
                print(f"第 {step + 1} 步 - {player_name}({player_symbol})的回合")
                print(f"{'='*40}")

            # 获取合法动作掩码
            valid_actions_mask = self._get_valid_actions_mask(board_state)

            # 选择动作
            if current_player_id == self.human_id:
                # 人类玩家行动
                action = current_agent.take_action(None, valid_actions_mask)
            else:
                # AI行动
                print("AI正在思考..." if self.mode == "terminal" else "", end="")
                # MCTS Agent 需要不同的参数
                action, _ = current_agent.take_action(
                    board_state, current_player_id, last_move_loc
                )

            # 执行动作
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated

            # 更新状态
            board_state = next_obs
            last_move_loc = self.env.action_to_location[action]
            row, col = last_move_loc

            # 显示落子信息
            if self.mode == "terminal":
                print(f"{player_name} 落子于: ({row}, {col})")
                self._print_board(board_state, last_move_loc)
            else:
                # GUI模式渲染
                self.env.render()

            step += 1

            # 检查游戏结束
            if done:
                winner = info.get("winner")
                self._display_result(winner)
                break

        # 等待用户关闭窗口（GUI模式）
        if self.mode == "gui":
            self._wait_for_close()

    def _display_result(self, winner):
        """显示游戏结果"""
        print(f"\n{'='*60}")
        if winner is None:
            print("游戏结果: 平局！")
        elif winner == self.human_id:
            print("🎉 恭喜！你赢了！")
        else:
            print("😔 很遗憾，AI获胜！")
        print(f"{'='*60}\n")

        if self.mode == "gui":
            # GUI模式显示结果文本
            import pygame

            font = pygame.font.Font(None, 48)
            if winner == self.human_id:
                text = "You Win!"
                color = (0, 200, 0)
            elif winner is None:
                text = "Draw!"
                color = (100, 100, 100)
            else:
                text = "AI Wins!"
                color = (200, 0, 0)

            text_surface = font.render(text, True, color)
            text_rect = text_surface.get_rect(
                center=(self.env.screen_size // 2, self.env.screen_size // 2)
            )

            # 半透明背景
            overlay = pygame.Surface((self.env.screen_size, self.env.screen_size))
            overlay.set_alpha(200)
            overlay.fill((255, 255, 255))
            self.env.window.blit(overlay, (0, 0))
            self.env.window.blit(text_surface, text_rect)
            pygame.display.flip()

    def _wait_for_close(self):
        """等待用户关闭窗口"""
        print("点击窗口关闭按钮退出...")
        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = False
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(
        description="五子棋人机对战",
        epilog="示例: python human_vs_ai.py --board_size 9 --mode gui  # 9x9棋盘"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="../models/mcts_9.0.2.pth",
        help="AI模型文件路径（默认: mcts_9.0.2.pth）",
    )
    parser.add_argument(
        "--board_size", 
        type=int, 
        default=9, 
        help="棋盘大小，必须与模型训练时一致（默认9x9，mcts_9.0.2.pth使用9x9）"
    )
    parser.add_argument(
        "--win_len", type=int, default=5, help="获胜所需连子数（默认5）"
    )
    parser.add_argument(
        "--human_first",
        action="store_true",
        default=True,
        help="人类是否先手（默认先手）",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["gui", "terminal"],
        default="gui",
        help="交互模式：gui(图形界面) 或 terminal(命令行)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="计算设备：cuda 或 cpu",
    )
    parser.add_argument(
        "--mcts_simulations", type=int, default=800, help="MCTS每步模拟次数（默认800）"
    )
    parser.add_argument(
        "--mcts_c_puct", type=float, default=5.0, help="MCTS探索系数（默认5.0）"
    )
    parser.add_argument(
        "--mcts_tau",
        type=float,
        default=1e-3,
        help="MCTS温度参数（默认1e-3，值越小越确定性）",
    )

    args = parser.parse_args()

    # 创建并开始游戏
    game = HumanVsAI(
        model_path=args.model_path,
        board_size=args.board_size,
        win_len=args.win_len,
        human_first=args.human_first,
        mode=args.mode,
        device=args.device,
        mcts_simulations=args.mcts_simulations,
        mcts_c_puct=args.mcts_c_puct,
        mcts_tau=args.mcts_tau,
    )

    try:
        game.play()
    except KeyboardInterrupt:
        print("\n游戏被中断。")
        sys.exit(0)


if __name__ == "__main__":
    main()
