"""
可视化 PolicyValueNet 的网络架构与各层维度信息
"""

import os
import sys

import torch
import torch.nn as nn

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from agents.net import PolicyValueNet


class LayerHookManager:
    """
    使用 forward hook 捕获每一层的输入和输出维度
    """

    def __init__(self):
        self.layer_info = {}
        self.hooks = []

    def register_hook(self, module, name):
        """为模块注册 hook"""

        def hook_fn(module, input, output):
            input_shape = [x.shape if isinstance(x, torch.Tensor) else x for x in input]
            output_shape = output.shape if isinstance(output, torch.Tensor) else output

            self.layer_info[name] = {"input": input_shape, "output": output_shape}

        handle = module.register_forward_hook(hook_fn)
        self.hooks.append(handle)

    def remove_hooks(self):
        """移除所有 hook"""
        for handle in self.hooks:
            handle.remove()

    def print_info(self):
        """打印层信息"""
        print("\n" + "=" * 100)
        print("网络各层维度信息")
        print("=" * 100)

        for name, info in self.layer_info.items():
            input_shape = info["input"][0] if info["input"] else "N/A"
            output_shape = info["output"]
            print(
                f"\n{name:30} | 输入: {str(input_shape):40} | 输出: {str(output_shape):40}"
            )

        print("\n" + "=" * 100 + "\n")


def count_parameters(model):
    """统计网络参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return total_params, trainable_params


def print_model_summary(model, board_size):
    """打印模型摘要"""
    print("\n" + "=" * 100)
    print(f"PolicyValueNet 模型摘要 (board_size={board_size})")
    print("=" * 100)

    action_dim = board_size * board_size
    num_channels = 4

    print(f"\n基本信息:")
    print(f"  棋盘尺寸:       {board_size} × {board_size}")
    print(f"  输入通道数:     {num_channels}")
    print(f"  动作维度:       {action_dim}")

    total_params, trainable_params = count_parameters(model)
    print(f"\n参数统计:")
    print(f"  总参数量:       {total_params:,}")
    print(f"  可训练参数:     {trainable_params:,}")

    print(f"\n网络结构:")
    print(f"  共享卷积主干:   conv1(4→32) → conv2(32→64) → conv3(64→128)")
    print(
        f"  策略分支:       act_conv1(128→4) → flatten → act_fc1(4*action_dim→action_dim) → log_softmax"
    )
    print(
        f"  价值分支:       val_conv1(128→2) → flatten → val_fc1(2*action_dim→64) → val_fc2(64→1) → tanh"
    )

    print("\n" + "=" * 100 + "\n")


def test_net_architecture_dimension():
    """测试网络维度"""
    print("\n" + "#" * 100)
    print("# 开始测试 PolicyValueNet 网络架构")
    print("#" * 100)

    for board_size in [9, 15]:
        print(f"\n\n{'='*100}")
        print(f"测试 board_size = {board_size}")
        print(f"{'='*100}")

        # 创建模型
        model = PolicyValueNet(board_size=board_size, num_channels=4)
        model.eval()

        # 打印模型摘要
        print_model_summary(model, board_size)

        # 注册 hook
        hook_manager = LayerHookManager()

        # 共享主干
        hook_manager.register_hook(model.conv1, "conv1")
        hook_manager.register_hook(model.conv2, "conv2")
        hook_manager.register_hook(model.conv3, "conv3")

        # 策略分支
        hook_manager.register_hook(model.act_conv1, "act_conv1")
        hook_manager.register_hook(model.act_fc1, "act_fc1")

        # 价值分支
        hook_manager.register_hook(model.val_conv1, "val_conv1")
        hook_manager.register_hook(model.val_fc1, "val_fc1")
        hook_manager.register_hook(model.val_fc2, "val_fc2")

        # 创建输入张量
        batch_size = 2
        input_tensor = torch.randn(batch_size, 4, board_size, board_size)

        # 前向传播
        with torch.no_grad():
            policy, value = model(input_tensor)

        # 打印各层信息
        hook_manager.print_info()

        # 验证输出
        print("输出验证:")
        print(f"  策略输出形状: {policy.shape}")
        print(f"  价值输出形状: {value.shape}")
        print(f"  预期策略形状: ({batch_size}, {board_size*board_size})")
        print(f"  预期价值形状: ({batch_size}, 1)")

        assert policy.shape == (
            batch_size,
            board_size * board_size,
        ), "策略输出形状不匹配"
        assert value.shape == (batch_size, 1), "价值输出形状不匹配"

        # 验证输出范围
        policy_sum = policy.exp().sum(dim=1)  # 验证 log_softmax 的指数和为 1
        assert torch.allclose(
            policy_sum, torch.ones(batch_size), atol=1e-5
        ), "策略概率和应为 1"

        value_range_ok = (value >= -1) & (value <= 1)
        assert value_range_ok.all(), "价值应在 [-1, 1] 范围内"

        print("\n✓ 所有验证通过！\n")

        # 移除 hook
        hook_manager.remove_hooks()

    print("#" * 100)
    print("# 网络架构测试完成")
    print("#" * 100 + "\n")


def visualize_layer_flow():
    """可视化数据流向"""
    print("\n" + "=" * 100)
    print("数据流向图（以 board_size=15 为例）")
    print("=" * 100)

    flow = """
    输入：(batch_size=2, channels=4, height=15, width=15)
         └─ (2, 4, 15, 15)
    
    共享卷积主干：
    ├─ conv1 (in: 4, out: 32, kernel: 3×3, padding: 1)
    │  └─ (2, 32, 15, 15)
    ├─ conv2 (in: 32, out: 64, kernel: 3×3, padding: 1)
    │  └─ (2, 64, 15, 15)
    ├─ conv3 (in: 64, out: 128, kernel: 3×3, padding: 1)
    │  └─ (2, 128, 15, 15)
    
    分支 1 - 策略分支：                分支 2 - 价值分支：
    ├─ act_conv1 (128→4, 1×1)         ├─ val_conv1 (128→2, 1×1)
    │  └─ (2, 4, 15, 15)               │  └─ (2, 2, 15, 15)
    ├─ flatten                         ├─ flatten
    │  └─ (2, 4×15×15)                 │  └─ (2, 2×15×15)
    │  └─ (2, 900)                     │  └─ (2, 450)
    ├─ act_fc1 (900→225)              ├─ val_fc1 (450→64)
    │  └─ (2, 225)                     │  └─ (2, 64)
    ├─ log_softmax                     ├─ ReLU
    │  └─ (2, 225) [策略分布]          │  └─ (2, 64)
    │                                   ├─ val_fc2 (64→1)
    │                                   │  └─ (2, 1)
    │                                   ├─ tanh
    │                                   │  └─ (2, 1) [价值估计]
    
    最终输出：
    ├─ 策略：(2, 225) - 每个动作的概率分布
    └─ 价值：(2, 1) - 当前状态的价值评估，范围 [-1, 1]
    """

    print(flow)
    print("=" * 100 + "\n")


if __name__ == "__main__":
    print("\n")
    print("*" * 100)
    print("*" + " " * 98 + "*")
    print("*" + "  PolicyValueNet 网络架构与维度可视化".center(98) + "*")
    print("*" + " " * 98 + "*")
    print("*" * 100)

    # 数据流向图
    visualize_layer_flow()

    # 测试维度
    test_net_architecture_dimension()

    print("所有测试完成！")
