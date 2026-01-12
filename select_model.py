#!/usr/bin/env python3
"""
模型选择器 - 显示所有可用模型并让用户选择

使用方法：
    python select_model.py
"""

import os
import sys


def list_available_models(models_dir="../models"):
    """列出所有可用的模型文件"""
    if not os.path.exists(models_dir):
        print(f"错误: 模型目录不存在: {models_dir}")
        return []
    
    model_files = [f for f in os.listdir(models_dir) if f.endswith('.pth')]
    model_files.sort()
    return model_files


def get_model_info(model_name):
    """获取模型的简要信息"""
    if "episode" in model_name:
        episode = model_name.split("episode_")[-1].replace(".pth", "")
        return f"训练轮次 {episode}"
    elif "mcts_9.0.2.pth" == model_name:
        return "主模型（推荐）"
    else:
        return "标准模型"


def main():
    print("=" * 60)
    print("五子棋AI模型选择器")
    print("=" * 60)
    print()
    
    models = list_available_models()
    
    if not models:
        print("未找到可用的模型文件。")
        sys.exit(1)
    
    print(f"找到 {len(models)} 个可用模型:\n")
    
    for idx, model in enumerate(models, 1):
        info = get_model_info(model)
        size = os.path.getsize(f"../models/{model}") / 1024  # KB
        print(f"{idx}. {model:<35} [{info}] ({size:.1f} KB)")
    
    print()
    print("=" * 60)
    
    while True:
        try:
            choice = input(f"\n请选择模型 (1-{len(models)}) 或按 Enter 使用默认模型: ").strip()
            
            if choice == "":
                # 默认选择 mcts_9.0.2.pth
                default_model = "mcts_9.0.2.pth"
                if default_model in models:
                    selected = default_model
                else:
                    selected = models[0]
                print(f"✓ 使用默认模型: {selected}")
                break
            
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(models):
                selected = models[choice_idx]
                print(f"✓ 已选择: {selected}")
                break
            else:
                print(f"❌ 请输入 1 到 {len(models)} 之间的数字")
        except ValueError:
            print("❌ 输入无效，请输入数字")
        except KeyboardInterrupt:
            print("\n\n已取消")
            sys.exit(0)
    
    print()
    print("=" * 60)
    print("启动命令:")
    print("=" * 60)
    print()
    print(f"# GUI模式")
    print(f"python human_vs_ai.py --model_path ../models/{selected} --mode gui")
    print()
    print(f"# 终端模式")
    print(f"python human_vs_ai.py --model_path ../models/{selected} --mode terminal")
    print()
    print("=" * 60)
    
    # 询问是否立即启动
    print()
    launch = input("是否立即启动游戏? (y/n): ").strip().lower()
    
    if launch == 'y':
        mode = input("选择模式 (gui/terminal, 默认gui): ").strip().lower()
        if mode not in ['gui', 'terminal']:
            mode = 'gui'
        
        import subprocess
        cmd = [
            sys.executable,
            "human_vs_ai.py",
            "--model_path", f"../models/{selected}",
            "--mode", mode,
            "--human_first"
        ]
        print(f"\n启动游戏: {' '.join(cmd)}\n")
        subprocess.run(cmd)


if __name__ == '__main__':
    main()
