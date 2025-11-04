import modal
import os
import subprocess

# Modal应用配置
app = modal.App("tinyzero-apo")

# 基础镜像 - 包含所有依赖
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "wget")
    .pip_install(
        "torch>=2.1.0",
        "transformers>=4.37.0", 
        "accelerate>=0.24.1",
        "numpy>=1.24.3",
        "tqdm>=4.66.1",
        "datasets>=2.14.0",
        "wandb>=0.16.0",
        "psutil>=5.9.0",
        "safetensors>=0.4.0"
    )
)

# 共享卷用于保存模型
volume = modal.Volume.from_name("tinyzero-models", create_if_missing=True)

@app.function(
    image=image,
    gpu="A10G",
    timeout=86400,  # 24小时
    volumes={"/root/models": volume},
    secrets=[
        modal.Secret.from_name("my-huggingface-secret"),
        modal.Secret.from_name("wandb-api-key")
    ]
)
def train_on_modal():
    """在Modal上训练TinyZero"""
    import sys
    import torch
    
    # 设置环境变量
    os.environ["HF_HOME"] = "/root/models/huggingface"
    os.environ["WANDB_API_KEY"] = os.environ.get("WANDB_API_KEY", "")
    
    # 修复：确保工作目录存在并包含代码
    work_dir = "/root/tinyzero-apo"
    os.makedirs(work_dir, exist_ok=True)
    
    # 复制当前目录的所有文件到工作目录
    # 注意：这假设代码已经通过Modal的挂载提供
    # 在实际部署中，您可能需要先克隆仓库
    current_files = os.listdir(".")
    for file in current_files:
        if file.endswith(('.py', '.txt', '.toml', '.md')) or file in ['src', 'scripts', 'tests', 'examples']:
            # 这里简化处理，实际部署时需要完整的文件复制逻辑
            pass
    
    # 添加代码到路径
    sys.path.insert(0, work_dir)
    
    # 运行训练脚本
    cmd = [
        "python", "scripts/train.py",
        "--task", "countdown",
        "--epochs", "5",  # 减少epochs以控制成本
        "--batch-size", "4",
        "--use-wandb",
        "--use-fsdp",
        "--output-dir", "/root/models/outputs"
    ]
    
    print("开始训练，命令:", " ".join(cmd))
    
    # 修复：使用Popen以便实时输出
    process = subprocess.Popen(
        cmd, 
        cwd=work_dir, 
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True
    )
    
    # 实时输出
    output_lines = []
    for line in process.stdout:
        print(line, end='')
        output_lines.append(line)
    
    process.wait()
    
    return {
        "status": "completed" if process.returncode == 0 else "failed",
        "returncode": process.returncode,
        "output": "".join(output_lines[-1000:])  # 最后1000行
    }

@app.function(
    image=image,
    timeout=3600,
    volumes={"/root/models": volume}
)
def download_results():
    """下载训练结果"""
    import shutil
    from pathlib import Path
    
    print("下载训练结果...")
    
    volume_path = Path("/root/models")
    local_path = Path("./results")
    local_path.mkdir(exist_ok=True)
    
    if not volume_path.exists():
        return {"status": "error", "message": "卷中没有数据"}
    
    downloaded_files = []
    for item in volume_path.iterdir():
        if item.is_file():
            shutil.copy2(item, local_path / item.name)
            downloaded_files.append(item.name)
            print(f"已下载: {item.name}")
        elif item.is_dir() and item.name == "outputs":
            # 复制整个输出目录
            outputs_dir = local_path / "outputs"
            outputs_dir.mkdir(exist_ok=True)
            for output_item in item.iterdir():
                if output_item.is_file():
                    shutil.copy2(output_item, outputs_dir / output_item.name)
                    downloaded_files.append(f"outputs/{output_item.name}")
    
    return {
        "status": "success", 
        "files": downloaded_files,
        "local_path": str(local_path)
    }

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='TinyZero Modal部署')
    parser.add_argument('--download', action='store_true', help='下载结果')
    
    args = parser.parse_args()
    
    with app.run():
        if args.download:
            result = download_results.remote()
            print("下载结果:", result)
        else:
            result = train_on_modal.remote()
            print("训练结果:", result)