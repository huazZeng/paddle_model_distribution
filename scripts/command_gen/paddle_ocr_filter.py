"""生成 PaddleOCR 批量处理命令的脚本
扫描指定目录下所有以 batch 开头的文件夹，为每个文件夹生成处理命令
"""
import json
import argparse
import logging
from pathlib import Path
from typing import List

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_commands(
    file_path: Path,
    output_path: Path,
    script_path: str,
    num_actors: int = 80,
    device: str = "gpu",
    user_tag: str = "zhz",
    project_root: str = "",
    python_path: str = "/opt/base/bin"
):
    """
    生成批量处理命令
    
    Args:
        file_path: 包含 batch 文件夹的目录路径
        output_path: 输出 JSONL 文件路径
        script_path: 要执行的 Python 脚本路径（相对于 project_root 或绝对路径）
        num_actors: Ray actors 数量
        device: 设备类型（gpu/cpu）
        user_tag: 用户标识，用于生成 task name
        project_root: 项目根目录
        python_path: Python 环境路径
    """
    logger.info(f"Scanning directory: {file_path}")
    
    # 找到所有以 batch 开头的文件夹
    batch_dirs = []
    for item in file_path.iterdir():
        if item.is_dir() and item.name.startswith('batch'):
            batch_dirs.append(item)
    
    if not batch_dirs:
        logger.warning(f"No directories starting with 'batch' found in {file_path}")
        return
    
    # 按名称排序
    batch_dirs.sort(key=lambda x: x.name)
    
    logger.info(f"Found {len(batch_dirs)} batch directories")
    
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 生成命令
    commands = []
    for idx, batch_dir in enumerate(batch_dirs, 1):
        # 生成 task name
        task_name = f"task-{idx:03d}--{user_tag}"
        
        # 构建脚本完整路径
        if Path(script_path).is_absolute():
            full_script_path = script_path
        else:
            full_script_path = str(Path(project_root) / script_path)
        
        # 构建命令：环境变量命令用 && 连接，python 命令和参数用空格连接
        env_commands = [
            f"export PATH={python_path}:$PATH",
            "which python",
            f"cd {project_root}"
        ]
        env_part = " && ".join(env_commands)
        python_part = f"python {full_script_path} --input_dir {batch_dir} --num_actors {num_actors} --device {device}"
        command = f"{env_part} && {python_part} "
        
        commands.append({
            "name": task_name,
            "command": command
        })
        
        logger.debug(f"Generated command for {batch_dir.name}: {task_name}")
    
    # 写入输出文件
    with open(output_path, 'w', encoding='utf-8') as f:
        for cmd in commands:
            f.write(json.dumps(cmd, ensure_ascii=False) + '\n')
    
    logger.info(f"Generated {len(commands)} commands")
    logger.info(f"Output file: {output_path}")
    
    # 打印前几个命令作为示例
    if commands:
        logger.info("\nFirst command example:")
        logger.info(json.dumps(commands[0], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(
        description="生成 PaddleOCR 批量处理命令，扫描指定目录下所有以 batch 开头的文件夹"
    )
    parser.add_argument(
        "--file_path",
        type=str,
        required=True,
        help="包含 batch 文件夹的目录路径"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="输出 JSONL 文件路径"
    )
    parser.add_argument(
        "--script_path",
        type=str,
        default="scripts/ray_test/paddle_ocr_label_filter.py",
        help="要执行的 Python 脚本路径（相对于 project_root 或绝对路径）"
    )
    parser.add_argument(
        "--num_actors",
        type=int,
        default=80,
        help="Ray actors 数量（默认：80）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="设备类型（默认：gpu）"
    )
    parser.add_argument(
        "--user_tag",
        type=str,
        default="zhz",
        help="用户标识，用于生成 task name（默认：zhz）"
    )
    parser.add_argument(
        "--project_root",
        type=str,
        default="/inspire/hdd/project/video-understanding/public/personal/hzzeng/workspace/Video_ocr/video_ocr_pipeline",
        help="项目根目录路径"
    )
    parser.add_argument(
        "--python_path",
        type=str,
        default="/opt/base/bin",
        help="Python 环境路径（默认：/opt/base/bin）"
    )
    
    args = parser.parse_args()
    
    file_path = Path(args.file_path)
    output_path = Path(args.output_path)
    
    if not file_path.exists():
        logger.error(f"File path not found: {file_path}")
        return
    
    if not file_path.is_dir():
        logger.error(f"File path is not a directory: {file_path}")
        return
    
    generate_commands(
        file_path=file_path,
        output_path=output_path,
        script_path=args.script_path,
        num_actors=args.num_actors,
        device=args.device,
        user_tag=args.user_tag,
        project_root=args.project_root,
        python_path=args.python_path
    )


if __name__ == "__main__":
    main()

