"""批量 OCR 推理测试脚本 - 使用 Ray Actor 递归处理目录下所有图片文件"""
import sys
import ray
import argparse
import logging
from pathlib import Path
from typing import List
import time

# 添加项目根目录到 Python 路径
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from src.ray_app.actors.paddleocr_actor import PaddleOCRActor

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def find_image_files(directory: Path) -> List[Path]:
    """
    递归查找目录下所有图片文件（PNG、JPG、JPEG）
    
    Args:
        directory: 目录路径
        
    Returns:
        图片文件路径列表（已排序）
    """
    image_files = []
    # 递归查找所有支持的图片格式
    image_files.extend(directory.rglob("*.png"))
    image_files.extend(directory.rglob("*.jpg"))
    image_files.extend(directory.rglob("*.jpeg"))
    image_files.extend(directory.rglob("*.PNG"))
    image_files.extend(directory.rglob("*.JPG"))
    image_files.extend(directory.rglob("*.JPEG"))
    return sorted(image_files)


def main():
    parser = argparse.ArgumentParser(description="使用 Ray Actor 递归批量处理图片文件进行 OCR 推理")
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入目录路径（递归查找所有图片文件）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录路径"
    )
    parser.add_argument(
        "--num_actors",
        type=int,
        default=10,
        help="Actor 数量（默认：10）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="设备类型（默认：gpu）"
    )
    parser.add_argument(
        "--paddlex_config",
        type=str,
        default=None,
        help="PaddleOCR 配置文件路径（可选）"
    )
    parser.add_argument(
        "--paddlex_home",
        type=str,
        default=None,
        help="PADDLEX_HOME 环境变量路径（可选）"
    )
    parser.add_argument(
        "--save_image",
        action="store_true",
        default=True,
        help="是否保存标注后的图片（默认：True）"
    )
    parser.add_argument(
        "--save_json",
        action="store_true",
        default=True,
        help="是否保存 JSON 结果（默认：True）"
    )
    
    args = parser.parse_args()
    
    # 初始化 Ray
    logger.debug("Initializing Ray...")
    ray.init()
    logger.debug("Ray initialized successfully")
    
    # 查找所有 PNG 文件
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.debug(f"Input directory does not exist: {input_dir}")
        return
    
    logger.debug(f"Recursively searching for image files in: {input_dir}")
    image_files = find_image_files(input_dir)
    logger.debug(f"Found {len(image_files)} image files")
    
    if not image_files:
        logger.debug("No image files found, exiting")
        return
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 步骤1: 部署所有 Actor 到 Ray
    logger.debug(f"Deploying {args.num_actors} PaddleOCR Actor(s) to Ray...")
    start_time = time.time()
    
    actors = []
    actor_jsonl_files = {}  # 记录每个 Actor 的 jsonl 文件路径
    for i in range(args.num_actors):
        logger.debug(f"Creating Actor {i+1}/{args.num_actors}...")
        actor = PaddleOCRActor.remote(
            paddlex_config=args.paddlex_config,
            device=args.device,
            paddlex_home=args.paddlex_home,
            actor_id=i,  # 传入 Actor ID，确保每个 Actor 有唯一的标识
            jsonl_output_dir=str(output_dir)  # jsonl 文件保存到输出目录
        )
        actors.append(actor)
        # 记录预期的 jsonl 文件路径
        expected_jsonl_file = output_dir / f"actor_{i}.jsonl"
        actor_jsonl_files[i] = expected_jsonl_file
        logger.debug(f"  Actor {i} will write to: {expected_jsonl_file}")
    
    # Actor 创建是异步的，这里只是提交创建请求
    # 实际的初始化会在第一次调用 infer 时完成
    actor_deploy_time = time.time() - start_time
    logger.debug(f"All {args.num_actors} Actor creation requests submitted in {actor_deploy_time:.2f} seconds")
    logger.debug("Note: Actors will initialize when processing the first batch of images")
    logger.debug(f"Each Actor will write results to its own jsonl file in: {output_dir}")
    
    # 步骤2: 使用 Actor 对所有图片文件进行推理
    logger.debug(f"Starting OCR inference for {len(image_files)} image files...")
    inference_start_time = time.time()
    
    # 将图片路径分配给不同的 Actor（轮询分配）
    tasks = []
    for idx, image_path in enumerate(image_files):
        if not image_path.exists():
            logger.debug(f"Image not found: {image_path}, skipping")
            continue
        
        # 选择 Actor（轮询分配）
        actor = actors[idx % args.num_actors]
        
        # 提交推理任务，所有图片保存到同一个 output_dir
        task = actor.infer.remote(
            image_path=str(image_path),
            output_dir=str(output_dir),
            save_image=args.save_image,
            save_json=args.save_json
        )
        tasks.append((str(image_path), task))
    
    logger.debug(f"Submitted {len(tasks)} OCR inference tasks")
    
    # 等待所有任务完成并收集结果
    results = {}
    success_count = 0
    fail_count = 0
    
    for idx, (image_path, task) in enumerate(tasks):
        try:
            logger.debug(f"Processing [{idx+1}/{len(tasks)}]: {Path(image_path).name}")
            result = ray.get(task)
            
            # 检查结果是否为 None
            if result is None:
                fail_count += 1
                error_msg = "Actor returned None (possible initialization or inference error)"
                logger.debug(f"✗ Failed to process {Path(image_path).name}: {error_msg}")
                results[image_path] = {
                    "success": False,
                    "error": error_msg,
                    "image_path": image_path
                }
                continue
            
            results[image_path] = result
            if isinstance(result, dict) and result.get("success"):
                success_count += 1
                logger.debug(f"✓ Successfully processed: {Path(image_path).name}")
            else:
                fail_count += 1
                error_msg = result.get("error", "Unknown error") if isinstance(result, dict) else "Invalid result format"
                logger.debug(f"✗ Failed to process {Path(image_path).name}: {error_msg}")
        except Exception as e:
            fail_count += 1
            logger.debug(f"✗ Error processing {Path(image_path).name}: {e}")
            results[image_path] = {
                "success": False,
                "error": str(e),
                "image_path": image_path
            }
    
    inference_time = time.time() - inference_start_time
    total_time = time.time() - start_time
    
    # 打印统计信息
    logger.debug("=" * 60)
    logger.debug("Processing Summary:")
    logger.debug(f"  Total image files: {len(image_files)}")
    logger.debug(f"  Successfully processed: {success_count}")
    logger.debug(f"  Failed: {fail_count}")
    logger.debug(f"  Actor deployment time: {actor_deploy_time:.2f} seconds")
    logger.debug(f"  Inference time: {inference_time:.2f} seconds")
    logger.debug(f"  Total time: {total_time:.2f} seconds")
    logger.debug(f"  Average time per image: {inference_time/len(image_files):.2f} seconds")
    logger.debug("=" * 60)
    
    # 保存结果摘要
    summary_file = output_dir / "processing_summary.txt"
    with open(summary_file, "w", encoding="utf-8") as f:
        f.write("OCR Processing Summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total image files: {len(image_files)}\n")
        f.write(f"Successfully processed: {success_count}\n")
        f.write(f"Failed: {fail_count}\n")
        f.write(f"Actor deployment time: {actor_deploy_time:.2f} seconds\n")
        f.write(f"Inference time: {inference_time:.2f} seconds\n")
        f.write(f"Total time: {total_time:.2f} seconds\n")
        f.write(f"Average time per image: {inference_time/len(image_files):.2f} seconds\n")
        f.write("\nFailed files:\n")
        for image_path, result in results.items():
            if not result.get("success"):
                f.write(f"  - {image_path}: {result.get('error', 'Unknown error')}\n")
    
    logger.debug(f"Summary saved to: {summary_file}")
    
    # 验证每个 Actor 的 jsonl 文件
    logger.debug("=" * 60)
    logger.debug("Jsonl Files Summary:")
    total_jsonl_lines = 0
    for actor_id, jsonl_file in actor_jsonl_files.items():
        if jsonl_file.exists():
            line_count = sum(1 for _ in open(jsonl_file, "r", encoding="utf-8"))
            total_jsonl_lines += line_count
            logger.debug(f"  Actor {actor_id}: {jsonl_file.name} - {line_count} lines")
        else:
            logger.debug(f"  Actor {actor_id}: {jsonl_file.name} - File not found")
    logger.debug(f"  Total lines in all jsonl files: {total_jsonl_lines}")
    logger.debug("=" * 60)
    
    # 关闭 Ray
    ray.shutdown()
    logger.debug("Ray shutdown completed")


if __name__ == "__main__":
    main()

        