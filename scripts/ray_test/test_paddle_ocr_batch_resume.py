"""批量 OCR 推理脚本 - 支持断点恢复和批处理"""
import sys
import ray
import json
import argparse
import logging
from pathlib import Path
from typing import List, Set, Dict
import time

# 添加项目根目录到 Python 路径
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from src.ray_app.actors.paddleocr_actor import PaddleOCRActor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BATCH_SIZE = 1_000_000  # 每批处理 100 万条


class BatchMetadata:
    """批次元数据管理"""
    
    def __init__(self, meta_file: Path):
        self.meta_file = meta_file
        self.meta_data = self._load_or_create()
    
    def _load_or_create(self) -> Dict:
        """加载或创建元数据文件"""
        if self.meta_file.exists():
            with open(self.meta_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            return {
                "total_batches": 0,
                "current_batch": 0,
                "completed_batches": [],
                "total_images": 0,
                "processed_images": 0,
                "start_time": time.time()
            }
    
    def save(self):
        """保存元数据"""
        self.meta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.meta_file, 'w', encoding='utf-8') as f:
            json.dump(self.meta_data, f, indent=2, ensure_ascii=False)
    
    def mark_batch_completed(self, batch_id: int):
        """标记批次完成"""
        if batch_id not in self.meta_data["completed_batches"]:
            self.meta_data["completed_batches"].append(batch_id)
            self.meta_data["current_batch"] = batch_id + 1
            self.save()
    
    def is_batch_completed(self, batch_id: int) -> bool:
        """检查批次是否已完成"""
        return batch_id in self.meta_data["completed_batches"]


def read_images_from_jsonl(jsonl_file: Path, image_field: str = "image_path") -> List[str]:
    """
    从 JSONL 文件中读取图片路径
    
    Args:
        jsonl_file: JSONL 文件路径
        image_field: 图片路径字段名
        
    Returns:
        图片路径列表
    """
    logger.info(f"Reading image paths from: {jsonl_file}")
    image_paths = []
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                image_path = data.get(image_field)
                if image_path:
                    image_paths.append(image_path)
                else:
                    logger.warning(f"Line {line_num}: No '{image_field}' field found")
            except json.JSONDecodeError as e:
                logger.error(f"Line {line_num}: Invalid JSON - {e}")
    
    logger.info(f"Loaded {len(image_paths)} image paths")
    return image_paths


def get_processed_images_from_actor_jsonls(output_dir: Path, num_actors: int) -> Set[str]:
    """
    从各个 Actor 的 jsonl 文件中获取已处理的图片路径
    
    Args:
        output_dir: 输出目录
        num_actors: Actor 数量
        
    Returns:
        已处理图片路径的集合
    """
    processed_images = set()
    
    for actor_id in range(num_actors):
        actor_jsonl = output_dir / f"actor_{actor_id}.jsonl"
        if not actor_jsonl.exists():
            continue
        
        with open(actor_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    original_image = data.get("original_image")
                    if original_image:
                        processed_images.add(original_image)
                except json.JSONDecodeError:
                    continue
    
    logger.info(f"Found {len(processed_images)} already processed images from actor jsonl files")
    return processed_images


def create_batches(image_paths: List[str], batch_size: int) -> List[List[str]]:
    """
    将图片列表分批
    
    Args:
        image_paths: 图片路径列表
        batch_size: 每批大小
        
    Returns:
        批次列表
    """
    batches = []
    for i in range(0, len(image_paths), batch_size):
        batches.append(image_paths[i:i + batch_size])
    return batches


def process_batch(
    batch_images: List[str],
    batch_id: int,
    actors: List,
    output_dir: Path,
    processed_images: Set[str],
    save_image: bool,
    save_json: bool
) -> Dict:
    """
    处理一个批次
    
    Args:
        batch_images: 批次图片列表
        batch_id: 批次 ID
        actors: Actor 列表
        output_dir: 输出目录
        processed_images: 已处理图片集合
        save_image: 是否保存图片
        save_json: 是否保存 JSON
        
    Returns:
        处理结果统计
    """
    logger.info("=" * 60)
    logger.info(f"Processing Batch {batch_id}")
    logger.info(f"  Total images in batch: {len(batch_images)}")
    
    # 过滤已处理的图片
    images_to_process = [img for img in batch_images if img not in processed_images]
    already_processed = len(batch_images) - len(images_to_process)
    
    logger.info(f"  Already processed: {already_processed}")
    logger.info(f"  Need to process: {len(images_to_process)}")
    logger.info("=" * 60)
    
    if not images_to_process:
        logger.info("All images in this batch are already processed, skipping...")
        return {
            "total": len(batch_images),
            "skipped": already_processed,
            "success": 0,
            "failed": 0
        }
    
    batch_start_time = time.time()
    
    # 提交任务到 Actor（轮询分配）
    tasks = []
    for idx, image_path in enumerate(images_to_process):
        # 检查图片是否存在
        if not Path(image_path).exists():
            logger.warning(f"Image not found: {image_path}, skipping")
            continue
        
        # 选择 Actor（轮询分配）
        actor = actors[idx % len(actors)]
        
        # 提交推理任务
        task = actor.infer.remote(
            image_path=str(image_path),
            output_dir=str(output_dir),
            save_image=save_image,
            save_json=save_json
        )
        tasks.append((str(image_path), task))
    
    logger.info(f"Submitted {len(tasks)} OCR inference tasks")
    
    # 等待所有任务完成
    success_count = 0
    fail_count = 0
    
    for idx, (image_path, task) in enumerate(tasks):
        try:
            if (idx + 1) % 1000 == 0:
                logger.info(f"  Progress: {idx + 1}/{len(tasks)} ({(idx + 1) / len(tasks) * 100:.1f}%)")
            
            result = ray.get(task)
            
            if result is None:
                fail_count += 1
            elif isinstance(result, dict) and result.get("success"):
                success_count += 1
                processed_images.add(image_path)  # 添加到已处理集合
            else:
                fail_count += 1
        except Exception as e:
            fail_count += 1
            logger.error(f"Error processing {Path(image_path).name}: {e}")
    
    batch_time = time.time() - batch_start_time
    
    logger.info("=" * 60)
    logger.info(f"Batch {batch_id} Summary:")
    logger.info(f"  Skipped (already processed): {already_processed}")
    logger.info(f"  Successfully processed: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Batch processing time: {batch_time:.2f} seconds")
    logger.info(f"  Average time per image: {batch_time / len(tasks):.2f} seconds")
    logger.info("=" * 60)
    
    return {
        "total": len(batch_images),
        "skipped": already_processed,
        "success": success_count,
        "failed": fail_count,
        "batch_time": batch_time
    }


def main():
    parser = argparse.ArgumentParser(description="批量 OCR 推理 - 支持断点恢复和批处理")
    parser.add_argument(
        "--input_jsonl",
        type=str,
        required=True,
        help="输入 JSONL 文件路径（包含图片路径）"
    )
    parser.add_argument(
        "--image_field",
        type=str,
        default="images",
        help="JSONL 中图片路径的字段名（默认：image_path）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录路径"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help=f"每批处理的图片数量（默认：{BATCH_SIZE:,}）"
    )
    parser.add_argument(
        "--start_batch",
        type=int,
        default=None,
        help="指定从第几个 batch 开始（用于手动恢复，默认：自动从 meta 文件恢复）"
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
        default=False,
        help="是否保存标注后的图片（默认：False）"
    )
    parser.add_argument(
        "--save_json",
        action="store_true",
        default=True,
        help="是否保存 JSON 结果（默认：False）"
    )
    
    args = parser.parse_args()
    
    # 初始化路径
    input_jsonl = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化元数据
    meta_file = output_dir / "batch_metadata.json"
    metadata = BatchMetadata(meta_file)
    
    # 读取图片路径
    logger.info("=" * 60)
    logger.info("Step 1: Loading image paths from JSONL")
    logger.info("=" * 60)
    
    if not input_jsonl.exists():
        logger.error(f"Input JSONL file not found: {input_jsonl}")
        return
    
    image_paths = read_images_from_jsonl(input_jsonl, args.image_field)
    
    if not image_paths:
        logger.error("No image paths found in JSONL file")
        return
    
    # 创建批次
    batches = create_batches(image_paths, args.batch_size)
    metadata.meta_data["total_batches"] = len(batches)
    metadata.meta_data["total_images"] = len(image_paths)
    metadata.save()
    
    logger.info(f"Total images: {len(image_paths):,}")
    logger.info(f"Batch size: {args.batch_size:,}")
    logger.info(f"Total batches: {len(batches)}")
    
    # 确定起始 batch
    if args.start_batch is not None:
        start_batch = args.start_batch
        logger.info(f"Manually starting from batch {start_batch}")
    else:
        start_batch = metadata.meta_data["current_batch"]
        logger.info(f"Resuming from batch {start_batch} (from metadata)")
    
    # 初始化 Ray
    logger.info("=" * 60)
    logger.info("Step 2: Initializing Ray and Actors")
    logger.info("=" * 60)
    
    ray.init()
    logger.info("Ray initialized successfully")
    
    # 创建 Actors
    actors = []
    for i in range(args.num_actors):
        logger.info(f"Creating Actor {i+1}/{args.num_actors}...")
        actor = PaddleOCRActor.remote(
            paddlex_config=args.paddlex_config,
            device=args.device,
            paddlex_home=args.paddlex_home,
            actor_id=i,
            jsonl_output_dir=str(output_dir)
        )
        actors.append(actor)
    
    logger.info(f"Created {args.num_actors} actors")
    
    # 获取已处理的图片
    logger.info("=" * 60)
    logger.info("Step 3: Checking already processed images")
    logger.info("=" * 60)
    
    processed_images = get_processed_images_from_actor_jsonls(output_dir, args.num_actors)
    
    # 处理批次
    logger.info("=" * 60)
    logger.info("Step 4: Processing batches")
    logger.info("=" * 60)
    
    total_start_time = time.time()
    total_stats = {
        "total_skipped": 0,
        "total_success": 0,
        "total_failed": 0
    }
    
    for batch_id in range(start_batch, len(batches)):
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Starting Batch {batch_id}/{len(batches) - 1}")
        logger.info(f"{'=' * 60}\n")
        
        # 处理批次
        batch_stats = process_batch(
            batches[batch_id],
            batch_id,
            actors,
            output_dir,
            processed_images,
            args.save_image,
            args.save_json
        )
        
        # 更新统计
        total_stats["total_skipped"] += batch_stats["skipped"]
        total_stats["total_success"] += batch_stats["success"]
        total_stats["total_failed"] += batch_stats["failed"]
        
        # 标记批次完成
        metadata.mark_batch_completed(batch_id)
        metadata.meta_data["processed_images"] = (
            total_stats["total_skipped"] + 
            total_stats["total_success"]
        )
        metadata.save()
        
        logger.info(f"\nBatch {batch_id} completed and marked in metadata\n")
    
    total_time = time.time() - total_start_time
    
    # 打印最终统计
    logger.info("=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total images: {len(image_paths):,}")
    logger.info(f"Total batches processed: {len(batches) - start_batch}")
    logger.info(f"Skipped (already processed): {total_stats['total_skipped']:,}")
    logger.info(f"Successfully processed: {total_stats['total_success']:,}")
    logger.info(f"Failed: {total_stats['total_failed']:,}")
    logger.info(f"Total processing time: {total_time:.2f} seconds ({total_time / 3600:.2f} hours)")
    logger.info("=" * 60)
    
    # 关闭 Ray
    ray.shutdown()
    logger.info("Ray shutdown completed")


if __name__ == "__main__":
    main()

