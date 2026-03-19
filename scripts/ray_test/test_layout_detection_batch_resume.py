"""批量布局检测推理脚本 - 支持 PDF 输入、断点恢复和异步并发执行"""
import sys
import ray
import json
import argparse
import logging
from pathlib import Path
from typing import List, Set, Dict, Optional, Tuple
import time
from collections import defaultdict

# 添加项目根目录到 Python 路径
script_dir = Path(__file__).parent
project_root = script_dir.parent.parent
sys.path.insert(0, str(project_root))

from src.ray_app.actors.layout_detection_actor import LayoutDetectionActor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BATCH_SIZE = 1_000_000  # 每批处理的文件数
MAX_PENDING_TASKS = 100  # 最大待处理任务数（用于流式处理）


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
                "total_files": 0,
                "processed_files": 0,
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


def scan_pdf_files(input_dir: Path, recursive: bool = True) -> List[Path]:
    """
    扫描目录下的所有 PDF 文件
    
    Args:
        input_dir: 输入目录
        recursive: 是否递归扫描子目录
        
    Returns:
        PDF 文件路径列表
    """
    logger.info(f"Scanning PDF files in: {input_dir}")
    
    if recursive:
        pdf_files = list(input_dir.rglob("*.pdf")) + list(input_dir.rglob("*.PDF"))
    else:
        pdf_files = list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF"))
    
    # 去重并排序
    pdf_files = sorted(set(pdf_files))
    logger.info(f"Found {len(pdf_files)} PDF files")
    return pdf_files


def scan_image_files(input_dir: Path, recursive: bool = True) -> List[Path]:
    """
    扫描目录下的所有图片文件
    
    Args:
        input_dir: 输入目录
        recursive: 是否递归扫描子目录
        
    Returns:
        图片文件路径列表
    """
    logger.info(f"Scanning image files in: {input_dir}")
    
    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif", "*.webp"]
    image_files = []
    
    for ext in image_extensions:
        if recursive:
            image_files.extend(input_dir.rglob(ext))
            image_files.extend(input_dir.rglob(ext.upper()))
        else:
            image_files.extend(input_dir.glob(ext))
            image_files.extend(input_dir.glob(ext.upper()))
    
    # 去重并排序
    image_files = sorted(set(image_files))
    logger.info(f"Found {len(image_files)} image files")
    return image_files


def get_processed_files_from_actor_jsonls(output_dir: Path, num_actors: int) -> Set[str]:
    """
    从各个 Actor 的 jsonl 文件中获取已处理的文件路径
    
    Args:
        output_dir: 输出目录
        num_actors: Actor 数量
        
    Returns:
        已处理文件路径的集合
    """
    processed_files = set()
    
    for actor_id in range(num_actors):
        actor_jsonl = output_dir / f"layout_actor_{actor_id}.jsonl"
        if not actor_jsonl.exists():
            continue
        
        with open(actor_jsonl, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    original_file = data.get("original_image")
                    if original_file:
                        processed_files.add(original_file)
                except json.JSONDecodeError:
                    continue
    
    logger.info(f"Found {len(processed_files)} already processed files from actor jsonl files")
    return processed_files


def create_batches(file_paths: List[Path], batch_size: int) -> List[List[Path]]:
    """
    将文件列表分批
    
    Args:
        file_paths: 文件路径列表
        batch_size: 每批大小
        
    Returns:
        批次列表
    """
    batches = []
    for i in range(0, len(file_paths), batch_size):
        batches.append(file_paths[i:i + batch_size])
    return batches


def process_batch_streaming(
    batch_files: List[Path],
    batch_id: int,
    actors: List,
    output_dir: Path,
    processed_files: Set[str],
    save_image: bool,
    save_json: bool,
    batch_size_per_file: int = 1,
    layout_nms: bool = True,
    max_pending: int = MAX_PENDING_TASKS
) -> Dict:
    """
    使用流式处理方式处理一个批次（异步并发执行）
    
    相比同步等待，流式处理的优势：
    1. 更好的资源利用率：当某个任务完成时，立即提交新任务
    2. 更平滑的内存使用：不需要同时保存所有任务的引用
    3. 更快的错误反馈：可以及时发现并处理错误
    
    Args:
        batch_files: 批次文件列表
        batch_id: 批次 ID
        actors: Actor 列表
        output_dir: 输出目录
        processed_files: 已处理文件集合
        save_image: 是否保存图片
        save_json: 是否保存 JSON
        batch_size_per_file: 每个文件的 batch_size（用于 LayoutDetection）
        layout_nms: 是否使用 NMS
        max_pending: 最大待处理任务数
        
    Returns:
        处理结果统计
    """
    logger.info("=" * 60)
    logger.info(f"Processing Batch {batch_id} (Streaming Mode)")
    logger.info(f"  Total files in batch: {len(batch_files)}")
    
    # 过滤已处理的文件
    files_to_process = [f for f in batch_files if str(f) not in processed_files]
    already_processed = len(batch_files) - len(files_to_process)
    
    logger.info(f"  Already processed: {already_processed}")
    logger.info(f"  Need to process: {len(files_to_process)}")
    logger.info("=" * 60)
    
    if not files_to_process:
        logger.info("All files in this batch are already processed, skipping...")
        return {
            "total": len(batch_files),
            "skipped": already_processed,
            "success": 0,
            "failed": 0
        }
    
    batch_start_time = time.time()
    
    # 流式处理
    pending_tasks = {}  # task_ref -> (file_path, actor_idx)
    file_queue = list(files_to_process)  # 待处理文件队列
    actor_idx = 0
    
    success_count = 0
    fail_count = 0
    completed_count = 0
    
    def submit_task(file_path: Path, actor_idx: int) -> Optional[ray.ObjectRef]:
        """提交一个任务"""
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}, skipping")
            return None
        
        actor = actors[actor_idx % len(actors)]
        task_ref = actor.infer.remote(
            image_path=str(file_path),
            output_dir=str(output_dir),
            batch_size=batch_size_per_file,
            layout_nms=layout_nms,
            save_image=save_image,
            save_json=save_json
        )
        return task_ref
    
    # 初始填充任务队列
    while file_queue and len(pending_tasks) < max_pending:
        file_path = file_queue.pop(0)
        task_ref = submit_task(file_path, actor_idx)
        if task_ref is not None:
            pending_tasks[task_ref] = (str(file_path), actor_idx)
        actor_idx += 1
    
    # 流式处理循环
    while pending_tasks:
        # 等待任意一个任务完成
        ready_refs, _ = ray.wait(list(pending_tasks.keys()), num_returns=1, timeout=None)
        
        for ready_ref in ready_refs:
            file_path, _ = pending_tasks.pop(ready_ref)
            completed_count += 1
            
            try:
                result = ray.get(ready_ref)
                
                if result is None:
                    fail_count += 1
                elif isinstance(result, dict) and result.get("success"):
                    success_count += 1
                    processed_files.add(file_path)
                else:
                    fail_count += 1
                    error_msg = result.get("error", "Unknown error") if isinstance(result, dict) else "Unknown error"
                    logger.debug(f"Failed to process {Path(file_path).name}: {error_msg}")
            except Exception as e:
                fail_count += 1
                logger.error(f"Error processing {Path(file_path).name}: {e}")
            
            # 打印进度
            if completed_count % 100 == 0:
                elapsed = time.time() - batch_start_time
                speed = completed_count / elapsed if elapsed > 0 else 0
                logger.info(
                    f"  Progress: {completed_count}/{len(files_to_process)} "
                    f"({completed_count / len(files_to_process) * 100:.1f}%) "
                    f"Speed: {speed:.2f} files/s"
                )
            
            # 补充新任务
            while file_queue and len(pending_tasks) < max_pending:
                new_file = file_queue.pop(0)
                new_task_ref = submit_task(new_file, actor_idx)
                if new_task_ref is not None:
                    pending_tasks[new_task_ref] = (str(new_file), actor_idx)
                actor_idx += 1
    
    batch_time = time.time() - batch_start_time
    
    logger.info("=" * 60)
    logger.info(f"Batch {batch_id} Summary:")
    logger.info(f"  Skipped (already processed): {already_processed}")
    logger.info(f"  Successfully processed: {success_count}")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Batch processing time: {batch_time:.2f} seconds")
    if completed_count > 0:
        logger.info(f"  Average time per file: {batch_time / completed_count:.2f} seconds")
        logger.info(f"  Throughput: {completed_count / batch_time:.2f} files/s")
    logger.info("=" * 60)
    
    return {
        "total": len(batch_files),
        "skipped": already_processed,
        "success": success_count,
        "failed": fail_count,
        "batch_time": batch_time
    }


def main():
    parser = argparse.ArgumentParser(
        description="批量布局检测推理 - 支持 PDF/图片输入、断点恢复和异步并发执行"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入目录路径（包含 PDF 或图片文件）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录路径"
    )
    parser.add_argument(
        "--file_type",
        type=str,
        default="pdf",
        choices=["pdf", "image", "all"],
        help="要处理的文件类型：pdf, image, 或 all（默认：pdf）"
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=True,
        help="是否递归扫描子目录（默认：True）"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help=f"每批处理的文件数量（默认：{BATCH_SIZE:,}）"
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
        default=80,
        help="Actor 数量（默认：10）"
    )
    parser.add_argument(
        "--max_pending",
        type=int,
        default=MAX_PENDING_TASKS,
        help=f"最大待处理任务数（默认：{MAX_PENDING_TASKS}）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="gpu",
        choices=["gpu", "cpu"],
        help="设备类型（默认：gpu）"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="PP-DocLayoutV2",
        help="布局检测模型名称（默认：PP-DocLayoutV2）"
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
        help="是否保存 JSON 结果（默认：True）"
    )
    parser.add_argument(
        "--layout_nms",
        action="store_true",
        default=True,
        help="是否使用布局 NMS（默认：True）"
    )
    parser.add_argument(
        "--gpu_per_actor",
        type=float,
        default=0.1,
        help="每个 Actor 使用的 GPU 份额（默认：0.1）"
    )
    
    args = parser.parse_args()
    
    # 初始化路径
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        return
    
    # 初始化元数据
    meta_file = output_dir / "batch_metadata.json"
    metadata = BatchMetadata(meta_file)
    
    # 扫描文件
    logger.info("=" * 60)
    logger.info("Step 1: Scanning input files")
    logger.info("=" * 60)
    
    all_files = []
    if args.file_type in ["pdf", "all"]:
        all_files.extend(scan_pdf_files(input_dir, args.recursive))
    if args.file_type in ["image", "all"]:
        all_files.extend(scan_image_files(input_dir, args.recursive))
    
    # 去重并排序
    all_files = sorted(set(all_files))
    
    if not all_files:
        logger.error(f"No {args.file_type} files found in {input_dir}")
        return
    
    logger.info(f"Total files to process: {len(all_files)}")
    
    # 创建批次
    batches = create_batches(all_files, args.batch_size)
    metadata.meta_data["total_batches"] = len(batches)
    metadata.meta_data["total_files"] = len(all_files)
    metadata.save()
    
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
    
    # 动态创建 Actor 类（支持自定义 GPU 份额）
    CustomLayoutDetectionActor = ray.remote(num_gpus=args.gpu_per_actor)(
        LayoutDetectionActor.__ray_actor_class__
    )
    
    # 创建 Actors
    actors = []
    for i in range(args.num_actors):
        logger.info(f"Creating Actor {i+1}/{args.num_actors}...")
        actor = CustomLayoutDetectionActor.remote(
            model_name=args.model_name,
            device=args.device,
            paddlex_home=args.paddlex_home,
            actor_id=i,
            jsonl_output_dir=str(output_dir)
        )
        actors.append(actor)
    
    logger.info(f"Created {args.num_actors} actors (each using {args.gpu_per_actor} GPU)")
    
    # 获取已处理的文件
    logger.info("=" * 60)
    logger.info("Step 3: Checking already processed files")
    logger.info("=" * 60)
    
    processed_files = get_processed_files_from_actor_jsonls(output_dir, args.num_actors)
    
    # 处理批次
    logger.info("=" * 60)
    logger.info("Step 4: Processing batches (Streaming Mode)")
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
        
        # 使用流式处理批次
        batch_stats = process_batch_streaming(
            batches[batch_id],
            batch_id,
            actors,
            output_dir,
            processed_files,
            args.save_image,
            args.save_json,
            batch_size_per_file=1,
            layout_nms=args.layout_nms,
            max_pending=args.max_pending
        )
        
        # 更新统计
        total_stats["total_skipped"] += batch_stats["skipped"]
        total_stats["total_success"] += batch_stats["success"]
        total_stats["total_failed"] += batch_stats["failed"]
        
        # 标记批次完成
        metadata.mark_batch_completed(batch_id)
        metadata.meta_data["processed_files"] = (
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
    logger.info(f"Total files: {len(all_files):,}")
    logger.info(f"Total batches processed: {len(batches) - start_batch}")
    logger.info(f"Skipped (already processed): {total_stats['total_skipped']:,}")
    logger.info(f"Successfully processed: {total_stats['total_success']:,}")
    logger.info(f"Failed: {total_stats['total_failed']:,}")
    logger.info(f"Total processing time: {total_time:.2f} seconds ({total_time / 3600:.2f} hours)")
    if total_stats['total_success'] > 0:
        logger.info(f"Overall throughput: {total_stats['total_success'] / total_time:.2f} files/s")
    logger.info("=" * 60)
    
    # 关闭 Ray
    ray.shutdown()
    logger.info("Ray shutdown completed")


if __name__ == "__main__":
    main()
