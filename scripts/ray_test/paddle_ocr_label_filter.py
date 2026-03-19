#!/usr/bin/env python3
"""
PaddleOCR 分布式推理脚本 - 读取 labels.jsonl 并添加 rec_scores 字段

功能：
1. 递归读取输入目录下的所有 labels.jsonl 文件
2. 对每个 jsonl 文件中的每张图片进行 PaddleOCR 推理
3. 解析推理结果，提取全量 rec_scores 字段
4. 在原有字段基础上添加 rec_scores 字段（所有识别结果的分数列表）
5. 每个文件单独处理，结果保存在内存中，最后统一写入同目录下的 label_filter.jsonl
"""

import sys
import ray
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import time
import os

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


def find_all_labels_jsonl(input_dirs: List[Path], skip_existing: bool = True) -> Tuple[List[Path], List[Path]]:
    """
    递归查找输入目录下的所有 labels.jsonl 文件
    
    Args:
        input_dirs: 输入目录列表
        skip_existing: 是否跳过已有 label_filter.jsonl 的目录
        
    Returns:
        (需要处理的文件列表, 已跳过的文件列表)
    """
    all_label_files = []
    
    for input_dir in input_dirs:
        files_in_dir = list(input_dir.rglob("labels.jsonl"))
        logger.info(f"Found {len(files_in_dir)} labels.jsonl files in {input_dir}")
        all_label_files.extend(files_in_dir)
    
    logger.info(f"Total: {len(all_label_files)} labels.jsonl files from {len(input_dirs)} directories")
    
    if not skip_existing:
        return all_label_files, []
    
    # 过滤掉已有 label_filter.jsonl 的目录
    files_to_process = []
    files_skipped = []
    
    for label_file in all_label_files:
        filter_file = label_file.parent / "label_filter.jsonl"
        if filter_file.exists():
            files_skipped.append(label_file)
        else:
            files_to_process.append(label_file)
    
    if files_skipped:
        logger.info(f"Skipping {len(files_skipped)} files (label_filter.jsonl already exists)")
    logger.info(f"Need to process {len(files_to_process)} files")
    
    return files_to_process, files_skipped


def read_labels_jsonl(jsonl_file: Path) -> List[Tuple[int, Dict, str]]:
    """
    读取 labels.jsonl 文件，返回 (行号, 原始数据, 图片绝对路径) 列表
    
    Args:
        jsonl_file: jsonl 文件路径
        
    Returns:
        [(line_idx, original_data, image_abs_path), ...]
    """
    label_dir = jsonl_file.parent
    label_dir_abs = str(label_dir.resolve())
    
    records = []
    
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
                img_name = data.get("img_name")
                
                if not img_name:
                    logger.warning(f"Line {line_idx} in {jsonl_file}: No 'img_name' field")
                    continue
                
                # 构建图片绝对路径
                img_path_abs = os.path.join(label_dir_abs, img_name)
                
                # 检查图片是否存在
                if not os.path.exists(img_path_abs):
                    logger.warning(f"Image not found: {img_path_abs}")
                    continue
                
                records.append((line_idx, data, img_path_abs))
                
            except json.JSONDecodeError as e:
                logger.error(f"Line {line_idx} in {jsonl_file}: JSON decode error - {e}")
                continue
    
    logger.info(f"Loaded {len(records)} valid records from {jsonl_file}")
    return records


def parse_ocr_result(result: Dict) -> Optional[List[float]]:
    """
    解析 OCR 推理结果，提取全量 rec_scores
    
    根据终端输出，结果格式为：
    {
        "original_image": "...",
        "success": true,
        "result": {
            "res": {
                "rec_texts": [],
                "rec_scores": [],
                ...
            }
        }
    }
    
    Args:
        result: OCR 推理结果
        
    Returns:
        rec_scores 列表，如果没有识别结果或推理失败则返回 None
    """
    if result is None:
        return None
    
    if not isinstance(result, dict):
        return None
    
    if not result.get("success", False):
        return None
    
    try:
        res = result.get("result", {}).get("res", {})
        rec_scores = res.get("rec_scores", [])
        
        if not rec_scores:
            # 没有识别到文字，返回空列表
            return []
        
        # 返回全量分数列表
        return rec_scores
        
    except Exception as e:
        logger.error(f"Error parsing OCR result: {e}")
        return None


def process_single_jsonl_file(
    jsonl_file: Path,
    actors: List,
    output_dir: Path,
    save_image: bool = False
) -> Dict:
    """
    处理单个 labels.jsonl 文件
    
    Args:
        jsonl_file: labels.jsonl 文件路径
        actors: Ray Actor 列表
        output_dir: OCR 输出目录（用于保存中间结果，可选）
        save_image: 是否保存标注图片
        save_json: 是否保存 OCR JSON 结果
        
    Returns:
        统计信息
    """
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Processing: {jsonl_file}")
    logger.info(f"{'=' * 60}")
    
    # 读取 labels.jsonl
    records = read_labels_jsonl(jsonl_file)
    
    if not records:
        logger.warning(f"No valid records in {jsonl_file}, skipping")
        return {
            "total": 0,
            "success": 0,
            "failed": 0,
            "no_text": 0
        }
    
    # 输出文件路径（与 labels.jsonl 同目录）
    output_file = jsonl_file.parent / "label_filter.jsonl"
    
    stats = {
        "total": len(records),
        "success": 0,
        "failed": 0,
        "no_text": 0
    }
    
    start_time = time.time()
    
    # 提交所有推理任务
    # 注意：必须设置 save_json=True 才能获取 result['result'] 中的 rec_scores
    # 这个参数控制是否填充结果数据，而非是否写入磁盘
    tasks = []
    for idx, (line_idx, original_data, img_path) in enumerate(records):
        actor = actors[idx % len(actors)]
        
        task = actor.infer.remote(
            image_path=img_path,
            output_dir=str(output_dir),
            save_image=save_image,
            save_json=True  # 必须为 True 才能获取 rec_scores
        )
        tasks.append((line_idx, original_data, img_path, task))
    
    logger.info(f"Submitted {len(tasks)} OCR inference tasks")
    
    # 收集结果到内存
    results_to_write = []
    
    for idx, (line_idx, original_data, img_path, task) in enumerate(tasks):
        try:
            # 获取推理结果
            ocr_result = ray.get(task)
            
            # 解析 rec_scores（全量分数列表）
            rec_scores = parse_ocr_result(ocr_result)
            
            # 创建新记录（复制原始数据并添加 rec_scores）
            new_data = original_data.copy()
            
            if rec_scores is not None:
                new_data["rec_scores"] = rec_scores
                if len(rec_scores) > 0:
                    stats["success"] += 1
                else:
                    # 推理成功但没有文字
                    stats["no_text"] += 1
            else:
                # 推理失败
                new_data["rec_scores"] = None
                stats["failed"] += 1
            
            results_to_write.append(new_data)
            
            if (idx + 1) % 100 == 0:
                logger.info(f"Progress: {idx + 1}/{len(tasks)} ({(idx + 1) / len(tasks) * 100:.1f}%)")
                
        except Exception as e:
            logger.error(f"Error processing {img_path}: {e}")
            # 保留原始数据，标记 rec_scores 为 None
            new_data = original_data.copy()
            new_data["rec_scores"] = None
            results_to_write.append(new_data)
            stats["failed"] += 1
    
    # 统一写入结果文件
    logger.info(f"Writing {len(results_to_write)} records to {output_file}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for data in results_to_write:
            json_line = json.dumps(data, ensure_ascii=False)
            f.write(json_line + '\n')
    
    elapsed_time = time.time() - start_time
    
    logger.info(f"\n{'=' * 60}")
    logger.info(f"Completed: {jsonl_file}")
    logger.info(f"  Total: {stats['total']}")
    logger.info(f"  Success (with text): {stats['success']}")
    logger.info(f"  No text detected: {stats['no_text']}")
    logger.info(f"  Failed: {stats['failed']}")
    logger.info(f"  Time: {elapsed_time:.2f}s ({elapsed_time / max(len(tasks), 1):.3f}s per image)")
    logger.info(f"  Output: {output_file}")
    logger.info(f"{'=' * 60}\n")
    
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="PaddleOCR 分布式推理 - 读取 labels.jsonl 并添加 rec_scores 字段"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        nargs='+',
        required=True,
        help="输入目录，支持多个目录（递归查找 labels.jsonl 文件）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="OCR 中间结果输出目录（可选，默认不保存）"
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
        "--force",
        action="store_true",
        default=False,
        help="强制重新处理所有文件，忽略已存在的 label_filter.jsonl（默认：False，即跳过已处理的）"
    )
    
    args = parser.parse_args()
    
    # 初始化路径（支持多个输入目录）
    input_dirs = []
    for dir_path in args.input_dir:
        input_dir = Path(dir_path)
        if not input_dir.exists():
            logger.error(f"Input directory not found: {input_dir}")
            return
        input_dirs.append(input_dir)
    
    logger.info(f"Input directories: {len(input_dirs)}")
    for d in input_dirs:
        logger.info(f"  - {d}")
    
    # 设置输出目录（用于保存 OCR 中间结果）
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        # 默认使用临时目录
        output_dir = Path("/tmp/paddle_ocr_output")
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有 labels.jsonl 文件（支持断点恢复）
    logger.info("=" * 60)
    logger.info("Step 1: Finding labels.jsonl files")
    logger.info("=" * 60)
    
    skip_existing = not args.force
    jsonl_files, skipped_files = find_all_labels_jsonl(input_dirs, skip_existing=skip_existing)
    
    # 显示跳过的文件
    if skipped_files:
        logger.info(f"\nSkipped {len(skipped_files)} files (label_filter.jsonl already exists):")
        for f in skipped_files[:5]:
            logger.info(f"  [SKIP] {f}")
        if len(skipped_files) > 5:
            logger.info(f"  ... and {len(skipped_files) - 5} more skipped")
    
    if not jsonl_files:
        if skipped_files:
            logger.info(f"\nAll {len(skipped_files)} files already processed. Nothing to do.")
            logger.info("Use --force to reprocess all files.")
        else:
            logger.error(f"No labels.jsonl files found in {len(input_dirs)} input directories")
        return
    
    # 显示需要处理的文件
    logger.info(f"\nNeed to process {len(jsonl_files)} labels.jsonl files:")
    for f in jsonl_files[:10]:
        logger.info(f"  - {f}")
    if len(jsonl_files) > 10:
        logger.info(f"  ... and {len(jsonl_files) - 10} more")
    
    # 初始化 Ray
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: Initializing Ray and Actors")
    logger.info("=" * 60)
    
    ray.init()
    logger.info("Ray initialized successfully")
    
    # 创建 Actors
    actors = []
    for i in range(args.num_actors):
        logger.info(f"Creating Actor {i + 1}/{args.num_actors}...")
        actor = PaddleOCRActor.remote(
            paddlex_config=args.paddlex_config,
            device=args.device,
            paddlex_home=args.paddlex_home,
            actor_id=i,
            jsonl_output_dir=None  # 不需要 Actor 自己写 jsonl
        )
        actors.append(actor)
    
    logger.info(f"Created {args.num_actors} actors")
    
    # 处理每个 labels.jsonl 文件
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: Processing labels.jsonl files")
    logger.info("=" * 60)
    
    total_start_time = time.time()
    total_stats = {
        "total_files": len(jsonl_files) + len(skipped_files),
        "skipped_files": len(skipped_files),
        "files_to_process": len(jsonl_files),
        "processed_files": 0,
        "total_records": 0,
        "total_success": 0,
        "total_no_text": 0,
        "total_failed": 0
    }
    
    for file_idx, jsonl_file in enumerate(jsonl_files):
        logger.info(f"\nProcessing file {file_idx + 1}/{len(jsonl_files)}")
        
        stats = process_single_jsonl_file(
            jsonl_file=jsonl_file,
            actors=actors,
            output_dir=output_dir,
            save_image=args.save_image
        )
        
        # 累计统计
        total_stats["processed_files"] += 1
        total_stats["total_records"] += stats["total"]
        total_stats["total_success"] += stats["success"]
        total_stats["total_no_text"] += stats["no_text"]
        total_stats["total_failed"] += stats["failed"]
    
    total_time = time.time() - total_start_time
    
    # 打印最终统计
    logger.info("\n" + "=" * 60)
    logger.info("FINAL SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Total files found: {total_stats['total_files']}")
    logger.info(f"  - Skipped (already processed): {total_stats['skipped_files']}")
    logger.info(f"  - Processed this run: {total_stats['processed_files']}/{total_stats['files_to_process']}")
    logger.info(f"Total records processed: {total_stats['total_records']}")
    logger.info(f"  - Success (with text): {total_stats['total_success']}")
    logger.info(f"  - No text detected: {total_stats['total_no_text']}")
    logger.info(f"  - Failed: {total_stats['total_failed']}")
    logger.info(f"Total time: {total_time:.2f}s ({total_time / 3600:.2f} hours)")
    if total_stats['total_records'] > 0:
        logger.info(f"Average time per image: {total_time / total_stats['total_records']:.3f}s")
    logger.info("=" * 60)
    
    # 关闭 Ray
    ray.shutdown()
    logger.info("Ray shutdown completed")


if __name__ == "__main__":
    main()
