"""批量从 OCR JSONL 结果中提取未识别出字符或置信度都为0的图片
处理 data 目录下所有以 laion5b 开头的文件夹下的 jsonl 文件
过滤 webp 图片，并统计图片大小分布
支持多进程并行处理，使用文件锁保证写入安全
"""
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple
from collections import defaultdict
import multiprocessing
from multiprocessing import Pool
import fcntl

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def should_extract(data: Dict) -> bool:
    """
    判断是否应该提取该图片（参考 extract_no_text_images.py）
    
    前提条件：success 必须为 true
    提取条件：
    1. 没有被识别出字符（rec_texts 为空）
    2. 或者识别出的置信度都为0（rec_scores 都为0）
    
    Args:
        data: JSONL 中的一条记录
        
    Returns:
        是否应该提取
    """
    # 必须确保 success 为 true
    if data.get('success') is not True:
        return False
    
    # 获取 OCR 结果
    result = data.get('result', {})
    res = result.get('res', {})
    
    rec_texts = res.get('rec_texts', [])
    rec_scores = res.get('rec_scores', [])
    
    # 条件1: 没有识别出字符
    if not rec_texts or len(rec_texts) == 0:
        return True
    
    # 条件2: 所有置信度都为0
    if rec_scores and len(rec_scores) > 0:
        if all(score == 0.0 for score in rec_scores):
            return True
    
    return False


def get_size_category(size_bytes: int) -> str:
    """
    根据文件大小（字节）返回大小区间类别
    
    Args:
        size_bytes: 文件大小（字节）
        
    Returns:
        大小区间字符串，如 "0-1k", "1k-2k", "2k-3k" 等
    """
    size_kb = size_bytes / 1024.0
    
    if size_kb < 1:
        return "0-1k"
    elif size_kb < 2:
        return "1k-2k"
    elif size_kb < 3:
        return "2k-3k"
    elif size_kb < 4:
        return "3k-4k"
    elif size_kb < 5:
        return "4k-5k"
    elif size_kb < 10:
        return "5k-10k"
    elif size_kb < 20:
        return "10k-20k"
    elif size_kb < 50:
        return "20k-50k"
    elif size_kb < 100:
        return "50k-100k"
    else:
        return "100k+"


def process_jsonl_file(args: Tuple[Path, Path]) -> Tuple[int, int, Dict[str, int]]:
    """
    处理单个 JSONL 文件，提取符合条件的图片
    使用文件锁确保多进程写入安全，处理完立即写入
    
    Args:
        args: (input_jsonl, output_jsonl) 元组
        
    Returns:
        (提取的图片数量, 总记录数, 大小统计字典)
    """
    input_jsonl, output_jsonl = args
    extracted_count = 0
    total_count = 0
    size_stats = defaultdict(int)
    
    # 收集要写入的数据（先收集，最后一次性写入以减少锁竞争）
    output_lines = []
    
    try:
        with open(input_jsonl, 'r', encoding='utf-8') as f_in:
            for line_num, line in enumerate(f_in, 1):
                line = line.strip()
                if not line:
                    continue
                
                total_count += 1
                
                try:
                    # 解析 JSON
                    data = json.loads(line)
                    
                    # 判断是否应该提取
                    if should_extract(data):
                        # 获取图片路径
                        image_path = data.get('original_image', '')
                        if image_path:
                            # 过滤掉 webp 图片
                            if image_path.lower().endswith('.webp'):
                                continue
                            
                            # 检查文件是否存在并获取大小
                            image_file = Path(image_path)
                            if image_file.exists():
                                try:
                                    file_size = image_file.stat().st_size
                                    size_category = get_size_category(file_size)
                                    size_stats[size_category] += 1
                                except OSError as e:
                                    logger.warning(f"Cannot get size for {image_path}: {e}")
                                    size_category = "unknown"
                                    size_stats[size_category] += 1
                            else:
                                logger.warning(f"Image file not found: {image_path}")
                                size_category = "not_found"
                                size_stats[size_category] += 1
                            
                            # 准备写入数据
                            output_data = {"image_path": image_path}
                            output_lines.append(json.dumps(output_data, ensure_ascii=False) + '\n')
                            extracted_count += 1
                
                except json.JSONDecodeError as e:
                    logger.error(f"{input_jsonl}:{line_num}: Invalid JSON - {e}")
                except Exception as e:
                    logger.error(f"{input_jsonl}:{line_num}: Error - {e}")
        
        # 处理完整个文件后，使用文件锁一次性写入
        if output_lines:
            with open(output_jsonl, 'a', encoding='utf-8') as f_out:
                # 获取文件锁（排他锁）
                fcntl.flock(f_out.fileno(), fcntl.LOCK_EX)
                try:
                    # 写入所有行
                    f_out.writelines(output_lines)
                    f_out.flush()  # 确保立即写入磁盘
                finally:
                    # 释放锁
                    fcntl.flock(f_out.fileno(), fcntl.LOCK_UN)
    
    except Exception as e:
        logger.error(f"Error processing {input_jsonl}: {e}")
    
    return extracted_count, total_count, dict(size_stats)


def batch_extract_no_text_images(data_dir: Path, output_jsonl: Path, num_processes: int = None):
    """
    批量处理 data 目录下所有以 laion5b 开头的文件夹下的 jsonl 文件
    使用多进程并行处理，文件锁保证写入安全
    
    Args:
        data_dir: data 目录路径
        output_jsonl: 输出 JSONL 文件路径
        num_processes: 进程数，默认为 CPU 核心数
    """
    logger.info(f"Scanning data directory: {data_dir}")
    
    # 找到所有以 laion5b 开头的文件夹
    laion5b_dirs = []
    for item in data_dir.iterdir():
        if item.is_dir() and item.name.startswith('laion5b'):
            laion5b_dirs.append(item)
    
    if not laion5b_dirs:
        logger.warning(f"No directories starting with 'laion5b' found in {data_dir}")
        return
    
    logger.info(f"Found {len(laion5b_dirs)} directories starting with 'laion5b'")
    
    # 找到所有 jsonl 文件
    jsonl_files = []
    for laion5b_dir in laion5b_dirs:
        for jsonl_file in laion5b_dir.glob('*.jsonl'):
            jsonl_files.append(jsonl_file)
    
    if not jsonl_files:
        logger.warning(f"No JSONL files found in laion5b directories")
        return
    
    logger.info(f"Found {len(jsonl_files)} JSONL files to process")
    
    # 确保输出目录存在
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    
    # 清空或创建输出文件
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        pass  # 创建空文件
    
    # 准备进程池参数
    if num_processes is None:
        num_processes = multiprocessing.cpu_count()
    
    logger.info(f"Using {num_processes} processes for parallel processing")
    
    # 准备任务参数：每个 jsonl 文件对应一个任务
    tasks = [(jsonl_file, output_jsonl) for jsonl_file in jsonl_files]
    
    # 统计信息
    total_extracted = 0
    total_processed = 0
    size_stats = defaultdict(int)
    
    # 使用进程池并行处理
    with Pool(processes=num_processes) as pool:
        # 使用 imap 以便实时显示进度
        results = pool.imap(process_jsonl_file, tasks)
        
        for idx, (extracted, processed, file_size_stats) in enumerate(results, 1):
            jsonl_file = tasks[idx - 1][0]
            logger.info(f"[{idx}/{len(jsonl_files)}] Completed: {jsonl_file.name}")
            logger.info(f"  Extracted: {extracted}, Processed: {processed}")
            
            total_extracted += extracted
            total_processed += processed
            
            # 合并大小统计
            for category, count in file_size_stats.items():
                size_stats[category] += count
    
    # 打印统计信息
    logger.info("=" * 80)
    logger.info("Batch Extraction Summary:")
    logger.info(f"  Total directories processed: {len(laion5b_dirs)}")
    logger.info(f"  Total JSONL files processed: {len(jsonl_files)}")
    logger.info(f"  Total records processed: {total_processed}")
    logger.info(f"  Total images extracted: {total_extracted}")
    logger.info(f"  Output file: {output_jsonl}")
    logger.info("")
    logger.info("Image Size Distribution:")
    # 按大小区间排序输出
    size_order = ["0-1k", "1k-2k", "2k-3k", "3k-4k", "4k-5k", "5k-10k", "10k-20k", "20k-50k", "50k-100k", "100k+", "unknown", "not_found"]
    for category in size_order:
        if category in size_stats:
            count = size_stats[category]
            percentage = (count / total_extracted * 100) if total_extracted > 0 else 0
            logger.info(f"  {category:12s}: {count:8d} ({percentage:5.2f}%)")
    logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="批量从 OCR JSONL 结果中提取未识别出字符或置信度都为0的图片，"
                    "处理 data 目录下所有以 laion5b 开头的文件夹，"
                    "支持多进程并行处理"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/inspire/hdd/project/video-understanding/public/personal/hzzeng/workspace/Video_ocr/video_ocr_pipeline/data",
        help="data 目录路径（默认：项目 data 目录）"
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="输出 JSONL 文件路径（只包含 image_path 字段）"
    )
    parser.add_argument(
        "--num_processes",
        type=int,
        default=None,
        help="并行处理的进程数（默认：CPU 核心数）"
    )
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    output_jsonl = Path(args.output_jsonl)
    
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return
    
    batch_extract_no_text_images(data_dir, output_jsonl, args.num_processes)


if __name__ == "__main__":
    main()

