import ray
import subprocess

# 使用 subprocess 调用 nvidia-smi 获取 CUDA 版本
@ray.remote()
def check_cuda_version():
    try:
        # 使用 subprocess 调用 nvidia-smi 获取信息
        result = subprocess.run(['nvcc', '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        # 输出结果
        return result.stdout
    except Exception as e:
        return f"Error: {str(e)}"

# 初始化 Ray
ray.init()

# 提交任务并获取结果
cuda_info = ray.get(check_cuda_version.remote())

# 打印输出的 CUDA 信息
print("CUDA Version Info:")
print(cuda_info)
