"""小型 GPU 冒烟测试：每张卡跑 ~20s matmul，每 5s 记录温度与功耗。"""
import subprocess
import time

import torch


def gpu_stats():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,temperature.gpu,power.draw,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip().splitlines()
    return [tuple(round(float(x)) for x in line.split(", ")) for line in out]


def run_on(gpu_id, seconds=20):
    torch.cuda.set_device(gpu_id)
    a = torch.randn(4096, 4096, device=f"cuda:{gpu_id}", dtype=torch.float16)
    b = torch.randn(4096, 4096, device=f"cuda:{gpu_id}", dtype=torch.float16)
    print(f"[卡 {gpu_id}] {torch.cuda.get_device_name(gpu_id)}, 开始 {seconds}s matmul")
    t0, iters = time.time(), 0
    while time.time() - t0 < seconds:
        for _ in range(200):
            c = a @ b
        torch.cuda.synchronize(gpu_id)
        iters += 200
        el = time.time() - t0
        temp, power, util = gpu_stats()[gpu_id][1:]
        print(f"  {el:5.1f}s  温度 {temp:>2}°C  功耗 {power:>3}W  利用率 {util:>3}%")
    tflops = iters * 2 * 4096**3 / (time.time() - t0) / 1e12
    print(f"[卡 {gpu_id}] 结束，实测 {tflops:.1f} TFLOPS (fp16)")
    del a, b, c
    torch.cuda.empty_cache()


if __name__ == "__main__":
    print("初始状态:", gpu_stats())
    for g in range(torch.cuda.device_count()):
        run_on(g)
        time.sleep(5)  # 卡间留点降温间隙
    print("结束状态:", gpu_stats())
    print("OK")
