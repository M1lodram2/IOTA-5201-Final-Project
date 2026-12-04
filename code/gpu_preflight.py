"""Verify real CUDA kernels and record GPU occupancy without launching training."""
import json
import platform
import subprocess
from pathlib import Path
import torch

if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; do not run final GPU experiments")
    info=subprocess.run(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total,memory.used,utilization.gpu",
                         "--format=csv,noheader"],capture_output=True,text=True,check=True).stdout.strip()
    x=torch.randn(1024,1024,device="cuda",requires_grad=True)
    loss=(x@x).square().mean(); loss.backward(); torch.cuda.synchronize()
    if not torch.isfinite(loss) or not torch.isfinite(x.grad).all():
        raise SystemExit("GPU forward/backward kernel validation failed")
    result=dict(torch=torch.__version__,cuda=torch.version.cuda,capability=torch.cuda.get_device_capability(),
                supported_architectures=torch.cuda.get_arch_list(),gpu_inventory=info,
                python=platform.python_version(),forward_backward="passed")
    print(json.dumps(result,indent=2))
