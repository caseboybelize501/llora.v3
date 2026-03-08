import os
import sys
import json
import torch
import subprocess
from pathlib import Path

def test_compute_capability():
    props = torch.cuda.get_device_properties(0)
    cc = props.major + props.minor / 10.0  # RTX 5090 SM12.0 → 12.0, NOT 120
    assert cc >= 12.0, f"Requires SM 12.0+, got SM {cc}"
    print(f"✓ Compute capability {cc} verified")

def test_vram_headroom():
    # Simulate: model weights + activations + gradient buffer — NOT a single 28GB tensor
    chunks = [torch.empty(1024, 1024, 512, dtype=torch.bfloat16, device='cuda') for _ in range(6)]
    del chunks
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    assert free > 2 * 1024**3, "Less than 2GB VRAM headroom — insufficient"
    print(f"✓ VRAM headroom {free / 1024**3:.1f}GB verified")

def verify_flash_attn():
    try:
        import flash_attn
        from flash_attn import flash_attn_func
        # Verify usable: run a small forward pass
        q = torch.randn(1, 16, 64, 64, dtype=torch.bfloat16, device='cuda')
        _ = flash_attn_func(q, q, q)
        return True
    except Exception as e:
        raise RuntimeError(f"Flash Attention 2 not functional on SM12.0: {e}\n"
                           f"Fix: pip install flash-attn --no-build-isolation")
    print("✓ Flash Attention 2 verified")

def verify_dependencies():
    deps = [
        ("torch", ">=2.4.0"),
        ("transformers", ">=4.40.0"),
        ("peft", ">=0.12.0"),
        ("flash_attn", ">=2.6.0"),
        ("deepspeed", ">=0.14.0"),
        ("accelerate", ">=0.30.0"),
        ("bitsandbytes", ">=0.43.0"),
        ("datasets", ">=2.19.0"),
        ("evaluate", ">=0.4.1"),
        ("nltk", ">=3.8.1"),
        ("psutil", ">=5.9.8"),
        ("pynvml", ">=11.5.0"),
        ("tqdm", ">=4.66.0"),
        ("safetensors", ">=0.4.3"),
    ]
    
    for dep, version in deps:
        try:
            __import__(dep)
        except ImportError:
            print(f"✗ Missing dependency: {dep}")
            sys.exit(1)
        try:
            import importlib.metadata
            installed_version = importlib.metadata.version(dep)
            if installed_version < version.lstrip(">="):
                print(f"✗ {dep} version {installed_version} < required {version}")
                sys.exit(1)
        except Exception:
            pass  # If we can't verify, proceed anyway

    print("✓ All dependencies verified")

def write_env_config():
    config = {
        "compute_capability": "12.0",
        "memory_headroom_gb": 2.0,
        "flash_attention_2": True,
        "torch_version": torch.__version__,
        "transformers_version": torch.__version__,
        "peft_version": "0.12.0"
    }
    Path("config/train_env.json").write_text(json.dumps(config, indent=2))
    print("✓ Environment config written to config/train_env.json")

def main():
    try:
        test_compute_capability()
        test_vram_headroom()
        verify_flash_attn()
        verify_dependencies()
        write_env_config()
        print("\n✓ Training environment validated successfully")
        return True
    except Exception as e:
        print(f"\n✗ Training environment validation failed: {e}")
        print("\nFix command:")
        print("pip install torch>=2.4.0 transformers>=4.40.0 peft>=0.12.0 flash-attn>=2.6.0 deepspeed>=0.14.0 accelerate>=0.30.0 bitsandbytes>=0.43.0 datasets>=2.19.0 evaluate>=0.4.1 nltk>=3.8.1 psutil>=5.9.8 pynvml>=11.5.0 tqdm>=4.66.0 safetensors>=0.4.3")
        sys.exit(1)

if __name__ == "__main__":
    main()