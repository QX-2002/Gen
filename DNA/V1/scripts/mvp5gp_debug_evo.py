import os, sys, json, traceback
os.environ.setdefault("HF_HUB_OFFLINE","1"); os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
from pathlib import Path
HUB = Path.home()/".cache"/"huggingface"/"hub"
def snap(repo):
    return str(sorted((HUB/("models--"+repo.replace("/","--"))/"snapshots").glob("*"))[-1])

print("--- evo1 shard presence ---", flush=True)
s = Path(snap("togethercomputer/evo-1-131k-base"))
for p in sorted(s.iterdir()):
    print(p.name, p.is_symlink(), p.resolve().exists() if p.is_symlink() else "-", flush=True)
idx = s/"model.safetensors.index.json"
if idx.exists():
    d = json.loads(idx.read_text())
    print("index shards:", sorted(set(d.get("weight_map",{}).values())), flush=True)

print("--- import flash_attn ---", flush=True)
try:
    import flash_attn
    print("flash_attn ok", flash_attn.__version__ if hasattr(flash_attn,"__version__") else "?", flush=True)
except Exception:
    traceback.print_exc()

print("--- try load evo2 ---", flush=True)
try:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(snap("Taykhoom/Evo2-7B-1M"), trust_remote_code=True,
                                             local_files_only=True, torch_dtype=None)
    print("evo2 loaded", sum(p.numel() for p in m.parameters()), flush=True)
except Exception:
    traceback.print_exc()
