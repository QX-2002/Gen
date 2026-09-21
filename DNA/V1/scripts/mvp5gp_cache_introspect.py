import inspect, torch
from transformers.cache_utils import DynamicCache
print("DynamicCache methods:", [m for m in dir(DynamicCache) if not m.startswith("__")])
print(inspect.signature(DynamicCache.__init__))
print("update:", inspect.signature(DynamicCache.update))
for name in ("from_legacy_cache","to_legacy_cache","batch_select_indices","batch_split","crop","reorder_cache","get_seq_length","get_max_cache_shape"):
    f = getattr(DynamicCache, name, None)
    print(name, inspect.signature(f) if f else None)
src = inspect.getsource(DynamicCache.update)
print("--- update src ---"); print(src[:1200])
# 检查 qwen3 model forward 是否接受 legacy past_key_values
from transformers.models.qwen3 import modeling_qwen3
print("--- qwen3 model forward ---")
print(inspect.signature(modeling_qwen3.Qwen3Model.forward))
print("--- qwen3 decoder layer forward ---")
print(inspect.signature(modeling_qwen3.Qwen3DecoderLayer.forward))
