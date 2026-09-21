"""从因果 LM logits 到四个 DNA 概率的稳定适配器。"""
from __future__ import annotations
import hashlib, json, math
from .baselines import BASES
from .quantization import quantize_frequencies, TOTAL_FREQUENCY

class LMProbabilityAdapter:
    def __init__(self, model=None, tokenizer=None, context_window: int = 2048,
                 temperature: float = 1.0, calibration=None, bos_id=None, token_ids=None):
        if context_window < 1 or temperature <= 0: raise ValueError("invalid LM adapter settings")
        self.model, self.tokenizer = model, tokenizer
        self.context_window, self.temperature = int(context_window), float(temperature)
        self.calibration = dict(calibration or {})
        self.bos_id = bos_id
        self.token_ids = dict(token_ids or {b:i for i,b in enumerate(BASES)})
        if set(self.token_ids) != set(BASES): raise ValueError("token_ids must map A/C/G/T")
    def _logits(self, context: str):
        if self.model is None: return [0.0]*4
        ids = None
        if self.tokenizer is not None:
            if context: ids = self.tokenizer(context, return_tensors="pt")
            elif self.bos_id is not None: ids = {"input_ids": [[self.bos_id]]}
        if ids is None: ids = [[self.bos_id]] if self.bos_id is not None else [[]]
        try:
            import torch
            with torch.no_grad(): output=self.model(**ids) if isinstance(ids,dict) else self.model(ids)
            logits=output.logits if hasattr(output,"logits") else output
            row=logits[0,-1]
            return [float(row[self.token_ids[b]]) for b in BASES]
        except ImportError:
            raise RuntimeError("torch is required only when using a model")
    def probabilities(self, context: str = ""):
        context=context.upper()
        if any(c not in BASES for c in context): raise ValueError("LM context must be A/C/G/T")
        context=context[-self.context_window:]
        logits=self._logits(context)
        if len(logits)!=4: raise ValueError("LM must produce four DNA logits")
        logits=[x/self.temperature + float(self.calibration.get(b,0.0)) for x,b in zip(logits,BASES)]
        m=max(logits); ex=[math.exp(x-m) for x in logits]; s=sum(ex)
        return dict(zip(BASES,(x/s for x in ex)))
    __call__=probabilities
    def frequency_table(self, context="", allowed=None, total=TOTAL_FREQUENCY):
        p=self.probabilities(context)
        if allowed is not None:
            allowed=set(allowed); p={b:(p[b] if b in allowed else 0.0) for b in BASES}
        return quantize_frequencies(p,total)
    def metadata(self):
        config={"context_window":self.context_window,"temperature":self.temperature,"bos_id":self.bos_id,"token_ids":self.token_ids,"calibration":self.calibration}
        config["config_hash"]=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        return config
