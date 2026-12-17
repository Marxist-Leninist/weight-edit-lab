"""Reversible weight edits for the Weight Edit Lab.

Every edit is a delta applied to a live parameter and recorded as a spec
dict; `revert` restores the exact original tensor from a saved copy, so the
base model is never overwritten on disk and any edit can be undone
bit-for-bit.
"""
import torch


def _param(model, name):
    for n, p in model.named_parameters():
        if n == name:
            return p
    raise KeyError(name)


class Edit:
    def __init__(self, spec, saved):
        self.spec = spec          # JSON-serialisable description of the edit
        self._saved = saved       # {param_name: original tensor clone}

    def revert(self, model):
        with torch.no_grad():
            for name, tensor in self._saved.items():
                _param(model, name).copy_(tensor)


def apply_edit(model, spec):
    """Apply one edit spec to the model in place; return an Edit handle."""
    kind = spec["kind"]
    name = spec["param"]
    p = _param(model, name)
    saved = {name: p.detach().clone()}
    with torch.no_grad():
        if kind == "scale":
            p.mul_(spec["factor"])
        elif kind == "row_scale":
            p[spec["row"]].mul_(spec["factor"])
        elif kind == "low_rank":
            g = torch.Generator().manual_seed(spec["seed"])
            u = torch.randn(p.shape[0], 1, generator=g) / (p.shape[0] ** 0.5)
            v = torch.randn(1, p.shape[1], generator=g) / (p.shape[1] ** 0.5)
            p.add_(spec["alpha"] * (u @ v).to(p.dtype))
        elif kind == "rows_scale":
            for r in spec["rows"]:
                p[r].mul_(spec["factor"])
        else:
            raise ValueError(f"unknown edit kind {kind}")
    return Edit(spec, saved)


def candidate_edits(model, tokenizer):
    """The deterministic proposer sweep: a fixed menu of small edits.

    In the full entry the proposer is a Nexus-served model choosing from
    this same menu; the sweep exists so the loop is testable end to end
    without any external service.
    """
    names = dict(model.named_parameters())
    layers = sorted({int(n.split(".")[2]) for n in names
                     if n.startswith("model.layers.")})
    cands = []
    for layer in layers[:: max(1, len(layers) // 6)][:6]:
        base = f"model.layers.{layer}"
        for factor in (0.9, 1.1):
            cands.append({"kind": "scale", "param": f"{base}.self_attn.o_proj.weight",
                          "factor": factor})
            cands.append({"kind": "scale", "param": f"{base}.mlp.down_proj.weight",
                          "factor": factor})
        cands.append({"kind": "low_rank", "param": f"{base}.mlp.up_proj.weight",
                      "alpha": 0.05, "seed": 1000 + layer})
        cands.append({"kind": "low_rank", "param": f"{base}.mlp.up_proj.weight",
                      "alpha": -0.05, "seed": 1000 + layer})
    # digit-token embedding rows: arithmetic answers are digit tokens
    digit_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    for factor in (0.95, 1.05):
        cands.append({"kind": "rows_scale", "param": "model.embed_tokens.weight",
                      "rows": digit_ids, "factor": factor})
    return cands
