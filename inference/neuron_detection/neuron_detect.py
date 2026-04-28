import argparse
import json
import math
from typing import Dict, List

import torch
from tqdm import tqdm
import os
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
if not hasattr(transformers, "TRANSFORMERS_CACHE"):
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        transformers.TRANSFORMERS_CACHE = HF_HUB_CACHE
    except Exception:
        transformers.TRANSFORMERS_CACHE = os.path.expanduser("~/.cache/huggingface/hub")
from transformer_lens import HookedTransformer


def load_prompts(json_path: str, prompt_key: str = "prompt") -> List[str]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [row[prompt_key] for row in data if isinstance(row, dict) and prompt_key in row and row[prompt_key]]


def get_scaled_topk(cfg):

    attn_sparsity = 0.0152
    ffn_sparsity = 0.0261
    
    top_number_attn = max(1, int(round(attn_sparsity * cfg.d_model)))
    top_number_ffn = max(1, int(round(ffn_sparsity * cfg.d_mlp)))
    
    top_number_layer = max(1, int(round((10 / 32) * cfg.n_layers)))
    
    return top_number_attn, top_number_ffn, top_number_layer

def attention_delta_importance(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    q: [seq, d_head]
    k: [seq, d_head]
    Returns per-dimension attention importance: [d_head]
    Implements Delta-shift style parallel score:
      || softmax((QK^T - Delta_i)/sqrt(d)) - softmax(QK^T/sqrt(d)) ||_2
    """
    d_head = q.size(-1)
    scale = 1.0 / math.sqrt(d_head)

    logits = (q @ k.transpose(0, 1)) * scale              
    base_probs = torch.softmax(logits, dim=-1)            

    delta = torch.einsum("pd,qd->dpq", q, k) * scale      
    shifted_probs = torch.softmax(logits.unsqueeze(0) - delta, dim=-1) 
    diff = shifted_probs - base_probs.unsqueeze(0)        
    return torch.linalg.vector_norm(diff, dim=(1, 2))   


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--data-path", default="train_samples_200.json")
    parser.add_argument("--output-path", default="neuron_scores_topk.json")
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--attn-seq-len", type=int, default=64, help="truncate seq length for attention Delta scoring")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--top-number-attn", type=int, default=None)
    parser.add_argument("--top-number-ffn", type=int, default=None)
    parser.add_argument("--top-number-layer", type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    prompts = load_prompts(args.data_path, args.prompt_key)
    if not prompts:
        raise ValueError(f"No prompts found with key='{args.prompt_key}' in {args.data_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = None
    if not args.no_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=quantization_config,
        device_map="cuda",
        torch_dtype=dtype,
        attn_implementation="eager",
    )
    hf_model.eval()

    tl_model = HookedTransformer.from_pretrained(
        args.model_id,
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
    )
    tl_model.eval()

    cfg = tl_model.cfg
    n_layers = cfg.n_layers
    d_model = cfg.d_model
    d_mlp = cfg.d_mlp

    auto_attn, auto_ffn, auto_layer = get_scaled_topk(cfg)
    top_number_attn = args.top_number_attn if args.top_number_attn is not None else auto_attn
    top_number_ffn = args.top_number_ffn if args.top_number_ffn is not None else auto_ffn
    top_number_layer = args.top_number_layer if args.top_number_layer is not None else auto_layer

    model_device = next(tl_model.parameters()).device
    down_col_norms: Dict[int, torch.Tensor] = {}
    for l in range(n_layers):
        w_out = tl_model.blocks[l].mlp.W_out.detach().to(torch.float32).to(model_device)  

    ffn_intersection = {l: torch.ones(d_mlp, dtype=torch.bool, device="cpu") for l in range(n_layers)}
    q_intersection = {l: torch.ones(d_model, dtype=torch.bool, device="cpu") for l in range(n_layers)}
    k_intersection = {l: torch.ones(d_model, dtype=torch.bool, device="cpu") for l in range(n_layers)}
    v_intersection = {l: torch.ones(d_model, dtype=torch.bool, device="cpu") for l in range(n_layers)}
    layer_scores = {l: 0.0 for l in range(n_layers)}

    hook_names = set()
    for l in range(n_layers):
        hook_names.add(f"blocks.{l}.mlp.hook_post")  
        hook_names.add(f"blocks.{l}.attn.hook_q")    
        hook_names.add(f"blocks.{l}.attn.hook_k")    
        hook_names.add(f"blocks.{l}.attn.hook_v") 

    def name_filter(name: str) -> bool:
        return name in hook_names

    with torch.no_grad():
        for prompt in tqdm(prompts, desc="Scoring prompts"):
            messages = [{"role": "user", "content": prompt}]
            prompt_formatted = tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            toks = tl_model.to_tokens(prompt_formatted, prepend_bos=False).to(model_device)

            _, cache = tl_model.run_with_cache(
                toks,
                names_filter=name_filter,
                remove_batch_dim=False,
            )

            for l in range(n_layers):
                post = cache[f"blocks.{l}.mlp.hook_post"][0].to(torch.float32) 
                ffn_imp = (torch.linalg.vector_norm(post, dim=0) * down_col_norms[l]).cpu()  
                
                k_ffn = min(top_number_ffn, ffn_imp.numel())
                
                prompt_active_ffn = torch.zeros_like(ffn_imp, dtype=torch.bool)
                prompt_active_ffn[torch.topk(ffn_imp, k=k_ffn).indices] = True
                
                ffn_intersection[l] &= prompt_active_ffn

                q = cache[f"blocks.{l}.attn.hook_q"][0].to(torch.float32)  
                k = cache[f"blocks.{l}.attn.hook_k"][0].to(torch.float32)  
                v = cache[f"blocks.{l}.attn.hook_v"][0].to(torch.float32)  

                if q.dim() != 3 or k.dim() != 3:
                    continue

                if q.shape[0] == toks.shape[1]: q = q.permute(1, 0, 2)
                if k.shape[0] == toks.shape[1]: k = k.permute(1, 0, 2)
                if v.shape[0] == toks.shape[1]: v = v.permute(1, 0, 2)
                if k.shape[0] != q.shape[0]:
                    rep = math.ceil(q.shape[0] / k.shape[0])
                    k = k.repeat_interleave(rep, dim=0)[: q.shape[0]]
                    v = v.repeat_interleave(rep, dim=0)[: q.shape[0]]

                n_heads, seq_len, d_head = q.shape

                per_head_qk = []
                for h in range(n_heads):
                    qh = q[h, :, :]
                    kh = k[h, :, :]
                    per_head_qk.append(attention_delta_importance(qh, kh))  

                qk_vec = torch.cat(per_head_qk, dim=0).cpu()  

                v_vec = torch.linalg.vector_norm(v, dim=1).flatten().cpu()

                if qk_vec.numel() < d_model:
                    qk_vec = torch.cat([qk_vec, torch.zeros(d_model - qk_vec.numel())], dim=0)
                elif qk_vec.numel() > d_model:
                    qk_vec = qk_vec[:d_model]
                    
                if v_vec.numel() < d_model:
                    v_vec = torch.cat([v_vec, torch.zeros(d_model - v_vec.numel())], dim=0)
                elif v_vec.numel() > d_model:
                    v_vec = v_vec[:d_model]

                prompt_active_q = torch.zeros_like(qk_vec, dtype=torch.bool)
                prompt_active_q[torch.topk(qk_vec, k=min(top_number_attn, qk_vec.numel())).indices] = True
                q_intersection[l] &= prompt_active_q

                prompt_active_k = torch.zeros_like(qk_vec, dtype=torch.bool)
                prompt_active_k[torch.topk(qk_vec, k=min(top_number_attn, qk_vec.numel())).indices] = True
                k_intersection[l] &= prompt_active_k

                prompt_active_v = torch.zeros_like(v_vec, dtype=torch.bool)
                prompt_active_v[torch.topk(v_vec, k=min(top_number_attn, v_vec.numel())).indices] = True
                v_intersection[l] &= prompt_active_v
                layer_scores[l] += float(ffn_imp.sum().item()) + float(qk_vec.sum().item()) + float(v_vec.sum().item())

            del cache

    topk_ffn = {}
    topk_q = {}
    topk_k = {}
    topk_v = {}
    for l in range(n_layers):
    
        topk_ffn[l] = torch.nonzero(ffn_intersection[l]).squeeze(-1).tolist()
        topk_q[l] = torch.nonzero(q_intersection[l]).squeeze(-1).tolist()
        topk_k[l] = torch.nonzero(k_intersection[l]).squeeze(-1).tolist()
        topk_v[l] = torch.nonzero(v_intersection[l]).squeeze(-1).tolist()

    sorted_layers = sorted(layer_scores.items(), key=lambda x: x[1], reverse=True)
    top_layers = [layer for layer, _ in sorted_layers[:top_number_layer]]

    out = {
        "model_id": args.model_id,
        "num_prompts": len(prompts),
        "prompt_key_used": args.prompt_key,
        "top_number_attn": top_number_attn,
        "top_number_ffn": top_number_ffn,
        "top_number_layer": top_number_layer,
        "top_q_indices_per_layer": {str(k): v for k, v in topk_q.items()},
        "top_k_indices_per_layer": {str(k): v for k, v in topk_k.items()},
        "top_v_indices_per_layer": {str(k): v for k, v in topk_v.items()},
        "top_ffn_indices_per_layer": {str(k): v for k, v in topk_ffn.items()},
        "top_layers": top_layers,
        "layer_scores": {str(k): float(v) for k, v in layer_scores.items()},
    }

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved: {args.output_path}")


if __name__ == "__main__":
    main()
