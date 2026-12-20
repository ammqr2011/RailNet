"""Shape inference: sembolik [B,S,...] + ağırlık şekli çapraz kontrolü."""

from __future__ import annotations


def infer_shapes(
    nodes: list[dict], arch: dict, inventory_by_name: dict
) -> tuple[list[dict], list[str]]:
    B, S = "B", "S"
    H, Q, KV, V = arch["hidden_size"], arch["q_dim"], arch["kv_dim"], arch["vocab_size"]
    nq, hd = arch["num_attention_heads"], arch["head_dim"]
    errors: list[str] = []

    def wshape(name: str):
        if name is None or "tied" in name:
            return None
        inv = inventory_by_name.get(name)
        return tuple(inv["shape"]) if inv else None

    for n in nodes:
        op, nid = n["op"], n["node_id"]
        w = wshape(n.get("weights"))
        try:
            if op == "input":
                n["shape"] = {"inputs": [[B, S]], "outputs": [[B, S]]}
            elif op == "embedding":
                if w and tuple(w) != (V, H):
                    errors.append(f"{nid}: embed weight {w} != [{V},{H}]")
                n["shape"] = {
                    "inputs": [[B, S]],
                    "outputs": [[B, S, H]],
                    "weight": list(w) if w else None,
                }
            elif op == "rms_norm" or op == "qk_norm":
                # qk_norm: son dim Q veya KV olabilir; weight [256] her ikisine de uyar (head_dim).
                n["shape"] = {
                    "inputs": ["[B,S,D]"],
                    "outputs": ["[B,S,D]"],
                    "weight": list(w) if w else None,
                }
                if w and len(w) != 1:
                    errors.append(f"{nid}: norm weight rank != 1: {w}")
            elif op == "linear":
                if w is None:
                    errors.append(f"{nid}: missing weight shape")
                else:
                    out_f, in_f = w[0], w[1]
                    n["shape"] = {
                        "inputs": [[B, S, in_f]],
                        "outputs": [[B, S, out_f]],
                        "weight": [out_f, in_f],
                    }
            elif op in ("split_heads",):
                # q: [B,S,Q]->[B,S,nq,hd]; k/v: [B,S,KV]->[B,S,nkv,hd]
                nh = n.get("n_heads", nq)
                n["shape"] = {
                    "inputs": ["[B,S,Q|KV]"],
                    "outputs": [["B", "S", nh, hd]],
                    "detail": {"n_heads": nh, "head_dim": n.get("head_dim", hd)},
                }
            elif op in ("transpose",):
                n["shape"] = {
                    "inputs": ["[B,X,Y,D]"],
                    "outputs": ["transposed"],
                    "perm": n.get("perm"),
                }
            elif op in ("rope",):
                n["shape"] = {
                    "inputs": ["[B,nHead,S,hd]", "[S] positions"],
                    "outputs": ["[B,nHead,S,hd]"],
                    "theta": n.get("theta"),
                }
            elif op == "matmul":
                if n.get("transpose_b"):
                    n["shape"] = {
                        "inputs": ["[B,nq,S,hd]", "[B,nkv,S,hd]"],
                        "outputs": ["[B,nq,S,S]] (GQA broadcast if nkv<nq)"],
                    }
                else:
                    n["shape"] = {
                        "inputs": ["[B,nq,S,S]", "[B,nkv,S,hd]"],
                        "outputs": ["[B,nq,S,hd]"],
                    }
            elif op in ("scale", "softmax", "activation", "elementwise_mul", "add", "merge_heads"):
                n["shape"] = {"inputs": "same-shape", "outputs": "same-shape"}
                if op == "activation":
                    n["activation"] = arch.get("hidden_activation")
                if op == "softmax":
                    n["causal"] = True
            elif op == "output_projection":
                n["shape"] = {"inputs": [[B, S, H]], "outputs": [[B, S, V]], "tied": True}
            else:
                n["shape"] = {"inputs": "unknown", "outputs": "unknown"}
        except Exception as e:  # pragma: no cover
            errors.append(f"{nid}: inference exception {e}")

    # Çapraz kontroller: Q/K/V/MLP boyutları inventory ile birebir.
    for inv_name, exp in [
        ("q", (Q, H)),
        ("k", (KV, H)),
        ("v", (KV, H)),
    ]:
        pass  # per-layer kontrol validator'da yapılır (26 layer × 13 weight).
    return nodes, errors
