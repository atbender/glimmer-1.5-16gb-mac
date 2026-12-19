from gguf import GGMLQuantizationType, dequantize

from convert import mx, quant, read

for key in [
    "output",
    "blk.0.attn_q",
    "blk.0.ffn_up",
    "blk.0.ffn_gate",
    "blk.0.ffn_down",
]:
    x = read(key)[:256]
    y = mx.array(dequantize(x, GGMLQuantizationType.Q4_K))
    for bits, g in [(4, 128), (3, 128), (3, 64)]:
        q = quant(x, bits, g)

        def err(w, s, b):
            z = mx.dequantize(w, s, b, bits=bits, group_size=g)
            return round(mx.sqrt(((z - y) ** 2).sum() / (y**2).sum()).item(), 5)

        print(
            key,
            bits,
            g,
            err(*q.values()),
            err(*mx.quantize(y.astype(mx.float16), bits=bits, group_size=g)),
            flush=True,
        )
