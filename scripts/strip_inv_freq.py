"""Remove `rotary_emb.inv_freq` buffers from a sharded safetensors checkpoint, in place.

Old Llama-2 HF exports store one such buffer per layer. They are derived from the config, not
learned, and Ollama <= 0.5.x counts them in the GGUF header but drops them on conversion, so the
model then fails to load with "wrong number of tensors; expected 403, got 363".

    python scripts/strip_inv_freq.py ~/models/llama2-13b-chat

Pure standard library (no safetensors/torch needed). Each shard is rewritten to a temporary file
and then swapped in, so an interrupted run leaves the original intact. Safe to run twice.
"""
import json
import os
import struct
import sys

DROP = "rotary_emb.inv_freq"
CHUNK = 64 << 20


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)), 8 + n


def strip_shard(path):
    header, data_start = read_header(path)
    drop = [k for k in header if DROP in k]
    if not drop:
        return 0
    keep = sorted((k for k in header if k != "__metadata__" and DROP not in k),
                  key=lambda k: header[k]["data_offsets"][0])

    new_header, spans, offset = {}, [], 0
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    for k in keep:
        begin, end = header[k]["data_offsets"]
        new_header[k] = {**header[k], "data_offsets": [offset, offset + end - begin]}
        spans.append((data_start + begin, end - begin))
        offset += end - begin

    raw = json.dumps(new_header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)  # keep the data section 8-byte aligned

    tmp = path + ".tmp"
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for start, length in spans:
            src.seek(start)
            while length:
                buf = src.read(min(CHUNK, length))
                if not buf:
                    raise IOError(f"{path}: unexpected end of file")
                dst.write(buf)
                length -= len(buf)
    os.replace(tmp, path)
    return len(drop)


def main(model_dir):
    model_dir = os.path.expanduser(model_dir)
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        index = json.load(open(index_path))
        shards = sorted(set(index["weight_map"].values()))
    else:
        index, shards = None, sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors"))

    total = 0
    for shard in shards:
        removed = strip_shard(os.path.join(model_dir, shard))
        print(f"{shard}: removed {removed}")
        total += removed

    if index is not None:
        before = len(index["weight_map"])
        index["weight_map"] = {k: v for k, v in index["weight_map"].items() if DROP not in k}
        if len(index["weight_map"]) != before:
            with open(index_path, "w") as f:
                json.dump(index, f, indent=2)
        print(f"index: {len(index['weight_map'])} tensors")
    print(f"total removed: {total}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
