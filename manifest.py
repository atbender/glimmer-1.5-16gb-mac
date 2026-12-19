import json

import gguf

r = gguf.GGUFReader("glimmer.gguf")
json.dump(
    {
        t.name: [t.data_offset, t.tensor_type.name, *map(int, t.shape[::-1])]
        for t in r.tensors
    },
    open("layout.json", "w"),
)
