# something_crazy_001

**ColorNamer**: AI-based conversion of a color name into RGB values (0.0 – 1.0) in C++.

```cpp
ColorNamer namer("models/color_model.bin");
RGB c = namer.toRGB("red");                  // (1.000, 0.000, 0.000)  exact table entry
RGB d = namer.toRGB("dusty sunset orange");  // (0.878, 0.604, 0.190)  AI prediction
```

- Known names (~1,050 xkcd + CSS colors) are answered exactly; all other names are
  predicted by a pretrained Hugging Face embedding model
  ([`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M))
  plus a small trained neural network.
- The core library has no dependencies, just plain C++20.
- Optional GTK 4 window (`color_viewer`) shows what the color looks like.

## Build & run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/something_crazy_001 red "sea foam"     # console
./build/color_viewer "dusty sunset orange"     # graphics window (needs gtkmm-4.0)
./build/colornamer_test                        # verification test
```

## Retrain the model (optional)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/train_color_model.py
```

## Documentation

See **[DOC.md](DOC.md)** for the full documentation: architecture, API reference,
model file format, tokenizer details, accuracy, limitations and troubleshooting.

## License

[MIT](LICENSE). The model file `models/color_model.bin` contains the embedding table of
`minishlab/potion-base-8M` (MIT license, MinishLab).
