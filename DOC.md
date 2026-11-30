# ColorNamer — AI-based Color Name → RGB Conversion in C++

ColorNamer converts a free-text color name such as `"red"`, `"navy"` or
`"dusty sunset orange"` into an RGB triple of floating-point numbers in the
range **0.0 – 1.0**.

```cpp
ColorNamer namer("models/color_model.bin");
RGB c = namer.toRGB("red");                  // (1.000, 0.000, 0.000)  exact table hit
RGB d = namer.toRGB("dusty sunset orange");  // (0.878, 0.604, 0.190)  AI prediction
```

It combines two methods:

1. **Exact lookup.** About 1,050 well-known color names (xkcd color survey + CSS4)
   return their exact color values.
2. **AI prediction.** Any other name goes through a pretrained Hugging Face
   embedding model (`minishlab/potion-base-8M`) and a small trained neural
   network that predicts R, G and B.

The C++ library is self-contained: **no external libraries** (no ONNX Runtime,
no libtorch). Everything the program needs at runtime is stored in a single
binary file, `models/color_model.bin` (~31 MB).

There is also a small **graphics window** (`color_viewer`, GTK 4) that shows
what the generated color looks like. See [section 6](#6-graphical-color-viewer).

---

## Table of contents

1. [Project layout](#1-project-layout)
2. [Quick start](#2-quick-start)
3. [How it works](#3-how-it-works)
4. [C++ API reference](#4-c-api-reference)
5. [Demo program (console)](#5-demo-program-console)
6. [Graphical color viewer](#6-graphical-color-viewer)
7. [Training the model](#7-training-the-model)
8. [Model file format](#8-model-file-format)
9. [Tokenizer details](#9-tokenizer-details)
10. [Testing and verification](#10-testing-and-verification)
11. [Accuracy and limitations](#11-accuracy-and-limitations)
12. [Customization and extension](#12-customization-and-extension)
13. [Integrating into other projects](#13-integrating-into-other-projects)
14. [Troubleshooting](#14-troubleshooting)
15. [Credits and licenses](#15-credits-and-licenses)

---

## 1. Project layout

```
something_crazy_001/
├── CMakeLists.txt                  Build definition (library, demo, test)
├── main.cpp                        Demo program (command line + interactive)
├── README.md                       Short overview (GitHub start page)
├── LICENSE                         MIT license
├── DOC.md                          This document
├── requirements.txt                Python packages for retraining
├── .gitignore / .gitattributes     Git settings (ignore build output, venv, IDE files)
├── gui/
│   └── color_viewer.cpp            GTK 4 window that shows the generated color
├── src/
│   ├── ColorNamer.hpp              Public interface (class ColorNamer, struct RGB)
│   └── ColorNamer.cpp              Implementation (loader, tokenizer, embedding, MLP)
├── tests/
│   └── colornamer_test.cpp         Checks that C++ reproduces the Python reference output
├── tools/
│   └── train_color_model.py        Trains the network and exports the model file
├── models/
│   ├── color_model.bin             Trained model (vocabulary, embeddings, MLP, color table)
│   └── reference_predictions.txt   Python reference outputs used by the test
└── .venv/                          Isolated Python environment for training (not needed at runtime)
```

---

## 2. Quick start

### Requirements

| Purpose | Requirement |
|---|---|
| Build & run (C++) | C++20 compiler (tested: g++ 13.3), CMake ≥ 3.20 |
| Graphics window (optional) | gtkmm-4.0 (tested: 4.10), `pkg-config`, a display (X11/Wayland, WSLg on Windows) |
| Retraining (optional) | Python ≥ 3.10 with `model2vec`, `scikit-learn`, `matplotlib` |

If gtkmm-4.0 is not installed, CMake prints a notice and skips the
`color_viewer` target. Everything else still builds.

### Build

From the command line:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

In **CLion**, open the project folder and reload the CMake project
(*File → Reload CMake Project*). The targets `something_crazy_001`,
`color_viewer` and `colornamer_test` will be available.

### Run

```bash
./build/something_crazy_001 red navy "dusty sunset orange"
```

```
"red"                        -> (1.000, 0.000, 0.000)  [table]
"navy"                       -> (0.000, 0.000, 0.502)  [table]
"dusty sunset orange"        -> (0.878, 0.604, 0.190)  [AI]
```

To see the color in a window:

```bash
./build/color_viewer "dusty sunset orange"
```

### Test

```bash
./build/colornamer_test        # expects "11/11 passed"
```

---

## 3. How it works

### 3.1 Overview

```
            "Dusty Sunset-Orange"
                     │
                     ▼
     ┌───────────────────────────────┐   hit
     │  normalize key + table lookup │ ─────────► exact RGB (e.g. "red" → 1,0,0)
     └───────────────────────────────┘
                     │ miss
                     ▼
     ┌───────────────────────────────┐
     │  BERT-style normalization     │  lower-case, strip accents, split
     │  + WordPiece tokenizer        │  → ["dusty", "sunset", "-", "orange"]
     └───────────────────────────────┘
                     │ token ids
                     ▼
     ┌───────────────────────────────┐
     │  Static embeddings            │  pretrained, from minishlab/potion-base-8M
     │  (29,528 tokens × 256 dims)   │  mean over tokens ([UNK] dropped), L2-normalize
     └───────────────────────────────┘
                     │ 256-dim vector
                     ▼
     ┌───────────────────────────────┐
     │  MLP  256 → 256 → 128 → 3     │  ReLU hidden layers, linear output
     └───────────────────────────────┘
                     │
                     ▼
            clamp to [0, 1] → RGB(0.878, 0.604, 0.190)
```

### 3.2 Why a static embedding model?

Hugging Face offers many text-embedding models. Most of them (BERT,
MiniLM, …) are transformers: running them from C++ needs a runtime such as
ONNX Runtime or libtorch, which adds hundreds of megabytes of dependencies.

`minishlab/potion-base-8M` is a **Model2Vec static embedding model**. It was
distilled from a sentence transformer, and its output is simply the average of
per-token vectors. This means:

- Running it is just a table lookup plus an average, which takes a few lines of C++.
- It still has the semantic knowledge of the original model: it knows that
  "crimson" is close to "red" and "ocean" is related to "blue".
- It is fast (microseconds per name) and needs no GPU.

### 3.3 The regression network

The embedding says what a name *means*, but not what color it is. A
small multilayer perceptron (MLP), trained with scikit-learn, maps the
256-dimensional embedding to three numbers:

| Layer | Size | Activation |
|---|---|---|
| Input | 256 | – |
| Hidden 1 | 256 | ReLU |
| Hidden 2 | 128 | ReLU |
| Output | 3 (R, G, B) | linear, then clamped to [0, 1] |

Training data: **1,048 unique color names** with known RGB values:

- the **xkcd color survey** (~950 crowd-sourced names such as "dusty rose" or "puke green"),
- the **CSS4 named colors** (148 names such as "tomato" or "rebeccapurple").

Both come with matplotlib. If a name appears in both sets, the CSS value wins,
so `"red"` is exactly `(1, 0, 0)`.

### 3.4 Lookup table vs. AI

The network learns general patterns, so it gives *approximate* answers
even for names it was trained on (e.g. `predict("red")` ≈ `(0.874, 0.047, 0.001)`).
For this reason `toRGB()` checks the exact table first and uses the network
only for unknown names. Use `predict()` if you always want the network's
answer.

---

## 4. C++ API reference

Header: `src/ColorNamer.hpp`

### `struct RGB`

```cpp
struct RGB {
    float r = 0.0f;   // red   in [0, 1]
    float g = 0.0f;   // green in [0, 1]
    float b = 0.0f;   // blue  in [0, 1]
};
```

### `class ColorNamer`

#### Constructor

```cpp
explicit ColorNamer(const std::string& modelPath);
```

Loads the model file. Throws `std::runtime_error` if:

- the file cannot be opened,
- the file does not start with the magic bytes `CNRGB1\0\0`,
- the file is truncated or corrupt,
- the layer sizes do not fit together or the network does not output 3 values.

Loading reads ~31 MB and takes well under a second. Create **one** instance
and reuse it. Do not construct it for every call.

#### `RGB toRGB(std::string_view colorName) const`

Main entry point. Returns the exact table value if the name is known
(case-insensitive, surrounding and repeated whitespace ignored); otherwise
returns the network's prediction.

```cpp
namer.toRGB("Red");          // (1, 0, 0)          table
namer.toRGB("  light  blue") // xkcd "light blue"  table
namer.toRGB("rusty brown");  // (0.499, 0.273, 0)  AI
```

#### `RGB predict(std::string_view colorName) const`

Always uses the neural network and skips the table. Useful for testing or
for consistent "smooth" behavior.

#### `bool isKnownName(std::string_view colorName) const`

Returns `true` if `toRGB()` would answer from the table.

#### `std::vector<std::string> tokenize(std::string_view text) const`

Returns the WordPiece tokens for a string, mainly for debugging:

```cpp
namer.tokenize("Café au lait");   // {"cafe", "au", "lai", "##t"}
```

### Input encoding

Input strings are expected in **UTF-8**. Invalid byte sequences are treated
as replacement characters and ignored.

### Thread safety

After construction all public methods are `const` and do not change any
shared state. One `ColorNamer` instance can safely be used from several
threads at the same time.

### Performance notes

- Memory: ~31 MB for the embeddings plus ~2 MB for the vocabulary hash map.
- A prediction costs a few token lookups and ~100k multiply-adds, which takes
  microseconds on a modern CPU.

---

## 5. Demo program (console)

`main.cpp` builds into `something_crazy_001`.

**Command-line mode**: every argument is converted:

```bash
./build/something_crazy_001 lemon "fresh grass" "dark night sky"
```

**Interactive mode**: start without arguments, type names, and enter an empty line to quit:

```
Enter a color name (empty line to quit):
> swamp green
"swamp green"                -> (0.428, 0.512, 0.054)  [AI]
>
```

The suffix shows whether the answer came from the `[table]` or from the `[AI]`.

The model path is compiled in as an absolute path through the CMake definition
`COLOR_MODEL_PATH`, so the program works from any working directory. If the
macro is not defined, it falls back to the relative path
`models/color_model.bin`.

---

## 6. Graphical color viewer

`gui/color_viewer.cpp` builds into `color_viewer`, a small GTK 4 window that
shows what a generated color looks like.

### Usage

```bash
./build/color_viewer                        # start with an empty swatch
./build/color_viewer "dusty sunset orange"  # start showing this color
```

Type a color name into the input field and press **Enter**, or click **Show**.

### Window layout

```
┌──────────────────────────────────────────────┐
│ [ dusty sunset orange              ] [Show]  │  input field + button
│ ┌──────────────────────────────────────────┐ │
│ │                                          │ │
│ │          color swatch (resizable)        │ │  filled with the RGB result
│ │                                          │ │
│ └──────────────────────────────────────────┘ │
│ RGB float : (0.878, 0.604, 0.190)            │
│ RGB 0-255 : (224, 154, 48)                   │
│ Hex       : #E09A30                          │  values can be selected and copied
│ Source    : AI prediction                    │  or "exact table entry"
└──────────────────────────────────────────────┘
```

- The **swatch** is a rounded rectangle drawn with Cairo. It grows with the
  window. A thin gray border keeps very light colors (e.g. "white") visible.
- The **values** are shown in three forms: floats as returned by `toRGB()`,
  8-bit integers (`round(v × 255)`), and a hex code for HTML/CSS.
- **Source** tells you whether the color came from the exact table or from
  the neural network (`isKnownName()`).
- The text is selectable, so you can copy values into other programs.

### Implementation notes

- It uses `toRGB()`, so table names are exact and other names are predicted by the AI.
- The `ColorNamer` model is loaded once at startup. If the model file is missing,
  the program prints an error and exits with code 1 before any window opens.
- Only the first command-line argument is used, as the initial color name. It
  is not passed on to GTK, because GTK would otherwise try to open it as a file.
- The application runs with `NON_UNIQUE`, so several windows can be open at the same time.
- Build integration: CMake finds gtkmm through `pkg-config`
  (`pkg_check_modules(GTKMM4 IMPORTED_TARGET gtkmm-4.0)`). The target is built
  only if gtkmm is found.

### Running under WSL2 (Windows)

On Windows 11 with WSLg, the window opens directly on the Windows desktop with no
extra setup. You may see these console messages:

```
libEGL warning: DRI3 error: Could not get DRI3 device
libEGL warning: Ensure your X server supports DRI3 to get accelerated rendering
```

They are harmless: GTK just falls back to software rendering, which is more
than fast enough for this window. To hide them, run
`./build/color_viewer 2>/dev/null`.

---

## 7. Training the model

The trained model is already in `models/color_model.bin`. You only need to
retrain if you change the training data or the network.

### 7.1 Setting up the Python environment

The project contains an isolated virtual environment in `.venv/`. To create it
again from scratch:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` pins the exact package versions used to create the shipped
model. The `.venv/` folder itself is not stored in Git (see `.gitignore`).

On first use, the pretrained model `minishlab/potion-base-8M` (~30 MB) is
downloaded from Hugging Face and stored in the local Hugging Face cache
(`~/.cache/huggingface`).

### 7.2 Running the training

```bash
.venv/bin/python tools/train_color_model.py
```

Sample output:

```
1048 color names, embedding dim 256
held-out mean abs error per channel: 0.122  (0..1 scale)
wrote .../models/color_model.bin (30.9 MB)
  red                    -> (0.874, 0.047, 0.001)
  dusty sunset orange    -> (0.878, 0.604, 0.190)
  ...
```

Training takes a few seconds on a CPU.

### 7.3 What the script does

1. Loads the pretrained static model and its tokenizer.
2. Builds the color table from matplotlib's `XKCD_COLORS` and `CSS4_COLORS`.
   Names are normalized (lower-case, single spaces).
3. Embeds each name: tokenize without special tokens → drop `[UNK]` → average → L2-normalize.
   (The C++ code uses exactly the same steps.)
4. **Quality estimate:** trains a test model on 85 % of the names and measures
   the mean absolute error on the other 15 %.
5. Trains the **final** model on all names.
6. Writes `models/color_model.bin` (see [section 8](#8-model-file-format)).
7. Writes `models/reference_predictions.txt` with the network's outputs for 10
   sample names. The C++ test uses these values.

### 7.4 Hyperparameters

Defined in `make_mlp()` in the training script:

| Parameter | Value |
|---|---|
| `hidden_layer_sizes` | `(256, 128)` |
| `activation` | `relu` (the C++ code only supports ReLU) |
| `alpha` (L2 regularization) | `1e-3` |
| `learning_rate_init` | `1e-3` |
| `max_iter` | `3000` |
| `random_state` | `0` (reproducible) |

You can change the number and size of hidden layers freely: the C++ loader
reads the layer structure from the file. The activation must stay ReLU, unless
you also change `ColorNamer::predict()`.

> **Important:** after retraining, run `colornamer_test` again. The reference file
> is rewritten together with the model, so the two always belong together.

---

## 8. Model file format

`models/color_model.bin` is a little-endian binary file. Strings are stored as
`uint16` byte length followed by UTF-8 bytes (no terminator).

| # | Field | Type | Notes |
|---|---|---|---|
| 1 | magic | 8 bytes | `"CNRGB1\0\0"` |
| 2 | vocab_size | uint32 | 29,528 |
| 3 | tokens | vocab_size × string | in token-id order (id = position) |
| 4 | unk_id | uint32 | id of `[UNK]` (1) |
| 5 | dim | uint32 | embedding dimension (256) |
| 6 | embeddings | vocab_size × dim × float32 | row-major, one row per token |
| 7 | n_layers | uint32 | 3 |
| 8 | per layer: in, out | uint32, uint32 | `in` of layer 0 must equal `dim` |
| 9 | per layer: W | out × in × float32 | row-major (out rows) |
| 10 | per layer: b | out × float32 | bias |
| 11 | n_colors | uint32 | 1,048 |
| 12 | per color: name, r, g, b | string, 3 × float32 | normalized name |

The loader checks the magic bytes, the layer sizes, and that the last layer
has 3 outputs. The format assumes a little-endian host (x86, x86-64 and ARM
in its usual configuration).

---

## 9. Tokenizer details

The AI path only works if the C++ code splits text into **exactly** the same
tokens as the Hugging Face tokenizer used during training. `ColorNamer`
implements the BERT tokenizer pipeline (`BertNormalizer` + `BertPreTokenizer`
+ `WordPiece`) used by `potion-base-8M`:

1. **Cleaning:** control characters are removed. Whitespace (space, tab,
   newline, NBSP, ideographic space) separates words.
2. **Lower-casing and accent stripping** for ASCII and Latin-1:
   `É → e`, `ü → u`, `ç → c`, `ñ → n`, `ÿ → y`.
   Characters without a decomposition stay as they are (`æ`, `ø`, `ß`, `ð`, `þ`),
   just like in Hugging Face.
3. **Punctuation splitting:** ASCII punctuation, Latin-1 punctuation (`« » ¿ ¡ · …`)
   and the general punctuation block (`– — ' " … ‰`) become separate tokens.
4. **WordPiece:** greedy longest-match-first. Continuation pieces get the prefix `##`.
   If a word cannot be split completely, or is longer than 100 characters, it becomes `[UNK]`.

Examples:

| Input | Tokens |
|---|---|
| `Dusty sunset-orange` | `dusty` `sunset` `-` `orange` |
| `café au lait` | `cafe` `au` `lai` `##t` |
| `Crème brûlée` | `cr` `##eme` `br` `##ule` `##e` |
| `blue/green!!` | `blue` `/` `green` `!` `!` |

**Known difference from Hugging Face:** accent stripping and lower-casing
outside Latin-1 (e.g. Greek, Cyrillic, Vietnamese) and CJK character
splitting are not implemented. Such text may be tokenized differently.
It was not part of the training data anyway, so predictions for it are not
meaningful.

**Verification:** the C++ tokenizer was compared against the original Hugging
Face tokenizer on 1,109 inputs (all training names plus special cases with
accents, punctuation, odd whitespace and long nonsense words): **1109/1109 identical**.

---

## 10. Testing and verification

### `colornamer_test`

```bash
./build/colornamer_test
```

The test:

- reads `models/reference_predictions.txt` (written by the Python script),
- runs `predict()` for each name and requires a maximum difference
  below `1e-4` per channel compared to Python,
- checks that `toRGB("  Red ")` returns exactly `(1, 0, 0)`.

Current result: **11/11 passed**. The C++ and Python outputs match to at least
4 decimal places, which confirms that tokenizer, embedding, network and file
format all work correctly.

The exit code is `0` on success and `1` on failure, so the test can be used in
scripts or CI.

---

## 11. Accuracy and limitations

### Accuracy

- **Known names:** exact (table lookup).
- **Unseen names:** mean absolute error of about **0.12 per channel** (on a
  0–1 scale), measured on 15 % of the names held out from training.
  In practice the general hue and brightness are usually right, while saturation
  and fine shades vary.

Sample predictions for names not in the table:

| Input | Prediction (R, G, B) |
|---|---|
| dusty sunset orange | 0.878, 0.604, 0.190 |
| rusty brown | 0.499, 0.273, 0.000 |
| fresh grass | 0.329, 0.688, 0.173 |
| dark night sky | 0.140, 0.313, 0.503 |
| Ocean-Blue | 0.047, 0.426, 0.591 |
| blood | 0.454, 0.000, 0.019 |

### Limitations

- **English only.** The training data is English. Other languages sometimes
  work by chance ("Meerblau" → bluish), but don't rely on it.
- **Unrecognizable input** (e.g. `"xyzzy"`): the result is a grayish average color
  (≈ 0.56, 0.58, 0.51). If no token is known at all, the embedding is a zero
  vector and the network returns its bias-based default. There is currently
  **no confidence value**. Use `isKnownName()` to at least tell table hits
  from AI guesses.
- **Brand and product names** ("Ferrari red", "Tiffany blue") work only as far as
  the embedding model happens to know them.
- **Ambiguous words** get an average color. For example, "orange" in a context
  other than color is not distinguishable.
- **RGB regression:** the network minimizes the error in RGB space, which does not
  exactly match how humans see color differences (see [12.3](#123-ideas-for-improvement)).
- **Size:** the model file is ~31 MB, mainly the embedding table.

---

## 12. Customization and extension

### 12.1 Adding your own colors

Edit `load_color_table()` in `tools/train_color_model.py`:

```python
def load_color_table():
    table = {}
    ...
    # own entries (values in 0..1)
    table[normalize_name("corporate blue")] = (0.05, 0.20, 0.55)
    table[normalize_name("Signalrot")]      = (0.61, 0.14, 0.13)
    return table
```

Then retrain. New entries become **exact table hits** and also improve the
network's predictions for similar names.

Larger datasets with color names (e.g. RAL, Pantone-like lists, or other
languages) can be added the same way. More data has the biggest effect on accuracy.

### 12.2 Using a different static embedding model

Any Model2Vec model with a BERT WordPiece tokenizer can be used by changing
`MODEL_ID` in the training script, for example a larger potion model. The C++
code reads the vocabulary and dimension from the file, so it needs no changes.
Models with a different tokenizer type (BPE, Unigram, …) would require a new
tokenizer in C++.

### 12.3 Ideas for improvement

- **Train in CIE Lab space** instead of RGB, and convert back to RGB in C++.
  Lab errors match human perception better.
- **Sigmoid output** instead of clamping, to keep predictions in range in a smooth way.
- **Confidence value:** e.g. the share of non-`[UNK]` tokens, or the distance to
  the nearest known color name in embedding space.
- **Nearest-neighbor mode:** return the color of the closest table entry in
  embedding space. This is easy to explain and never "invents" colors.
- **Smaller model file:** store embeddings as float16 (~15 MB), or keep only
  tokens that are relevant for colors.

---

## 13. Integrating into other projects

The library has two source files and no dependencies.

**Option A: copy the files**

Copy `src/ColorNamer.hpp`, `src/ColorNamer.cpp` and `models/color_model.bin`
into your project and compile `ColorNamer.cpp` with C++20.

**Option B: CMake subdirectory**

```cmake
add_subdirectory(path/to/something_crazy_001)
target_link_libraries(my_app PRIVATE colornamer)
```

(The demo, viewer and test targets are built too. Exclude them if you don't need them.)

The `colornamer` library itself never depends on GTK. Only the optional
`color_viewer` program does.

**Shipping the model:** the application must be able to find
`color_model.bin` at runtime. Pass the path to the constructor, e.g. from a
configuration file or relative to the executable.

---

## 14. Troubleshooting

| Problem | Cause / solution |
|---|---|
| `CMake 3.20 or higher is required` | Update CMake or use the version bundled with CLion. |
| `cannot open model file` | Wrong path. Check `COLOR_MODEL_PATH`, or pass an absolute path. |
| `not a color model file` | The file isn't from `train_color_model.py`, or it is damaged. Retrain. |
| `model file truncated or corrupt` | Incomplete copy or download. Retrain or copy again. |
| `colornamer_test` fails after retraining | The model and the reference file don't belong together, or the C++ code was changed. Retrain (it writes both files) and rebuild. |
| `ModuleNotFoundError: model2vec` | Run the script with `.venv/bin/python`, not the system Python. |
| Hugging Face download fails | Internet access is needed on first run. After that, the model is loaded from `~/.cache/huggingface`. |
| Strange results for non-English text | See [section 11](#11-accuracy-and-limitations): the model was trained on English only. |
| `color_viewer` target missing | gtkmm-4.0 was not found when CMake ran. Install it (`sudo apt install libgtkmm-4.0-dev`) and reload/re-run CMake. |
| `cannot open display` / no window appears | No graphical session. On WSL2 you need Windows 11 with WSLg (`echo $DISPLAY` should print e.g. `:0`); on remote SSH use X forwarding (`ssh -X`). |
| `libEGL warning: DRI3 error ...` | Harmless on WSLg: GTK falls back to software rendering. See [section 6](#6-graphical-color-viewer). |

---

## 15. Credits and licenses

This project is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

- **Pretrained embeddings:** [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M)
  by MinishLab (Model2Vec), MIT license. Check the model card for current terms.
- **Tokenizer vocabulary:** derived from BERT (`bert-base-uncased`), Apache 2.0.
- **xkcd color survey** names: by Randall Munroe, public domain (CC0), via matplotlib.
- **CSS4 color names:** W3C CSS Color Module, via matplotlib.
- **Libraries used for training:** model2vec, scikit-learn, matplotlib, NumPy.
- **Graphics window:** GTK 4 and gtkmm-4.0 (with Cairo), LGPL. They are
  linked dynamically, from the system packages.

If you redistribute `color_model.bin`, it contains the embedding table from
potion-base-8M, so its license applies to that part.
