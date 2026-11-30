#pragma once
// ColorNamer: converts a free-text color name into RGB floats in [0, 1].
//
// How it works (see tools/train_color_model.py for the training side):
//   1. Known names (xkcd + CSS colors, ~1050 entries) are answered by exact lookup.
//   2. Anything else goes through the AI path:
//        WordPiece tokenizer  ->  pretrained static embeddings of the Hugging Face
//        model "minishlab/potion-base-8M" (mean-pooled, L2-normalized, 256-dim)
//        ->  small trained MLP  ->  (r, g, b), clamped to [0, 1].
//
// All data (vocabulary, embeddings, MLP weights, color table) is loaded from a
// single binary file produced by the Python training script. No external
// C++ dependencies are needed.

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct RGB {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

class ColorNamer {
public:
    // Throws std::runtime_error if the model file cannot be read or is malformed.
    explicit ColorNamer(const std::string& modelPath);

    // Main entry point: exact table lookup first, AI prediction otherwise.
    RGB toRGB(std::string_view colorName) const;

    // Always use the neural network (skip the lookup table).
    RGB predict(std::string_view colorName) const;

    // True if the name is in the built-in table of known colors.
    bool isKnownName(std::string_view colorName) const;

    // Exposed mainly for testing / debugging.
    std::vector<std::string> tokenize(std::string_view text) const;

private:
    struct Layer {
        uint32_t in = 0, out = 0;
        std::vector<float> W;  // row-major, out x in
        std::vector<float> b;  // out
    };

    std::vector<float> embed(std::string_view text) const;
    std::vector<int> wordPiece(const std::string& word) const;
    static std::string normalizeKey(std::string_view name);

    std::unordered_map<std::string, int> vocab_;
    std::vector<std::string> idToToken_;
    int unkId_ = -1;
    uint32_t dim_ = 0;
    std::vector<float> embeddings_;  // vocab x dim
    std::vector<Layer> layers_;
    std::unordered_map<std::string, RGB> knownColors_;
};
