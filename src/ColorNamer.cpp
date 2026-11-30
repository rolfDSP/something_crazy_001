#include "ColorNamer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace {

// ---------------------------------------------------------------- file reading
class Reader {
public:
    explicit Reader(const std::string& path) : in_(path, std::ios::binary) {
        if (!in_) throw std::runtime_error("ColorNamer: cannot open model file: " + path);
    }
    template <typename T>
    T read() {
        T v{};
        bytes(&v, sizeof(T));  // file is little-endian, as are x86/ARM hosts
        return v;
    }
    std::string str() {
        auto len = read<uint16_t>();
        std::string s(len, '\0');
        bytes(s.data(), len);
        return s;
    }
    void floats(std::vector<float>& v, size_t n) {
        v.resize(n);
        bytes(v.data(), n * sizeof(float));
    }
    void bytes(void* dst, size_t n) {
        if (!in_.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)))
            throw std::runtime_error("ColorNamer: model file truncated or corrupt");
    }

private:
    std::ifstream in_;
};

// ---------------------------------------------------- BERT-style normalization
// Decode one UTF-8 code point starting at s[i]; advances i. Invalid bytes -> U+FFFD.
char32_t nextCodePoint(std::string_view s, size_t& i) {
    auto c = static_cast<unsigned char>(s[i++]);
    if (c < 0x80) return c;
    int extra = (c >= 0xF0) ? 3 : (c >= 0xE0) ? 2 : (c >= 0xC0) ? 1 : -1;
    if (extra < 0) return 0xFFFD;
    char32_t cp = c & (0x3F >> extra);
    for (int k = 0; k < extra; ++k) {
        if (i >= s.size() || (static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) return 0xFFFD;
        cp = (cp << 6) | (static_cast<unsigned char>(s[i++]) & 0x3F);
    }
    return cp;
}

void appendUtf8(std::string& out, char32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// Lower-case + strip accents, like the HF BertNormalizer (lowercase=True).
// Handles ASCII and Latin-1 (covers German/French/Spanish/... color names).
char32_t lowerAndStrip(char32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0xC0 && cp <= 0xDE && cp != 0xD7) cp += 0x20;  // Latin-1 upper -> lower
    if (cp >= 0xE0 && cp <= 0xFF) {
        //                     à  á  â  ã  ä  å  æ      ç  è  é  ê  ë  ì  í  î  ï
        static const char32_t map[32] = {
            'a', 'a', 'a', 'a', 'a', 'a', 0xE6, 'c', 'e', 'e', 'e', 'e', 'i', 'i', 'i', 'i',
            // ð    ñ    ò    ó    ô    õ    ö    ÷     ø    ù    ú    û    ü    ý    þ    ÿ
            0xF0, 'n', 'o', 'o', 'o', 'o', 'o', 0xF7, 0xF8, 'u', 'u', 'u', 'u', 'y', 0xFE, 'y'};
        return map[cp - 0xE0];
    }
    return cp;
}

bool isWhitespace(char32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0xA0 || cp == 0x3000;
}

bool isControl(char32_t cp) { return cp == 0 || cp == 0xFFFD || (cp < 0x20) || (cp >= 0x7F && cp < 0xA0); }

bool isPunctuation(char32_t cp) {
    // BERT treats all non-alphanumeric ASCII as punctuation, plus Unicode P* categories
    // (we cover the common Latin-1 / general punctuation ranges).
    return (cp >= 33 && cp <= 47) || (cp >= 58 && cp <= 64) || (cp >= 91 && cp <= 96) ||
           (cp >= 123 && cp <= 126) || cp == 0xA1 || cp == 0xA7 || cp == 0xAB || cp == 0xB6 ||
           cp == 0xB7 || cp == 0xBB || cp == 0xBF || (cp >= 0x2010 && cp <= 0x2027) ||
           (cp >= 0x2030 && cp <= 0x205E);
}

}  // namespace

// ============================================================== ColorNamer

ColorNamer::ColorNamer(const std::string& modelPath) {
    Reader r(modelPath);

    char magic[8];
    r.bytes(magic, sizeof magic);
    if (std::memcmp(magic, "CNRGB1\0\0", 8) != 0)
        throw std::runtime_error("ColorNamer: not a color model file: " + modelPath);

    const auto vocabSize = r.read<uint32_t>();
    idToToken_.reserve(vocabSize);
    vocab_.reserve(vocabSize);
    for (uint32_t i = 0; i < vocabSize; ++i) {
        idToToken_.push_back(r.str());
        vocab_.emplace(idToToken_.back(), static_cast<int>(i));
    }
    unkId_ = static_cast<int>(r.read<uint32_t>());
    dim_ = r.read<uint32_t>();
    r.floats(embeddings_, static_cast<size_t>(vocabSize) * dim_);

    const auto nLayers = r.read<uint32_t>();
    uint32_t expectedIn = dim_;
    for (uint32_t l = 0; l < nLayers; ++l) {
        Layer layer;
        layer.in = r.read<uint32_t>();
        layer.out = r.read<uint32_t>();
        if (layer.in != expectedIn) throw std::runtime_error("ColorNamer: inconsistent layer sizes");
        r.floats(layer.W, static_cast<size_t>(layer.in) * layer.out);
        r.floats(layer.b, layer.out);
        expectedIn = layer.out;
        layers_.push_back(std::move(layer));
    }
    if (expectedIn != 3) throw std::runtime_error("ColorNamer: network must output 3 values");

    const auto nColors = r.read<uint32_t>();
    knownColors_.reserve(nColors);
    for (uint32_t i = 0; i < nColors; ++i) {
        std::string name = r.str();
        RGB c;
        c.r = r.read<float>();
        c.g = r.read<float>();
        c.b = r.read<float>();
        knownColors_.emplace(std::move(name), c);
    }
}

std::string ColorNamer::normalizeKey(std::string_view name) {
    // lower-case, trim, collapse runs of whitespace to a single space
    std::string out;
    bool pendingSpace = false;
    for (size_t i = 0; i < name.size();) {
        char32_t cp = nextCodePoint(name, i);
        if (isWhitespace(cp)) {
            pendingSpace = !out.empty();
            continue;
        }
        if (pendingSpace) out += ' ';
        pendingSpace = false;
        if (cp >= 'A' && cp <= 'Z') cp += 32;
        appendUtf8(out, cp);
    }
    return out;
}

bool ColorNamer::isKnownName(std::string_view colorName) const {
    return knownColors_.count(normalizeKey(colorName)) != 0;
}

RGB ColorNamer::toRGB(std::string_view colorName) const {
    if (auto it = knownColors_.find(normalizeKey(colorName)); it != knownColors_.end())
        return it->second;
    return predict(colorName);
}

std::vector<std::string> ColorNamer::tokenize(std::string_view text) const {
    std::vector<std::string> tokens;
    for (const std::string& word : [&] {
             // Basic tokenizer: normalize, split on whitespace, split off punctuation.
             std::vector<std::string> words;
             std::string cur;
             auto flush = [&] {
                 if (!cur.empty()) words.push_back(std::move(cur));
                 cur.clear();
             };
             for (size_t i = 0; i < text.size();) {
                 char32_t cp = nextCodePoint(text, i);
                 if (isWhitespace(cp)) { flush(); continue; }
                 if (isControl(cp)) continue;
                 cp = lowerAndStrip(cp);
                 if (isPunctuation(cp)) {
                     flush();
                     appendUtf8(cur, cp);
                     flush();
                     continue;
                 }
                 appendUtf8(cur, cp);
             }
             flush();
             return words;
         }()) {
        for (int id : wordPiece(word)) tokens.push_back(idToToken_[id]);
    }
    return tokens;
}

// Greedy longest-match-first WordPiece, exactly as in HF/BERT.
std::vector<int> ColorNamer::wordPiece(const std::string& word) const {
    // Work on code point boundaries so multi-byte characters are never split.
    std::vector<size_t> bounds;  // byte offsets of code point starts, plus end
    for (size_t i = 0; i < word.size();) {
        bounds.push_back(i);
        nextCodePoint(word, i);
    }
    bounds.push_back(word.size());
    const size_t nChars = bounds.size() - 1;
    if (nChars > 100) return {unkId_};

    std::vector<int> ids;
    size_t start = 0;
    while (start < nChars) {
        size_t end = nChars;
        int found = -1;
        while (start < end) {
            std::string sub = word.substr(bounds[start], bounds[end] - bounds[start]);
            if (start > 0) sub.insert(0, "##");
            if (auto it = vocab_.find(sub); it != vocab_.end()) {
                found = it->second;
                break;
            }
            --end;
        }
        if (found < 0) return {unkId_};  // whole word becomes [UNK]
        ids.push_back(found);
        start = end;
    }
    return ids;
}

std::vector<float> ColorNamer::embed(std::string_view text) const {
    std::vector<float> v(dim_, 0.0f);
    int count = 0;
    for (const std::string& tok : tokenize(text)) {
        const int id = vocab_.at(tok);
        if (id == unkId_) continue;
        const float* row = &embeddings_[static_cast<size_t>(id) * dim_];
        for (uint32_t d = 0; d < dim_; ++d) v[d] += row[d];
        ++count;
    }
    if (count == 0) return v;  // nothing recognizable -> zero vector (network still answers)
    double norm = 0.0;
    for (float x : v) norm += static_cast<double>(x) * x;  // mean then L2-normalize == sum then normalize
    norm = std::sqrt(norm);
    if (norm > 0.0)
        for (float& x : v) x = static_cast<float>(x / norm);
    return v;
}

RGB ColorNamer::predict(std::string_view colorName) const {
    std::vector<float> x = embed(colorName);
    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer& L = layers_[l];
        std::vector<float> y(L.b);
        for (uint32_t o = 0; o < L.out; ++o) {
            const float* w = &L.W[static_cast<size_t>(o) * L.in];
            float acc = 0.0f;
            for (uint32_t i = 0; i < L.in; ++i) acc += w[i] * x[i];
            y[o] += acc;
        }
        if (l + 1 < layers_.size())  // ReLU on hidden layers, identity on output
            for (float& t : y) t = std::max(t, 0.0f);
        x = std::move(y);
    }
    auto clamp01 = [](float t) { return std::clamp(t, 0.0f, 1.0f); };
    return {clamp01(x[0]), clamp01(x[1]), clamp01(x[2])};
}
