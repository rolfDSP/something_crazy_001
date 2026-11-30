// Verifies that the C++ port reproduces the Python model's predictions
// (models/reference_predictions.txt, written by tools/train_color_model.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "ColorNamer.hpp"

int main() {
    const ColorNamer namer(COLOR_MODEL_PATH);
    int failures = 0, cases = 0;

    std::ifstream ref(REFERENCE_PATH);
    for (std::string line; std::getline(ref, line);) {
        std::istringstream ss(line);
        std::string name;
        float r, g, b;
        std::getline(ss, name, '\t');
        ss >> r >> g >> b;
        const RGB c = namer.predict(name);
        const float err = std::max({std::fabs(c.r - r), std::fabs(c.g - g), std::fabs(c.b - b)});
        const bool ok = err < 1e-4f;
        failures += !ok;
        ++cases;
        std::printf("%s %-22s C++ (%.4f, %.4f, %.4f)  Python (%.4f, %.4f, %.4f)\n", ok ? "OK  " : "FAIL",
                    name.c_str(), c.r, c.g, c.b, r, g, b);
    }

    // Exact table lookup must return the canonical value.
    const RGB red = namer.toRGB("  Red ");
    const bool redOk = red.r == 1.0f && red.g == 0.0f && red.b == 0.0f;
    failures += !redOk;
    ++cases;
    std::printf("%s toRGB(\"  Red \") == (1, 0, 0)\n", redOk ? "OK  " : "FAIL");

    std::printf("\n%d/%d passed\n", cases - failures, cases);
    return failures == 0 ? 0 : 1;
}
