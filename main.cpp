#include <cstdio>
#include <iostream>
#include <string>

#include "src/ColorNamer.hpp"

#ifndef COLOR_MODEL_PATH
#define COLOR_MODEL_PATH "models/color_model.bin"
#endif

// Usage:
//   something_crazy_001                 -> interactive: type color names, empty line quits
//   something_crazy_001 red "sea foam"  -> convert the given names
int main(int argc, char** argv) {
    try {
        const ColorNamer namer(COLOR_MODEL_PATH);

        auto show = [&](const std::string& name) {
            const RGB c = namer.toRGB(name);
            std::printf("%-28s -> (%.3f, %.3f, %.3f)  [%s]\n", ("\"" + name + "\"").c_str(), c.r,
                        c.g, c.b, namer.isKnownName(name) ? "table" : "AI");
        };

        if (argc > 1) {
            for (int i = 1; i < argc; ++i) show(argv[i]);
            return 0;
        }

        std::cout << "Enter a color name (empty line to quit):\n";
        for (std::string line; std::cout << "> " && std::getline(std::cin, line) && !line.empty();)
            show(line);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
