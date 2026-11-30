// color_viewer: small GTK 4 window that shows the color predicted by ColorNamer.
//
//   color_viewer                 -> start with an empty swatch
//   color_viewer "sea foam"      -> start showing that color
//
// Type a color name and press Enter (or click "Show"). The swatch is filled
// with the resulting color; below it the RGB floats, 0-255 values, hex code
// and the source (exact table hit or AI prediction) are shown.
#include <gtkmm.h>

#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>

#include "ColorNamer.hpp"

#ifndef COLOR_MODEL_PATH
#define COLOR_MODEL_PATH "models/color_model.bin"
#endif

namespace {

int to255(float v) { return static_cast<int>(std::lround(v * 255.0f)); }

std::string toHex(const RGB& c) {
    char buf[8];
    std::snprintf(buf, sizeof buf, "#%02X%02X%02X", to255(c.r), to255(c.g), to255(c.b));
    return buf;
}

class ColorWindow : public Gtk::Window {
public:
    ColorWindow(const ColorNamer& namer, const std::string& initialName) : namer_(namer) {
        set_title("ColorNamer");
        set_default_size(420, 360);

        box_.set_margin(12);
        box_.set_spacing(10);
        set_child(box_);

        // --- input row
        entry_.set_placeholder_text("Type a color name, e.g. dusty sunset orange");
        entry_.set_hexpand(true);
        entry_.signal_activate().connect(sigc::mem_fun(*this, &ColorWindow::update));
        button_.set_label("Show");
        button_.signal_clicked().connect(sigc::mem_fun(*this, &ColorWindow::update));
        inputRow_.set_spacing(6);
        inputRow_.append(entry_);
        inputRow_.append(button_);
        box_.append(inputRow_);

        // --- color swatch
        swatch_.set_expand(true);
        swatch_.set_content_height(200);
        swatch_.set_draw_func(sigc::mem_fun(*this, &ColorWindow::drawSwatch));
        box_.append(swatch_);

        // --- result text
        info_.set_selectable(true);  // allow copying the values
        info_.set_xalign(0.0f);
        info_.set_markup("<tt>Enter a color name above.</tt>");
        box_.append(info_);

        if (!initialName.empty()) {
            entry_.set_text(initialName);
            update();
        }
        entry_.grab_focus();
    }

private:
    void update() {
        const std::string name = entry_.get_text();
        if (name.empty()) return;
        color_ = namer_.toRGB(name);
        hasColor_ = true;
        const bool known = namer_.isKnownName(name);

        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "<tt>RGB float : (%.3f, %.3f, %.3f)\n"
                      "RGB 0-255 : (%d, %d, %d)\n"
                      "Hex       : %s\n"
                      "Source    : %s</tt>",
                      color_.r, color_.g, color_.b, to255(color_.r), to255(color_.g), to255(color_.b),
                      toHex(color_).c_str(), known ? "exact table entry" : "AI prediction");
        info_.set_markup(buf);
        swatch_.queue_draw();
    }

    void drawSwatch(const Cairo::RefPtr<Cairo::Context>& cr, int width, int height) {
        // Rounded rectangle with a thin gray border so very light colors stay visible.
        const double r = 10.0, x = 1.0, y = 1.0, w = width - 2.0, h = height - 2.0;
        cr->begin_new_sub_path();
        cr->arc(x + w - r, y + r, r, -M_PI / 2, 0);
        cr->arc(x + w - r, y + h - r, r, 0, M_PI / 2);
        cr->arc(x + r, y + h - r, r, M_PI / 2, M_PI);
        cr->arc(x + r, y + r, r, M_PI, 3 * M_PI / 2);
        cr->close_path();

        if (hasColor_) {
            cr->set_source_rgb(color_.r, color_.g, color_.b);
            cr->fill_preserve();
        }
        cr->set_source_rgb(0.5, 0.5, 0.5);
        cr->set_line_width(1.0);
        cr->stroke();
    }

    const ColorNamer& namer_;
    RGB color_;
    bool hasColor_ = false;

    Gtk::Box box_{Gtk::Orientation::VERTICAL};
    Gtk::Box inputRow_{Gtk::Orientation::HORIZONTAL};
    Gtk::Entry entry_;
    Gtk::Button button_;
    Gtk::DrawingArea swatch_;
    Gtk::Label info_;
};

}  // namespace

int main(int argc, char** argv) {
    std::unique_ptr<ColorNamer> namer;
    try {
        namer = std::make_unique<ColorNamer>(COLOR_MODEL_PATH);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    // The first argument (if any) is the initial color name. GTK must not see it,
    // otherwise it would try to open it as a file.
    const std::string initialName = argc > 1 ? argv[1] : "";
    int gtkArgc = 1;

    auto app = Gtk::Application::create("org.example.colornamer", Gio::Application::Flags::NON_UNIQUE);
    return app->make_window_and_run<ColorWindow>(gtkArgc, argv, *namer, initialName);
}
