#include "app/controls.hpp"

namespace caelosph {

void Controls::clear_state() {
    left_drag_ = false;
    right_drag_ = false;
    key_w_ = key_a_ = key_s_ = key_d_ = key_q_ = key_e_ = false;
    key_ctrl_ = key_shift_ = false;
}

void Controls::handle_event(const SDL_Event& ev, Camera& camera, bool ui_wants_mouse, bool ui_wants_keyboard,
                            bool allow_left_look) {
    if (!allow_left_look) left_drag_ = false;
    switch (ev.type) {
    case SDL_EVENT_QUIT:
        quit_requested = true;
        break;
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        clear_state();
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        if (!ui_wants_mouse) {
            if (ev.button.button == SDL_BUTTON_LEFT && allow_left_look) left_drag_ = true;
            if (ev.button.button == SDL_BUTTON_RIGHT) {
                right_drag_ = true;
                auto_orbit = false;
            }
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (ev.button.button == SDL_BUTTON_LEFT) left_drag_ = false;
        if (ev.button.button == SDL_BUTTON_RIGHT) right_drag_ = false;
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (left_drag_ && !ui_wants_mouse) {
            auto_orbit = false;
            camera.rotate_view(-ev.motion.xrel * 0.0045, -ev.motion.yrel * 0.0045);
        } else if (right_drag_ && !ui_wants_mouse) {
            camera.orbit(-ev.motion.xrel * 0.006, -ev.motion.yrel * 0.006);
        }
        break;
    case SDL_EVENT_MOUSE_WHEEL:
        if (!ui_wants_mouse) {
            const bool flying = key_w_ || key_a_ || key_s_ || key_d_ || key_q_ || key_e_;
            if (key_ctrl_ || flying) {
                camera.adjust_speed(ev.wheel.y);
            } else {
                camera.zoom(std::pow(0.88, ev.wheel.y));
            }
        }
        break;
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP: {
        const bool down = (ev.type == SDL_EVENT_KEY_DOWN);
        const auto sc = ev.key.scancode;
        if (sc == SDL_SCANCODE_LCTRL || sc == SDL_SCANCODE_RCTRL) key_ctrl_ = down;
        if (sc == SDL_SCANCODE_LSHIFT || sc == SDL_SCANCODE_RSHIFT) key_shift_ = down;
        if (ui_wants_keyboard && down) break;
        if (sc == SDL_SCANCODE_W) key_w_ = down;
        if (sc == SDL_SCANCODE_S) key_s_ = down;
        if (sc == SDL_SCANCODE_A) key_a_ = down;
        if (sc == SDL_SCANCODE_D) key_d_ = down;
        if (sc == SDL_SCANCODE_Q) key_q_ = down;
        if (sc == SDL_SCANCODE_E) key_e_ = down;
        if (down && !ev.key.repeat) {
            if (sc == SDL_SCANCODE_R) reset_view_requested = true;
            if (sc == SDL_SCANCODE_C) camera.look_at(camera.anchor);
            if (sc == SDL_SCANCODE_SPACE) auto_orbit = !auto_orbit;
            if (sc == SDL_SCANCODE_F11) toggle_fullscreen = true;
        }
        break;
    }
    default:
        break;
    }
}

void Controls::update(double dt_s, Camera& camera, bool ui_wants_keyboard) {
    if (dt_s <= 0.0) return;
    if (auto_orbit) {
        camera.orbit(dt_s * 0.14, 0.0);
    }
    if (ui_wants_keyboard) return;

    Vec3 move{};
    if (key_w_) move += camera.forward;
    if (key_s_) move -= camera.forward;
    if (key_d_) move += camera.right;
    if (key_a_) move -= camera.right;
    if (key_e_) move += camera.up;
    if (key_q_) move -= camera.up;

    const double len = move.length();
    if (len > 1e-6) {
        auto_orbit = false;
        const double boost = key_shift_ ? 3.0 : 1.0;
        const Vec3 delta = (move / len) * (camera.move_speed * boost * dt_s);
        camera.offset += delta;
    }
}

} // namespace caelosph
