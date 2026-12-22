#pragma once
#include "app/camera.hpp"
#include <SDL3/SDL.h>

namespace caelosph {

class Controls {
public:
    void handle_event(const SDL_Event& ev, Camera& camera, bool ui_wants_mouse, bool ui_wants_keyboard,
                      bool allow_left_look = true);
    void update(double dt_s, Camera& camera, bool ui_wants_keyboard);
    void clear_state();

    bool auto_orbit{true};
    bool quit_requested{false};
    bool toggle_fullscreen{false};
    bool reset_view_requested{false};

private:
    bool left_drag_{false};
    bool right_drag_{false};
    bool key_w_{false}, key_a_{false}, key_s_{false}, key_d_{false}, key_q_{false}, key_e_{false};
    bool key_ctrl_{false}, key_shift_{false};
};

} // namespace caelosph
