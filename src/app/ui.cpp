#include "app/ui.hpp"
#include "app/i18n.hpp"
#include "caelosph/math.hpp"
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace caelosph {
namespace {

std::string format_bytes(std::uint64_t bytes) {
    char buf[64]{};
    const double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
    if (mb >= 1024.0) std::snprintf(buf, sizeof(buf), "%.2f GiB", mb / 1024.0);
    else std::snprintf(buf, sizeof(buf), "%.1f MiB", mb);
    return buf;
}

std::string format_clock(double sec) {
    char buf[64]{};
    const double a = std::abs(sec);
    if (a < 3600.0 * 48.0) {
        const int h = static_cast<int>(a / 3600.0);
        const int m = static_cast<int>((a - h * 3600.0) / 60.0);
        const int s = static_cast<int>(a - h * 3600.0 - m * 60.0);
        std::snprintf(buf, sizeof(buf), "T+ %02d:%02d:%02d", h, m, s);
    } else if (a < 3.15576e7 * 100.0) {
        std::snprintf(buf, sizeof(buf), "T+ %.2f d", sec / 86400.0);
    } else {
        std::snprintf(buf, sizeof(buf), "T+ %.2f Myr", sec / 3.15576e13);
    }
    return buf;
}

void draw_shadow_text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 col, const char* text) {
    dl->AddText(font, size, ImVec2(pos.x + 1.0f, pos.y + 1.0f), IM_COL32(0, 0, 0, 185), text);
    dl->AddText(font, size, pos, col, text);
}

bool project_world_to_screen(const Camera& cam, Vec3 world_p, float W, float H, ImVec2& out_px, double* out_vz = nullptr) {
    const Vec3 rel = world_p - cam.world_position();
    const double vz = cam.forward.dot(rel);
    if (vz <= cam.near_plane) return false;
    const double vx = cam.right.dot(rel);
    const double vy = cam.up.dot(rel);
    const double aspect = std::max(0.05, static_cast<double>(W) / std::max(1.0, static_cast<double>(H)));
    const double f = 1.0 / std::tan(0.5 * cam.vertical_fov_deg * (kPi / 180.0));
    const double ndc_x = (f / aspect) * (vx / vz);
    const double ndc_y = -f * (vy / vz);
    out_px = ImVec2(static_cast<float>((ndc_x * 0.5 + 0.5) * W),
                    static_cast<float>((ndc_y * 0.5 + 0.5) * H));
    if (out_vz) *out_vz = vz;
    return true;
}

bool raycast_placement_plane(const Camera& cam, ImVec2 mouse_px, float W, float H, double z_plane_sim, Vec3& out_sim) {
    if (W < 4.0f || H < 4.0f) return false;
    const double aspect = std::max(0.05, static_cast<double>(W) / static_cast<double>(H));
    const double tan_half_y = std::tan(0.5 * cam.vertical_fov_deg * (kPi / 180.0));
    const double ndc_x = (static_cast<double>(mouse_px.x) / static_cast<double>(W)) * 2.0 - 1.0;
    const double ndc_y = (static_cast<double>(mouse_px.y) / static_cast<double>(H)) * 2.0 - 1.0;
    const double rx = ndc_x * aspect * tan_half_y;
    const double ry = -ndc_y * tan_half_y;
    const Vec3 origin = cam.world_position();
    const Vec3 dir = (cam.forward + cam.right * rx + cam.up * ry).normalized();

    const double max_t = std::max(50.0, cam.distance_to_anchor() * 8.0);
    if (std::abs(dir.z) > 1e-3) {
        const double t = (z_plane_sim - origin.z) / dir.z;
        if (t > cam.near_plane && t < max_t) {
            out_sim = origin + dir * t;
            out_sim.z = z_plane_sim;
            return true;
        }
    }
    // Side-on / horizon fallback: intersect view-perpendicular plane through camera anchor
    const Vec3 plane_pt{cam.anchor.x, cam.anchor.y, z_plane_sim};
    const double denom = dir.dot(cam.forward);
    if (std::abs(denom) > 1e-4) {
        const double t = (plane_pt - origin).dot(cam.forward) / denom;
        if (t > cam.near_plane && t < max_t) {
            out_sim = origin + dir * t;
            return true;
        }
    }
    return false;
}

void draw_projected_circle_3d(ImDrawList* dl, const Camera& cam, float W, float H,
                              Vec3 center, Vec3 axis_u, Vec3 axis_v, double radius,
                              ImU32 col, float thickness, int segs = 48, bool dashed = false) {
    if (radius <= 1e-6) return;
    ImVec2 prev{};
    bool has_prev = false;
    for (int i = 0; i <= segs; ++i) {
        const double ang = (2.0 * kPi * static_cast<double>(i)) / static_cast<double>(segs);
        const Vec3 p = center + axis_u * (std::cos(ang) * radius) + axis_v * (std::sin(ang) * radius);
        ImVec2 scr{};
        const bool ok = project_world_to_screen(cam, p, W, H, scr);
        if (ok && has_prev && (!dashed || (i % 2 == 1))) {
            dl->AddLine(prev, scr, col, thickness);
        }
        prev = scr;
        has_prev = ok;
    }
}

Vec3 compute_circular_orbit_velocity_m_s(const SceneSetup& setup, Vec3 pos_m, double new_mass_kg,
                                         Vec3& out_ref_pos_m, bool& out_has_ref) {
    out_has_ref = false;
    if (setup.bodies.empty()) return {};
    int best = -1;
    double best_score = -1.0;
    for (int i = 0; i < static_cast<int>(setup.bodies.size()); ++i) {
        const auto& b = setup.bodies[i];
        if (b.mass_kg <= 0.0) continue;
        const double d2 = (pos_m - b.position_m).length_sq() + 1.0e10;
        const double score = b.mass_kg / d2;
        if (score > best_score) {
            best_score = score;
            best = i;
        }
    }
    if (best < 0) return {};
    const auto& ref = setup.bodies[best];
    out_ref_pos_m = ref.position_m;
    out_has_ref = true;
    const Vec3 r = pos_m - ref.position_m;
    const double d = r.length();
    if (d < 1.0e5) return ref.velocity_m_s;
    Vec3 tangent = Vec3{0.0, 0.0, 1.0}.cross(r);
    if (tangent.length_sq() < 1e-6) tangent = Vec3{1.0, 0.0, 0.0};
    else tangent = tangent.normalized();
    const double v_orb = std::sqrt(kG_SI * (ref.mass_kg + new_mass_kg) / d);
    return ref.velocity_m_s + tangent * v_orb;
}

void draw_spark_card(const char* title, const char* unit, const std::vector<SimStatsSample>& hist,
                     double (*getter)(const SimStatsSample&), ImU32 accent,
                     ImFont* mono, float w, float h) {
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + w, p0.y + h);
    ImGui::InvisibleButton(title, ImVec2(w, h));

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(7, 11, 26, 205), 8.0f);
    dl->AddRect(p0, p1, IM_COL32(115, 205, 232, 42), 8.0f);

    dl->AddText(ImVec2(p0.x + 10.0f, p0.y + 6.0f), IM_COL32(158, 178, 202, 230), title);

    if (hist.empty()) {
        dl->AddText(ImVec2(p0.x + 10.0f, p0.y + h * 0.52f), IM_COL32(115, 132, 156, 185), i18n::tr(i18n::Key::StatIdle));
        return;
    }

    char val_txt[64]{};
    std::snprintf(val_txt, sizeof(val_txt), "%.3e %s", getter(hist.back()), unit);
    if (mono) ImGui::PushFont(mono);
    const float vw = ImGui::CalcTextSize(val_txt).x;
    dl->AddText(mono ? mono : ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(p1.x - vw - 10.0f, p0.y + 6.0f), IM_COL32(232, 244, 252, 240), val_txt);
    if (mono) ImGui::PopFont();

    if (hist.size() < 2) return;

    double vmin = getter(hist[0]), vmax = vmin;
    for (const auto& s : hist) {
        const double v = getter(s);
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }
    double span = vmax - vmin;
    if (span < std::abs(vmax) * 1e-4 + 1e-30) {
        const double pad = std::max(std::abs(vmax) * 0.05, 1e-6);
        vmin -= pad;
        vmax += pad;
        span = vmax - vmin;
    }

    const float pad_x = 10.0f, top_y = p0.y + 28.0f, bot_y = p1.y - 8.0f;
    const float gw = w - 2.0f * pad_x;
    const float gh = std::max(8.0f, bot_y - top_y);
    const std::size_t n = hist.size();

    std::vector<ImVec2> pts(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float tx = static_cast<float>(i) / static_cast<float>(n - 1);
        const float ty = static_cast<float>((getter(hist[i]) - vmin) / span);
        pts[i] = ImVec2(p0.x + pad_x + tx * gw, top_y + (1.0f - std::clamp(ty, 0.0f, 1.0f)) * gh);
    }

    const ImU32 fill_top = (accent & 0x00FFFFFFu) | (52u << 24);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        dl->AddQuadFilled(pts[i], pts[i + 1], ImVec2(pts[i + 1].x, bot_y), ImVec2(pts[i].x, bot_y), fill_top);
    }
    dl->AddPolyline(pts.data(), static_cast<int>(n), accent, ImDrawFlags_None, 1.8f);
    dl->AddCircleFilled(pts.back(), 2.8f, accent);
}

void draw_bar_card(const char* title, const std::array<std::uint32_t, 16>& bins,
                   ImU32 bar_col, float w, float h) {
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    const ImVec2 p1(p0.x + w, p0.y + h);
    ImGui::InvisibleButton(title, ImVec2(w, h));

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(7, 11, 26, 205), 8.0f);
    dl->AddRect(p0, p1, IM_COL32(115, 205, 232, 42), 8.0f);
    dl->AddText(ImVec2(p0.x + 10.0f, p0.y + 6.0f), IM_COL32(158, 178, 202, 230), title);

    std::uint32_t peak = 1;
    for (auto v : bins) peak = std::max(peak, v);

    const float pad_x = 10.0f, top_y = p0.y + 28.0f, bot_y = p1.y - 8.0f;
    const float bw = (w - 2.0f * pad_x) / 16.0f;
    const float bh_max = std::max(8.0f, bot_y - top_y);
    for (int i = 0; i < 16; ++i) {
        const float bh = (static_cast<float>(bins[i]) / static_cast<float>(peak)) * bh_max;
        if (bh > 0.5f) {
            dl->AddRectFilled(
                ImVec2(p0.x + pad_x + i * bw + 1.5f, bot_y - bh),
                ImVec2(p0.x + pad_x + (i + 1) * bw - 1.5f, bot_y),
                bar_col, 2.0f);
        }
    }
}

bool pill_toggle(const char* label, bool active, float width = 0.0f) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.16f, 0.45f, 0.62f, 0.95f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.54f, 0.72f, 1.00f));
        ImGui::PushStyleColor(ImGuiCol_Text,          ImVec4(0.97f, 0.99f, 1.00f, 1.00f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.06f, 0.10f, 0.22f, 0.75f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.11f, 0.20f, 0.36f, 0.92f));
        ImGui::PushStyleColor(ImGuiCol_Text,          ImVec4(0.80f, 0.88f, 0.95f, 0.98f));
    }
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 14.0f);
    const bool clicked = ImGui::Button(label, ImVec2(width, 28.0f));
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(3);
    return clicked;
}

} // namespace

void build_interface(VulkanContext& ctx, GpuSphSolver& solver,
                     Camera& camera, Controls& controls,
                     RenderSettings& render, UiState& ui) {
    using i18n::Key;
    using i18n::tr;
    const bool zh = i18n::language() == i18n::Language::ZhCN;

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float W = vp->Size.x;
    const float H = vp->Size.y;
    ImDrawList* fg = ImGui::GetForegroundDrawList();
    ImFont* ui_f   = ctx.ui_font() ? ctx.ui_font() : ImGui::GetFont();
    ImFont* mono_f = ctx.mono_font() ? ctx.mono_font() : ui_f;
    const float ui_sz   = ImGui::GetFontSize();
    const float mono_sz = mono_f ? mono_f->LegacySize : ui_sz;

    // Bottom-right JetBrains Mono performance readout (borderless shadowed text, "|" separator)
    {
        const auto vram = ctx.allocator_stats();
        char hud[128]{};
        if (const auto gms = ctx.last_gpu_ms()) {
            std::snprintf(hud, sizeof(hud), "%.0f FPS | %.2f ms | %u pts | %s",
                ui.fps, *gms, solver.particle_count(), format_bytes(vram.live_device_bytes).c_str());
        } else {
            std::snprintf(hud, sizeof(hud), "%.0f FPS | %u pts | %s",
                ui.fps, solver.particle_count(), format_bytes(vram.live_device_bytes).c_str());
        }
        ImGui::PushFont(mono_f);
        const ImVec2 sz = ImGui::CalcTextSize(hud);
        ImGui::PopFont();
        draw_shadow_text(fg, mono_f, mono_sz, ImVec2(W - sz.x - 16.0f, H - sz.y - 12.0f),
                         IM_COL32(174, 194, 214, 225), hud);
    }

    if (ui.hide_hud) {
        draw_shadow_text(fg, ui_f, ui_sz, ImVec2(16.0f, H - 28.0f),
                         IM_COL32(148, 168, 190, 160), tr(Key::HudHiddenHint));
        return;
    }

    const ImGuiWindowFlags glass_flags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize;

    // -------------------------------------------------------------------------
    // 1) Top-Left Floating Brand, Scenario & Language Pill
    // -------------------------------------------------------------------------
    ImGui::SetNextWindowPos(ImVec2(16.0f, 14.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.78f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 18.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 7.0f));
    if (ImGui::Begin("##brand_pill", nullptr, glass_flags)) {
        if (ctx.logo_64_texture()) {
            ImGui::Image(reinterpret_cast<ImTextureID>(ctx.logo_64_texture()), ImVec2(24.0f, 24.0f));
            ImGui::SameLine(0.0f, 8.0f);
        }
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 3.0f);
        ImGui::TextColored(ImVec4(0.55f, 0.93f, 0.95f, 1.0f), "CAELOSPH");
        ImGui::SameLine(0.0f, 10.0f);
        ImGui::TextDisabled("|");
        ImGui::SameLine(0.0f, 10.0f);

        ImGui::SetCursorPosY(ImGui::GetCursorPosY() - 3.0f);
        const char* presets[] = {
            i18n::tr_preset(DemoPreset::EarthMercuryImpact),
            i18n::tr_preset(DemoPreset::TheiaMoonImpact),
            i18n::tr_preset(DemoPreset::TheiaTillotson),
            i18n::tr_preset(DemoPreset::AccretionDisk),
            i18n::tr_preset(DemoPreset::GalaxyMerger),
            i18n::tr_preset(DemoPreset::BetaLyrae),
            i18n::tr_preset(DemoPreset::EmptySandbox)
        };
        int cur_p = static_cast<int>(ui.active_preset);
        ImGui::SetNextItemWidth(268.0f);
        if (ImGui::Combo("##scenario", &cur_p, presets, 7)) {
            ui.active_preset = static_cast<DemoPreset>(cur_p);
            ui.load_preset_requested = true;
        }
        ImGui::SameLine(0.0f, 8.0f);
        const char* lang_btn = (i18n::language() == i18n::Language::ZhCN) ? "EN" : "中文";
        if (pill_toggle(lang_btn, false, 44.0f)) {
            i18n::toggle_language();
        }
        ImGui::SameLine(0.0f, 5.0f);
        if (pill_toggle("?", ui.show_about_modal, 28.0f)) {
            ui.show_about_modal = true;
        }
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tr(Key::AboutTooltip));
    }
    ImGui::End();
    ImGui::PopStyleVar(2);

    // -------------------------------------------------------------------------
    // 2) Left Borderless Target Observatory Readout (JetBrains Mono for numbers)
    // -------------------------------------------------------------------------
    {
        float y = 66.0f;
        const float x = 22.0f;
        if (ui.selected_body >= 0 && ui.selected_body < static_cast<int>(ui.setup.bodies.size())) {
            const auto& b = ui.setup.bodies[ui.selected_body];
            char title_line[128]{};
            std::snprintf(title_line, sizeof(title_line), "#%d %s", ui.selected_body + 1, i18n::tr_body_name(b.name));
            draw_shadow_text(fg, ui_f, ui_sz, ImVec2(x, y), IM_COL32(238, 246, 254, 240), title_line);
            y += 22.0f;
            char line1[160]{};
            const bool is_stellar = (b.kind == BodyKind::Star || b.texture == PlanetTextureId::RocheStar);
            if (is_stellar) {
                std::snprintf(line1, sizeof(line1), "R %.2f R_sun | M %.2f M_sun | T %.0f K",
                    b.radius_m / kSolarRadius_m, b.mass_kg / kSolarMass_kg, b.surface_temp_K);
            } else {
                std::snprintf(line1, sizeof(line1), "R %.3f R_e | M %.4f M_e | %s",
                    b.radius_m / kEarthRadius_m, b.mass_kg / kEarthMass_kg,
                    b.differentiated ? tr(Key::DifferentiatedShort) : tr(Key::MonolithicShort));
            }
            draw_shadow_text(fg, mono_f, mono_sz, ImVec2(x, y), IM_COL32(175, 196, 216, 220), line1);
            y += 20.0f;
        } else if (ui.setup.bodies.empty()) {
            draw_shadow_text(fg, ui_f, ui_sz, ImVec2(x, y), IM_COL32(238, 246, 254, 240), tr(Key::EmptySceneTitle));
            y += 22.0f;
            draw_shadow_text(fg, ui_f, ui_sz * 0.92f, ImVec2(x, y), IM_COL32(145, 216, 236, 225), tr(Key::EmptySceneHint));
            y += 20.0f;
        }
        char line2[160]{};
        if (solver.render_only()) {
            std::snprintf(line2, sizeof(line2), "CPU FP64 | %s | Step %llu",
                ui.cpu_busy ? "Computing..." : "Ready", static_cast<unsigned long long>(solver.step_counter()));
            draw_shadow_text(fg, mono_f, mono_sz, ImVec2(x, y), IM_COL32(175, 196, 216, 205), line2);
        } else if (solver.last_scene_relaxed()) {
            std::snprintf(line2, sizeof(line2), "%s | v_res %.3f km/s",
                tr(Key::EquilibriumReady), solver.last_relax_residual_km_s());
            draw_shadow_text(fg, mono_f, mono_sz, ImVec2(x, y), IM_COL32(118, 226, 180, 215), line2);
        } else {
            std::snprintf(line2, sizeof(line2), "%s | Step %llu",
                solver.enable_sph ? tr(Key::SolverSph) : tr(Key::SolverNBody),
                static_cast<unsigned long long>(solver.step_counter()));
            draw_shadow_text(fg, mono_f, mono_sz, ImVec2(x, y), IM_COL32(175, 196, 216, 205), line2);
        }
    }

    // -------------------------------------------------------------------------
    // 3) Bottom-Center Floating Glass Command Dock
    // -------------------------------------------------------------------------
    const float dock_bottom_margin = 14.0f;
    float dock_top_y = H - 64.0f;
    {
        ImGui::SetNextWindowPos(ImVec2(W * 0.5f, H - dock_bottom_margin), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
        ImGui::SetNextWindowBgAlpha(0.84f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 22.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f, 8.0f));
        if (ImGui::Begin("##command_dock", nullptr, glass_flags)) {
            dock_top_y = ImGui::GetWindowPos().y;

            if (ui.sim_running) {
                ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.68f, 0.28f, 0.34f, 0.92f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.78f, 0.36f, 0.42f, 1.00f));
            } else {
                ImGui::PushStyleColor(ImGuiCol_Button,        ImVec4(0.18f, 0.56f, 0.68f, 0.95f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.26f, 0.68f, 0.80f, 1.00f));
            }
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 14.0f);
            if (ImGui::Button(ui.sim_running ? tr(Key::Pause) : tr(Key::Run), ImVec2(76.0f, 28.0f))) {
                ui.sim_running = !ui.sim_running;
                if (ui.sim_running) controls.auto_orbit = false;
            }
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tr(Key::RunPauseTip));

            ImGui::SameLine(0.0f, 5.0f);
            if (pill_toggle(tr(Key::Step), false, 52.0f)) {
                ui.sim_running = false;
                ui.single_step_requested = true;
            }
            ImGui::SameLine(0.0f, 5.0f);
            if (pill_toggle(tr(Key::Reset), false, 56.0f)) {
                ui.reset_sim_requested = true;
            }

            // Simulation Clock in JetBrains Mono
            ImGui::SameLine(0.0f, 12.0f);
            const std::string clk = format_clock(solver.sim_time_s());
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 5.0f);
            ImGui::PushFont(mono_f);
            ImGui::TextColored(ImVec4(0.88f, 0.95f, 1.00f, 1.0f), "%s", clk.c_str());
            ImGui::PopFont();
            ImGui::SameLine(0.0f, 10.0f);
            ImGui::SetCursorPosY(ImGui::GetCursorPosY() - 5.0f);

            ImGui::PushFont(mono_f);
            ImGui::SetNextItemWidth(68.0f);
            ImGui::BeginDisabled(ui.cpu_backend);
            ImGui::SliderInt("##rate", &ui.steps_per_frame, 1, 24, "%dx");
            ImGui::EndDisabled();
            ImGui::PopFont();
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tr(Key::SubstepsTip));

            ImGui::SameLine(0.0f, 10.0f);
            ImGui::TextDisabled("|");
            ImGui::SameLine(0.0f, 10.0f);

            auto drawer_btn = [&](const char* label, ActiveDrawer d) {
                const bool on = (ui.drawer == d);
                if (pill_toggle(label, on)) {
                    ui.drawer = on ? ActiveDrawer::None : d;
                }
            };
            drawer_btn(tr(Key::DrawerCatalog), ActiveDrawer::Catalog);
            ImGui::SameLine(0.0f, 6.0f);
            drawer_btn(tr(Key::DrawerBodies), ActiveDrawer::Bodies);
            ImGui::SameLine(0.0f, 6.0f);
            drawer_btn(tr(Key::DrawerTelemetry), ActiveDrawer::Telemetry);
            ImGui::SameLine(0.0f, 6.0f);
            drawer_btn(tr(Key::DrawerOptics), ActiveDrawer::Optics);
        }
        ImGui::End();
        ImGui::PopStyleVar(2);
    }

    // -------------------------------------------------------------------------
    // 3.5) 3D Viewport Click-to-Select Body & Selected Body Reticle (at setup t=0)
    // -------------------------------------------------------------------------
    {
        const ImGuiIO& io = ImGui::GetIO();
        const bool catalog_placing = (ui.drawer == ActiveDrawer::Catalog && ui.catalog_viewport_place);
        const double len_unit = std::max(1.0, solver.units().length_m);

        // Quick left-click (< 6px drag) picks a body in 3D when not in Catalog placement mode
        if (!catalog_placing && solver.step_counter() == 0 && !ui.setup.bodies.empty()) {
            const bool in_vp = !io.WantCaptureMouse &&
                io.MousePos.x >= 0.0f && io.MousePos.y >= 0.0f && io.MousePos.x <= W && io.MousePos.y <= H;
            if (in_vp && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                ui.pick_lmb_armed = true;
                ui.pick_lmb_start_px[0] = io.MousePos.x;
                ui.pick_lmb_start_px[1] = io.MousePos.y;
            }
            if (ui.pick_lmb_armed && ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                ui.pick_lmb_armed = false;
                const float dpx = io.MousePos.x - ui.pick_lmb_start_px[0];
                const float dpy = io.MousePos.y - ui.pick_lmb_start_px[1];
                if (in_vp && (dpx * dpx + dpy * dpy) <= 36.0f) {
                    const double aspect = std::max(0.05, static_cast<double>(W) / std::max(1.0, static_cast<double>(H)));
                    const double tan_half_y = std::tan(0.5 * camera.vertical_fov_deg * (kPi / 180.0));
                    const double ndc_x = (static_cast<double>(io.MousePos.x) / static_cast<double>(W)) * 2.0 - 1.0;
                    const double ndc_y = (static_cast<double>(io.MousePos.y) / static_cast<double>(H)) * 2.0 - 1.0;
                    const Vec3 ray_orig = camera.world_position();
                    const Vec3 ray_dir = (camera.forward + camera.right * (ndc_x * aspect * tan_half_y)
                                                         + camera.up * (-ndc_y * tan_half_y)).normalized();
                    const double f = 1.0 / tan_half_y;

                    int best_idx = -1;
                    double best_t = 1e30;
                    for (int i = 0; i < static_cast<int>(ui.setup.bodies.size()); ++i) {
                        const auto& b = ui.setup.bodies[i];
                        const Vec3 c_sim = b.position_m / len_unit;
                        const double r_sim = std::max(0.18, b.radius_m / len_unit) * 1.18;
                        const Vec3 oc = c_sim - ray_orig;
                        const double proj = oc.dot(ray_dir);
                        if (proj <= camera.near_plane) continue;
                        const double perp2 = oc.length_sq() - proj * proj;
                        bool hit = (perp2 <= r_sim * r_sim);
                        if (!hit) {
                            ImVec2 scr{};
                            double vz = 1.0;
                            if (project_world_to_screen(camera, c_sim, W, H, scr, &vz)) {
                                const float r_px = std::max(18.0f, static_cast<float>((r_sim / vz) * (H * 0.5) * f));
                                const float sdx = io.MousePos.x - scr.x, sdy = io.MousePos.y - scr.y;
                                hit = (sdx * sdx + sdy * sdy) <= (r_px * r_px);
                            }
                        }
                        if (hit && proj < best_t) {
                            best_t = proj;
                            best_idx = i;
                        }
                    }
                    if (best_idx >= 0) {
                        ui.selected_body = best_idx;
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            ui.focus_selected_requested = true;
                        }
                    }
                }
            } else if (ui.pick_lmb_armed && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                ui.pick_lmb_armed = false;
            }
        } else {
            ui.pick_lmb_armed = false;
        }

        // Draw crisp 3D selection reticle + initial velocity vector on selected body at setup t=0
        if (solver.step_counter() == 0 &&
            ui.selected_body >= 0 && ui.selected_body < static_cast<int>(ui.setup.bodies.size())) {
            const auto& b = ui.setup.bodies[ui.selected_body];
            const Vec3 c_sim = b.position_m / len_unit;
            ImVec2 c_px{};
            double vz = 1.0;
            if (project_world_to_screen(camera, c_sim, W, H, c_px, &vz)) {
                const double r_sim = std::max(0.15, b.radius_m / len_unit);
                const double f = 1.0 / std::tan(0.5 * camera.vertical_fov_deg * (kPi / 180.0));
                const float r_px = std::clamp(static_cast<float>((r_sim / vz) * (H * 0.5) * f) + 8.0f, 16.0f, 340.0f);
                const ImU32 ret_col = IM_COL32(105, 224, 248, 210);
                const float corner = std::clamp(r_px * 0.30f, 8.0f, 22.0f);
                // 4 corner brackets around selected body
                const float x0 = c_px.x - r_px, x1 = c_px.x + r_px;
                const float y0 = c_px.y - r_px, y1 = c_px.y + r_px;
                fg->AddLine(ImVec2(x0, y0), ImVec2(x0 + corner, y0), ret_col, 2.0f);
                fg->AddLine(ImVec2(x0, y0), ImVec2(x0, y0 + corner), ret_col, 2.0f);
                fg->AddLine(ImVec2(x1, y0), ImVec2(x1 - corner, y0), ret_col, 2.0f);
                fg->AddLine(ImVec2(x1, y0), ImVec2(x1, y0 + corner), ret_col, 2.0f);
                fg->AddLine(ImVec2(x0, y1), ImVec2(x0 + corner, y1), ret_col, 2.0f);
                fg->AddLine(ImVec2(x0, y1), ImVec2(x0, y1 - corner), ret_col, 2.0f);
                fg->AddLine(ImVec2(x1, y1), ImVec2(x1 - corner, y1), ret_col, 2.0f);
                fg->AddLine(ImVec2(x1, y1), ImVec2(x1, y1 - corner), ret_col, 2.0f);

                // Initial velocity vector preview on selected body
                const double speed_kms = b.velocity_m_s.length() * 1e-3;
                if (speed_kms > 0.05) {
                    const double re_to_sim = kEarthRadius_m / len_unit;
                    const Vec3 tip_sim = c_sim + (b.velocity_m_s * 1e-3) * (0.35 * re_to_sim);
                    ImVec2 tip_px{};
                    if (project_world_to_screen(camera, tip_sim, W, H, tip_px)) {
                        const ImU32 vcol = IM_COL32(118, 238, 190, 210);
                        fg->AddLine(c_px, tip_px, vcol, 2.0f);
                        const float dx = tip_px.x - c_px.x, dy = tip_px.y - c_px.y;
                        const float plen = std::sqrt(dx * dx + dy * dy);
                        if (plen > 8.0f) {
                            const float ux = dx / plen, uy = dy / plen;
                            fg->AddTriangleFilled(tip_px,
                                ImVec2(tip_px.x - ux * 8.0f - uy * 4.5f, tip_px.y - uy * 8.0f + ux * 4.5f),
                                ImVec2(tip_px.x - ux * 8.0f + uy * 4.5f, tip_px.y - uy * 8.0f - ux * 4.5f), vcol);
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4) Contextual Floating Drawers
    // -------------------------------------------------------------------------
    const ImGuiWindowFlags card_flags =
        ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;

    if (ui.drawer != ActiveDrawer::Catalog) {
        ui.catalog_dragging_vel = false;
    }

    if (ui.drawer == ActiveDrawer::Catalog) {
        struct CardDef { Key title; Key sub; const char* id; ImVec4 accent; };
        const CardDef cards[] = {
            {Key::BodyEarth,       Key::BodyEarthSub,       "Earth",       {0.22f, 0.56f, 0.88f, 0.95f}},
            {Key::BodyMercury,     Key::BodyMercurySub,     "Mercury",     {0.62f, 0.60f, 0.58f, 0.95f}},
            {Key::BodyMars,        Key::BodyMarsSub,        "Mars",        {0.82f, 0.42f, 0.25f, 0.95f}},
            {Key::BodyMoon,        Key::BodyMoonSub,        "Moon",        {0.72f, 0.74f, 0.78f, 0.95f}},
            {Key::BodyJovian,      Key::BodyJovianSub,      "GasGiant",    {0.85f, 0.66f, 0.46f, 0.95f}},
            {Key::BodyGoldNugget,  Key::BodyGoldNuggetSub,  "GoldNugget",  {0.96f, 0.78f, 0.24f, 0.98f}},
            {Key::BodyDonutPlanet, Key::BodyDonutPlanetSub, "DonutPlanet", {0.22f, 0.80f, 0.64f, 0.98f}},
            {Key::BodyCubeEarth,   Key::BodyCubeEarthSub,   "CubeEarth",   {0.34f, 0.64f, 0.96f, 0.98f}},
        };
        ui.catalog_selected_idx = std::clamp(ui.catalog_selected_idx, 0, 7);
        const auto& sel_card = cards[ui.catalog_selected_idx];
        const BodySpec sel_template = make_catalog_body(sel_card.id);
        const double len_unit = std::max(1.0, solver.units().length_m);
        const double re_to_sim = kEarthRadius_m / len_unit;
        const double sim_to_re = len_unit / kEarthRadius_m;

        auto compute_spawn_vel_m_s = [&](Vec3 pos_m, Vec3& ref_pos_m, bool& has_ref) -> Vec3 {
            ref_pos_m = {};
            has_ref = false;
            if (ui.catalog_vel_mode == CatalogVelMode::Zero) return {};
            if (ui.catalog_vel_mode == CatalogVelMode::Orbit) {
                return compute_circular_orbit_velocity_m_s(ui.setup, pos_m, sel_template.mass_kg, ref_pos_m, has_ref);
            }
            return ui.catalog_vel_kms * 1e3;
        };

        auto spawn_body_at = [&](Vec3 pos_m, Vec3 vel_m_s) {
            auto b = make_catalog_body(sel_card.id, pos_m, vel_m_s);
            ui.setup.bodies.push_back(b);
            ui.setup.impact_target.active = false;
            ui.selected_body = static_cast<int>(ui.setup.bodies.size()) - 1;
            ui.catalog_pos_re = pos_m / kEarthRadius_m;
            ui.catalog_vel_kms = vel_m_s * 1e-3;
            ui.rebuild_cloud_requested = true;
        };

        // 1) Interactive 3D Viewport Raycast + Left-Click Place / Left-Drag Slingshot Aim
        const ImGuiIO& io = ImGui::GetIO();
        const double z_plane_sim = ui.catalog_pos_re.z * re_to_sim;
        const bool mouse_in_viewport = !io.WantCaptureMouse &&
            io.MousePos.x >= 0.0f && io.MousePos.y >= 0.0f && io.MousePos.x <= W && io.MousePos.y <= H;
        ui.catalog_hover_valid = false;
        if (ui.catalog_viewport_place && (mouse_in_viewport || ui.catalog_dragging_vel)) {
            Vec3 hit_sim{};
            if (raycast_placement_plane(camera, io.MousePos, W, H, z_plane_sim, hit_sim)) {
                if (ui.catalog_snap_grid && !ui.catalog_dragging_vel) {
                    const double gx = std::round((hit_sim.x * sim_to_re) * 4.0) * 0.25;
                    const double gy = std::round((hit_sim.y * sim_to_re) * 4.0) * 0.25;
                    hit_sim.x = gx * re_to_sim;
                    hit_sim.y = gy * re_to_sim;
                }
                ui.catalog_hover_sim = hit_sim;
                ui.catalog_hover_valid = true;
            }
        }

        if (ui.catalog_viewport_place) {
            if (!ui.catalog_dragging_vel && mouse_in_viewport && ui.catalog_hover_valid &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                ui.catalog_dragging_vel = true;
                ui.catalog_drag_anchor_sim = ui.catalog_hover_sim;
                ui.catalog_drag_start_px[0] = io.MousePos.x;
                ui.catalog_drag_start_px[1] = io.MousePos.y;
                ui.catalog_pos_re = ui.catalog_hover_sim * sim_to_re;
            }
            if (ui.catalog_dragging_vel) {
                const float dpx = io.MousePos.x - ui.catalog_drag_start_px[0];
                const float dpy = io.MousePos.y - ui.catalog_drag_start_px[1];
                const float drag_px = std::sqrt(dpx * dpx + dpy * dpy);
                if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                    const Vec3 pos_m = ui.catalog_drag_anchor_sim * len_unit;
                    Vec3 ref_m{}; bool has_ref = false;
                    Vec3 vel_m_s{};
                    if (drag_px >= 10.0f && ui.catalog_hover_valid) {
                        // Aimed slingshot velocity: 2.5 km/s per R_e dragged from anchor
                        const Vec3 delta_re = (ui.catalog_hover_sim - ui.catalog_drag_anchor_sim) * sim_to_re;
                        vel_m_s = delta_re * 2500.0;
                        ui.catalog_vel_mode = CatalogVelMode::Manual;
                    } else {
                        vel_m_s = compute_spawn_vel_m_s(pos_m, ref_m, has_ref);
                    }
                    ui.catalog_dragging_vel = false;
                    spawn_body_at(pos_m, vel_m_s);
                } else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                    ui.catalog_dragging_vel = false;
                }
            }
        } else {
            ui.catalog_dragging_vel = false;
        }

        // 2) Live 3D Ghost Preview Overlay (works for BOTH viewport hover/drag AND numeric coordinate editing!)
        {
            const Vec3 preview_sim = ui.catalog_dragging_vel
                ? ui.catalog_drag_anchor_sim
                : ((ui.catalog_viewport_place && ui.catalog_hover_valid)
                    ? ui.catalog_hover_sim
                    : (ui.catalog_pos_re * re_to_sim));
            const Vec3 preview_pos_m = preview_sim * len_unit;
            Vec3 ref_pos_m{}; bool has_ref = false;
            Vec3 preview_vel_m_s{};
            bool aiming_drag = false;
            if (ui.catalog_dragging_vel && ui.catalog_hover_valid) {
                const float dpx = io.MousePos.x - ui.catalog_drag_start_px[0];
                const float dpy = io.MousePos.y - ui.catalog_drag_start_px[1];
                if (dpx * dpx + dpy * dpy >= 100.0f) {
                    aiming_drag = true;
                    preview_vel_m_s = ((ui.catalog_hover_sim - ui.catalog_drag_anchor_sim) * sim_to_re) * 2500.0;
                }
            }
            if (!aiming_drag) {
                preview_vel_m_s = compute_spawn_vel_m_s(preview_pos_m, ref_pos_m, has_ref);
            }

            ImVec2 center_px{};
            double vz = 1.0;
            if (project_world_to_screen(camera, preview_sim, W, H, center_px, &vz)) {
                const double body_r_sim = sel_template.radius_m / len_unit;
                const double f = 1.0 / std::tan(0.5 * camera.vertical_fov_deg * (kPi / 180.0));
                const float r_px = std::clamp(static_cast<float>((body_r_sim / vz) * (H * 0.5) * f), 7.0f, 260.0f);
                const ImU32 accent_col = ImGui::ColorConvertFloat4ToU32(sel_card.accent);
                const ImU32 fill_col = (accent_col & 0x00FFFFFFu) | (54u << 24);
                const ImU32 wire_col = (accent_col & 0x00FFFFFFu) | (215u << 24);
                const ImU32 ring_col = IM_COL32(115, 224, 245, 165);

                // Predicted circular orbit ring around primary body when in Orbit mode
                if (!aiming_drag && ui.catalog_vel_mode == CatalogVelMode::Orbit && has_ref) {
                    const Vec3 ref_sim = ref_pos_m / len_unit;
                    const Vec3 r_vec = preview_sim - ref_sim;
                    const double r_xy = std::sqrt(r_vec.x * r_vec.x + r_vec.y * r_vec.y);
                    if (r_xy > 0.05) {
                        const Vec3 orb_center{ref_sim.x, ref_sim.y, preview_sim.z};
                        draw_projected_circle_3d(fg, camera, W, H, orb_center, {1, 0, 0}, {0, 1, 0},
                            r_xy, IM_COL32(95, 215, 240, 130), 1.4f, 64, true);
                    }
                }

                // Orbital plane ground projection + vertical drop line if z != 0
                if (std::abs(preview_sim.z) > 1e-3) {
                    const Vec3 ground_sim{preview_sim.x, preview_sim.y, 0.0};
                    ImVec2 ground_px{};
                    if (project_world_to_screen(camera, ground_sim, W, H, ground_px)) {
                        fg->AddLine(center_px, ground_px, IM_COL32(140, 210, 235, 150), 1.3f);
                        fg->AddCircle(ground_px, 5.0f, ring_col, 16, 1.4f);
                    }
                }
                // 3D Shape-Aware Ghost Preview (Torus rings, 3D Cube wireframe, or Sphere/Nugget)
                if (sel_template.shape == BodyShape::Torus) {
                    const double r_min = body_r_sim * sel_template.torus_minor_ratio;
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 1, 0}, body_r_sim + r_min, wire_col, 2.0f, 48, false);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 1, 0}, std::max(0.05, body_r_sim - r_min), wire_col, 1.8f, 40, false);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 1, 0}, body_r_sim, (accent_col & 0x00FFFFFFu) | (150u << 24), 1.3f, 48, true);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim + Vec3{0, 0, r_min}, {1, 0, 0}, {0, 1, 0}, body_r_sim, (accent_col & 0x00FFFFFFu) | (120u << 24), 1.1f, 36, false);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim - Vec3{0, 0, r_min}, {1, 0, 0}, {0, 1, 0}, body_r_sim, (accent_col & 0x00FFFFFFu) | (120u << 24), 1.1f, 36, false);
                } else if (sel_template.shape == BodyShape::Cube) {
                    const double L = body_r_sim * std::cbrt(kPi / 6.0);
                    ImVec2 cv[8]{};
                    bool ok[8]{};
                    for (int ci = 0; ci < 8; ++ci) {
                        const Vec3 corner{
                            preview_sim.x + ((ci & 1) ? L : -L),
                            preview_sim.y + ((ci & 2) ? L : -L),
                            preview_sim.z + ((ci & 4) ? L : -L)
                        };
                        ok[ci] = project_world_to_screen(camera, corner, W, H, cv[ci]);
                    }
                    const int edges[12][2] = {
                        {0,1},{2,3},{4,5},{6,7},{0,2},{1,3},{4,6},{5,7},{0,4},{1,5},{2,6},{3,7}
                    };
                    for (int ei = 0; ei < 12; ++ei) {
                        const int a = edges[ei][0], b = edges[ei][1];
                        if (ok[a] && ok[b]) fg->AddLine(cv[a], cv[b], wire_col, 2.0f);
                    }
                } else {
                    // Placement crosshair ring + 3D Ghost Sphere (filled silhouette + 2 orthogonal great circles)
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 1, 0},
                        body_r_sim * 1.25, ring_col, 1.3f, 36, false);
                    fg->AddCircleFilled(center_px, r_px, fill_col, 40);
                    fg->AddCircle(center_px, r_px, wire_col, 40, 2.0f);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 1, 0}, body_r_sim, wire_col, 1.2f, 32, false);
                    draw_projected_circle_3d(fg, camera, W, H, preview_sim, {1, 0, 0}, {0, 0, 1}, body_r_sim, (accent_col & 0x00FFFFFFu) | (130u << 24), 1.1f, 32, false);
                }

                // Velocity arrow preview
                const double speed_kms = preview_vel_m_s.length() * 1e-3;
                if (speed_kms > 0.05) {
                    const Vec3 tip_sim = aiming_drag
                        ? ui.catalog_hover_sim
                        : (preview_sim + (preview_vel_m_s * 1e-3) * (0.35 * re_to_sim));
                    ImVec2 tip_px{};
                    if (project_world_to_screen(camera, tip_sim, W, H, tip_px)) {
                        const ImU32 arrow_col = aiming_drag ? IM_COL32(255, 198, 92, 245) : IM_COL32(118, 238, 190, 225);
                        fg->AddLine(center_px, tip_px, arrow_col, 2.4f);
                        const float dx = tip_px.x - center_px.x, dy = tip_px.y - center_px.y;
                        const float plen = std::sqrt(dx * dx + dy * dy);
                        if (plen > 8.0f) {
                            const float ux = dx / plen, uy = dy / plen;
                            const float ah = 9.0f, aw = 5.0f;
                            const ImVec2 a1(tip_px.x - ux * ah - uy * aw, tip_px.y - uy * ah + ux * aw);
                            const ImVec2 a2(tip_px.x - ux * ah + uy * aw, tip_px.y - uy * ah - ux * aw);
                            fg->AddTriangleFilled(tip_px, a1, a2, arrow_col);
                        }
                    }
                }

                // Floating coordinate + speed badge
                const Vec3 pos_re_disp = preview_pos_m / kEarthRadius_m;
                char badge[160]{};
                std::snprintf(badge, sizeof(badge), "%s | X %+.2f | Y %+.2f | Z %+.2f R_e | v %.2f km/s",
                    tr(sel_card.title), pos_re_disp.x, pos_re_disp.y, pos_re_disp.z, speed_kms);
                const ImVec2 bpos(std::clamp(center_px.x + r_px + 10.0f, 16.0f, W - 340.0f),
                                  std::clamp(center_px.y - 12.0f, 58.0f, dock_top_y - 160.0f));
                ImGui::PushFont(mono_f);
                const ImVec2 tsz = ImGui::CalcTextSize(badge);
                ImGui::PopFont();
                fg->AddRectFilled(ImVec2(bpos.x - 7.0f, bpos.y - 4.0f),
                                  ImVec2(bpos.x + tsz.x + 7.0f, bpos.y + tsz.y + 4.0f),
                                  IM_COL32(7, 11, 24, 215), 6.0f);
                fg->AddRect(ImVec2(bpos.x - 7.0f, bpos.y - 4.0f),
                            ImVec2(bpos.x + tsz.x + 7.0f, bpos.y + tsz.y + 4.0f),
                            IM_COL32(110, 208, 232, 110), 6.0f);
                draw_shadow_text(fg, mono_f, mono_sz, bpos, IM_COL32(232, 246, 255, 245), badge);
                if (aiming_drag) {
                    draw_shadow_text(fg, ui_f, ui_sz * 0.92f, ImVec2(bpos.x, bpos.y + tsz.y + 8.0f),
                        IM_COL32(255, 210, 115, 240), tr(Key::CatalogDragVelHint));
                }
            }
        }

        // 3) Bottom Catalog Tray UI (Select Template + Placement Coordinates + Velocity Mode + Spawn Button)
        const float tray_w = std::min(830.0f, W - 32.0f);
        ImGui::SetNextWindowPos(ImVec2(W * 0.5f, dock_top_y - 10.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
        ImGui::SetNextWindowSize(ImVec2(tray_w, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.91f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        if (ImGui::Begin(tr(Key::CatalogTitle), nullptr, card_flags | ImGuiWindowFlags_AlwaysAutoResize)) {
            auto draw_cat_card = [&](int i, float w_card) {
                const bool selected = (ui.catalog_selected_idx == i);
                const float mul = selected ? 0.52f : 0.24f;
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(cards[i].accent.x * mul, cards[i].accent.y * mul, cards[i].accent.z * mul, selected ? 0.96f : 0.84f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(cards[i].accent.x * 0.62f, cards[i].accent.y * 0.62f, cards[i].accent.z * 0.62f, 0.98f));
                ImGui::PushStyleColor(ImGuiCol_Border, selected ? cards[i].accent : ImVec4(0.45f, 0.72f, 0.85f, 0.22f));
                ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, selected ? 2.0f : 1.0f);
                char btn[128]{};
                std::snprintf(btn, sizeof(btn), "%s\n%s##cat%d", tr(cards[i].title), tr(cards[i].sub), i);
                if (ImGui::Button(btn, ImVec2(w_card, 50.0f))) {
                    ui.catalog_selected_idx = i;
                }
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor(3);
            };

            // Row 1A: 5 Standard Solar-System & Jovian Templates
            const float card_w5 = (tray_w - 24.0f - 4.0f * 8.0f) / 5.0f;
            for (int i = 0; i < 5; ++i) {
                if (i > 0) ImGui::SameLine(0.0f, 8.0f);
                draw_cat_card(i, card_w5);
            }

            // Row 1B: 3 Physically Realizable Exotic Sandbox Templates (Gold Nugget | Donut Planet | Cube Earth)
            ImGui::Spacing();
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(ImVec4(0.95f, 0.80f, 0.34f, 0.95f), "%s", tr(Key::CatalogExoticLabel));
            ImGui::SameLine(0.0f, 10.0f);
            const float avail_exotic = std::max(240.0f, ImGui::GetContentRegionAvail().x);
            const float card_w3 = (avail_exotic - 2.0f * 8.0f) / 3.0f;
            for (int i = 5; i < 8; ++i) {
                if (i > 5) ImGui::SameLine(0.0f, 8.0f);
                draw_cat_card(i, card_w3);
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // Row 2: Placement toggles & Velocity mode pills
            ImGui::Checkbox(tr(Key::CatalogPlaceInView), &ui.catalog_viewport_place);
            ImGui::SameLine(0.0f, 12.0f);
            ImGui::Checkbox(tr(Key::CatalogSnapGrid), &ui.catalog_snap_grid);
            ImGui::SameLine(0.0f, 16.0f);
            ImGui::TextDisabled("|");
            ImGui::SameLine(0.0f, 12.0f);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(tr(Key::CatalogVelMode));
            ImGui::SameLine(0.0f, 6.0f);
            if (pill_toggle(tr(Key::CatalogVelOrbit), ui.catalog_vel_mode == CatalogVelMode::Orbit)) {
                ui.catalog_vel_mode = CatalogVelMode::Orbit;
            }
            ImGui::SameLine(0.0f, 4.0f);
            if (pill_toggle(tr(Key::CatalogVelZero), ui.catalog_vel_mode == CatalogVelMode::Zero)) {
                ui.catalog_vel_mode = CatalogVelMode::Zero;
            }
            ImGui::SameLine(0.0f, 4.0f);
            if (pill_toggle(tr(Key::CatalogVelManual), ui.catalog_vel_mode == CatalogVelMode::Manual)) {
                ui.catalog_vel_mode = CatalogVelMode::Manual;
            }
            if (!ui.setup.bodies.empty()) {
                ImGui::SameLine(0.0f, 14.0f);
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.55f, 0.22f, 0.28f, 0.80f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.28f, 0.34f, 0.96f));
                ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
                if (ImGui::Button(tr(Key::ClearScene))) {
                    ui.setup.bodies.clear();
                    ui.setup.impact_target.active = false;
                    ui.selected_body = -1;
                    ui.active_preset = DemoPreset::EmptySandbox;
                    ui.rebuild_cloud_requested = true;
                }
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(2);
            }

            // Row 3: Exact Position (R_e) + Velocity (km/s) + Spawn Here button
            ImGui::Spacing();
            ImGui::PushFont(mono_f);
            float pos_f[3] = {
                static_cast<float>(ui.catalog_pos_re.x),
                static_cast<float>(ui.catalog_pos_re.y),
                static_cast<float>(ui.catalog_pos_re.z)
            };
            ImGui::SetNextItemWidth(240.0f);
            if (ImGui::DragFloat3("##cat_pos", pos_f, 0.05f, -30.0f, 30.0f, "%.2f")) {
                ui.catalog_pos_re = {pos_f[0], pos_f[1], pos_f[2]};
            }
            ImGui::PopFont();
            ImGui::SameLine(0.0f, 6.0f);
            ImGui::TextDisabled("%s", tr(Key::PositionRe));

            ImGui::SameLine(0.0f, 14.0f);
            Vec3 dummy_ref{}; bool dummy_has_ref = false;
            const Vec3 eff_vel_kms = compute_spawn_vel_m_s(ui.catalog_pos_re * kEarthRadius_m, dummy_ref, dummy_has_ref) * 1e-3;
            float vel_f[3] = {
                static_cast<float>(eff_vel_kms.x),
                static_cast<float>(eff_vel_kms.y),
                static_cast<float>(eff_vel_kms.z)
            };
            ImGui::BeginDisabled(ui.catalog_vel_mode != CatalogVelMode::Manual);
            ImGui::PushFont(mono_f);
            ImGui::SetNextItemWidth(210.0f);
            if (ImGui::DragFloat3("##cat_vel", vel_f, 0.05f, -40.0f, 40.0f, "%.2f")) {
                ui.catalog_vel_kms = {vel_f[0], vel_f[1], vel_f[2]};
            }
            ImGui::PopFont();
            ImGui::EndDisabled();
            ImGui::SameLine(0.0f, 6.0f);
            ImGui::TextDisabled("%s", tr(Key::VelocityKms));

            ImGui::SameLine(0.0f, 14.0f);
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.58f, 0.70f, 0.95f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.26f, 0.70f, 0.84f, 1.00f));
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
            if (ImGui::Button(tr(Key::CatalogSpawnBtn), ImVec2(-1.0f, 0.0f))) {
                const Vec3 pos_m = ui.catalog_pos_re * kEarthRadius_m;
                Vec3 r_m{}; bool has_r = false;
                const Vec3 vel_m_s = compute_spawn_vel_m_s(pos_m, r_m, has_r);
                spawn_body_at(pos_m, vel_m_s);
            }
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(2);

            if (ui.catalog_viewport_place) {
                ImGui::Spacing();
                ImGui::TextDisabled("%s", tr(Key::CatalogHintPlace));
            }
        }
        ImGui::End();
        ImGui::PopStyleVar();
    } else if (ui.drawer == ActiveDrawer::Bodies) {
        const float card_w = 355.0f;
        const float max_h = std::max(320.0f, dock_top_y - 30.0f);
        ImGui::SetNextWindowPos(ImVec2(W - 16.0f, 14.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(card_w, std::min(640.0f, max_h)), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.90f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        if (ImGui::Begin(tr(Key::BodiesTitle), nullptr, card_flags)) {
            bool dirty = false;
            if (ui.setup.bodies.empty()) {
                ImGui::TextColored(ImVec4(0.62f, 0.88f, 0.96f, 1.0f), "%s", tr(Key::EmptySceneTitle));
                ImGui::TextWrapped("%s", tr(Key::EmptySceneHint));
                ImGui::Spacing();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.56f, 0.68f, 0.95f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.26f, 0.68f, 0.80f, 1.00f));
                ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
                if (ImGui::Button(tr(Key::OpenCatalogBtn), ImVec2(-1.0f, 30.0f))) {
                    ui.drawer = ActiveDrawer::Catalog;
                    ui.catalog_viewport_place = true;
                }
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(2);
            } else {
                for (int i = 0; i < static_cast<int>(ui.setup.bodies.size()); ++i) {
                    if (i > 0 && (i % 3) != 0) ImGui::SameLine(0.0f, 6.0f);
                    char chip[96]{};
                    std::snprintf(chip, sizeof(chip), "#%d %s##chip%d", i + 1, i18n::tr_body_name(ui.setup.bodies[i].name), i);
                    if (pill_toggle(chip, ui.selected_body == i)) {
                        ui.selected_body = i;
                    }
                }
            }
            ImGui::Spacing();
            ImGui::Separator();

            if (ui.selected_body >= 0 && ui.selected_body < static_cast<int>(ui.setup.bodies.size())) {
                auto& body = ui.setup.bodies[ui.selected_body];

                if (ImGui::CollapsingHeader(tr(Key::SecStructure), ImGuiTreeNodeFlags_DefaultOpen)) {
                    const bool is_stellar = (body.kind == BodyKind::Star || body.texture == PlanetTextureId::RocheStar);
                    const double r_unit = is_stellar ? kSolarRadius_m : kEarthRadius_m;
                    const double m_unit = is_stellar ? kSolarMass_kg : kEarthMass_kg;
                    ImGui::PushFont(mono_f);
                    float r_val = static_cast<float>(body.radius_m / r_unit);
                    const char* r_lbl = is_stellar ? (zh ? "半径 (R_sun)" : "Radius (R_sun)") : tr(Key::RadiusRe);
                    if (ImGui::DragFloat(r_lbl, &r_val, is_stellar ? 0.1f : 0.01f, 0.1f, is_stellar ? 100.0f : 8.0f, is_stellar ? "%.2f" : "%.5f")) {
                        body.radius_m = static_cast<double>(r_val) * r_unit;
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    float m_val = static_cast<float>(body.mass_kg / m_unit);
                    const char* m_lbl = is_stellar ? (zh ? "质量 (M_sun)" : "Mass (M_sun)") : tr(Key::MassMe);
                    if (ImGui::DragFloat(m_lbl, &m_val, is_stellar ? 0.05f : 0.01f, 0.005f, is_stellar ? 120.0f : 50.0f, is_stellar ? "%.3f" : "%.5f")) {
                        body.mass_kg = static_cast<double>(m_val) * m_unit;
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    ImGui::PopFont();

                    if (ImGui::Checkbox(tr(Key::Differentiated), &body.differentiated)) dirty = true;
                    if (body.differentiated) {
                        ImGui::PushFont(mono_f);
                        float cf = static_cast<float>(body.core_mass_fraction);
                        if (ImGui::SliderFloat(tr(Key::CoreFraction), &cf, 0.10f, 0.80f, "%.2f")) {
                            body.core_mass_fraction = cf; dirty = true;
                        }
                        ImGui::PopFont();
                    }
                    const char* mats[] = {tr(Key::MatSilicate), tr(Key::MatIron), tr(Key::MatIce), tr(Key::MatIdealGas), tr(Key::MatGold)};
                    int mid = static_cast<int>(body.mantle_material);
                    if (ImGui::Combo(tr(Key::Material), &mid, mats, 5)) {
                        body.mantle_material = static_cast<MaterialId>(mid); dirty = true;
                    }

                    ImGui::PushFont(mono_f);
                    const char* pos_lbl = is_stellar ? (zh ? "位置 (R_sun)" : "Position (R_sun)") : tr(Key::PositionRe);
                    float pos[3] = {
                        static_cast<float>(body.position_m.x / r_unit),
                        static_cast<float>(body.position_m.y / r_unit),
                        static_cast<float>(body.position_m.z / r_unit)
                    };
                    if (ImGui::DragFloat3(pos_lbl, pos, is_stellar ? 0.25f : 0.02f, is_stellar ? -200.0f : -20.0f, is_stellar ? 200.0f : 20.0f, "%.2f")) {
                        body.position_m = {pos[0] * r_unit, pos[1] * r_unit, pos[2] * r_unit};
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    float vel[3] = {
                        static_cast<float>(body.velocity_m_s.x * 1e-3),
                        static_cast<float>(body.velocity_m_s.y * 1e-3),
                        static_cast<float>(body.velocity_m_s.z * 1e-3)
                    };
                    if (ImGui::DragFloat3(tr(Key::VelocityKms), vel, is_stellar ? 0.5f : 0.05f, is_stellar ? -600.0f : -40.0f, is_stellar ? 600.0f : 40.0f, "%.2f")) {
                        body.velocity_m_s = {vel[0] * 1e3, vel[1] * 1e3, vel[2] * 1e3};
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    int bpts = static_cast<int>(body.target_particles / 1000u);
                    if (ImGui::SliderInt(tr(Key::Particles), &bpts, 1, 150, "%d k")) {
                        body.target_particles = static_cast<std::uint32_t>(bpts) * 1000u;
                    }
                    if (ImGui::IsItemDeactivatedAfterEdit()) dirty = true;
                    ImGui::PopFont();

                    ImGui::Spacing();
                    const float bw = (ImGui::GetContentRegionAvail().x - 12.0f) / 3.0f;
                    if (ImGui::Button(tr(Key::FocusBody), ImVec2(bw, 0.0f))) {
                        ui.focus_selected_requested = true;
                    }
                    ImGui::SameLine(0.0f, 6.0f);
                    if (ImGui::Button(tr(Key::DuplicateBody), ImVec2(bw, 0.0f))) {
                        BodySpec copy = body;
                        copy.position_m.x += std::max(body.radius_m * 2.5, kEarthRadius_m * 1.5);
                        ui.setup.bodies.push_back(copy);
                        ui.setup.impact_target.active = false;
                        ui.selected_body = static_cast<int>(ui.setup.bodies.size()) - 1;
                        dirty = true;
                    }
                    ImGui::SameLine(0.0f, 6.0f);
                    if (ImGui::Button(tr(Key::RemoveBody), ImVec2(bw, 0.0f))) {
                        ui.setup.bodies.erase(ui.setup.bodies.begin() + ui.selected_body);
                        ui.setup.impact_target.active = false;
                        if (ui.setup.bodies.empty()) {
                            ui.selected_body = -1;
                            ui.active_preset = DemoPreset::EmptySandbox;
                        } else {
                            ui.selected_body = std::clamp(ui.selected_body, 0, static_cast<int>(ui.setup.bodies.size()) - 1);
                        }
                        dirty = true;
                    }
                    if (ui.setup.bodies.size() > 1) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.55f, 0.22f, 0.28f, 0.78f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.28f, 0.34f, 0.94f));
                        if (ImGui::Button(tr(Key::ClearScene), ImVec2(-1.0f, 0.0f))) {
                            ui.setup.bodies.clear();
                            ui.setup.impact_target.active = false;
                            ui.selected_body = -1;
                            ui.active_preset = DemoPreset::EmptySandbox;
                            dirty = true;
                        }
                        ImGui::PopStyleColor(2);
                    }
                }
            }

            if (ImGui::CollapsingHeader(tr(Key::SecSolver), ImGuiTreeNodeFlags_DefaultOpen)) {
                    int backend = ui.cpu_backend ? 1 : 0;
                    const char* names[] = {"GPU Vulkan", "CPU FP64"};
                    if (ImGui::Combo(zh ? "求解后端" : "Solver backend", &backend, names, 2)) {
                        ui.cpu_backend = backend == 1;
                        ui.sim_running = false;
                        ui.rebuild_cloud_requested = true;
                    }
                    ImGui::TextWrapped("%s", zh ? "切换后端会重置场景。" : "Changing backend resets the scene.");
                    if (ui.cpu_backend) {
                        ImGui::SliderInt(zh ? "CPU 线程数" : "CPU threads", &ui.cpu_threads, 0, 32);
                        if (ui.cpu_threads == 0) ImGui::TextUnformatted(zh ? "0 = 自动" : "0 = automatic");
                        ImGui::TextWrapped("%s", zh ? "CPU 计算，Vulkan 渲染；后台每次求解一步。" :
                            "CPU physics, Vulkan rendering; one background step at a time.");
                    }

                    ImGui::PushFont(mono_f);
                    if (ImGui::SliderInt(tr(Key::PresetTotal), &ui.particle_budget_k, 4, 200, "%d k")) {}
                    if (ImGui::IsItemDeactivatedAfterEdit()) ui.load_preset_requested = true;
                    ImGui::PopFont();

                    if (ImGui::Checkbox(tr(Key::SphHydro), &ui.setup.enable_sph)) {
                        solver.enable_sph = ui.setup.enable_sph;
                    }
                    ImGui::BeginDisabled(ui.cpu_backend);
                    if (ImGui::Checkbox(tr(Key::PreRelaxPlanets), &ui.auto_relax_planets)) dirty = true;
                    if (ui.auto_relax_planets) {
                        ImGui::PushFont(mono_f);
                        ImGui::SliderInt(tr(Key::RelaxSteps), &ui.relax_steps, 60, 500, "%d");
                        ImGui::PopFont();
                        if (ImGui::Button(tr(Key::ReEquilibrateNow), ImVec2(-1.0f, 0.0f))) ui.force_relax_requested = true;
                    }
                    ImGui::EndDisabled();
                    if (ui.cpu_backend) ImGui::TextWrapped("%s", zh ? "CPU 后端使用解析初态，不执行 GPU 松弛。" :
                        "CPU uses the scene initializer without GPU relaxation.");
                    ImGui::PushFont(mono_f);
                    ImGui::SliderFloat(tr(Key::BhTheta), &solver.bh_theta, 0.25f, 1.0f, "%.2f");
                    ImGui::SliderFloat(tr(Key::CflFactor), &solver.cfl_factor, 0.10f, 0.50f, "%.2f");
                    ImGui::SliderFloat(tr(Key::DtMultiplier), &solver.dt_multiplier, 0.25f, ui.cpu_backend ? 1.0f : 2.0f, "%.2fx");
                    ImGui::SliderFloat(tr(Key::ViscAlpha), &solver.alpha_visc, 0.0f, 2.5f, "%.2f");
                ImGui::PopFont();
            }

            if (dirty) ui.rebuild_cloud_requested = true;
        }
        ImGui::End();
        ImGui::PopStyleVar();
    } else if (ui.drawer == ActiveDrawer::Telemetry) {
        const float dash_w = std::min(790.0f, W - 32.0f);
        ImGui::SetNextWindowPos(ImVec2(W * 0.5f, dock_top_y - 10.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
        ImGui::SetNextWindowSize(ImVec2(dash_w, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.90f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        if (ImGui::Begin(tr(Key::TelemetryTitle), nullptr, card_flags | ImGuiWindowFlags_AlwaysAutoResize)) {
            const auto& st = solver.latest_stats();
            const auto& hist = solver.history();

            ImGui::PushFont(mono_f);
            ImGui::TextColored(ImVec4(0.55f, 0.93f, 0.95f, 1.0f),
                "Step %llu | dt %.2f s | Max %.2f km/s | Wall %.1f s",
                static_cast<unsigned long long>(solver.step_counter()),
                solver.current_dt_s(), st.max_speed_km_s, ui.wallclock_s);
            if (solver.render_only()) ImGui::Text("CPU step %.1f ms | %s", ui.cpu_step_ms,
                ui.cpu_busy ? "Computing..." : "Ready");
            ImGui::PopFont();
            ImGui::Spacing();

            const float cw = (dash_w - 24.0f - 16.0f) / 3.0f;
            const float ch = 80.0f;

            draw_spark_card(tr(Key::ChartMomentum), "kg m/s", hist,
                [](const SimStatsSample& s) { return s.momentum_si; }, IM_COL32(222, 181, 250, 245), mono_f, cw, ch);
            ImGui::SameLine(0.0f, 8.0f);
            draw_spark_card(tr(Key::ChartAngMomentum), "kg m2/s", hist,
                [](const SimStatsSample& s) { return s.angular_momentum_si; }, IM_COL32(97, 207, 234, 245), mono_f, cw, ch);
            ImGui::SameLine(0.0f, 8.0f);
            draw_spark_card(tr(Key::ChartKinetic), "J", hist,
                [](const SimStatsSample& s) { return s.kinetic_energy_j; }, IM_COL32(118, 224, 178, 245), mono_f, cw, ch);

            draw_spark_card(tr(Key::ChartThermal), "J", hist,
                [](const SimStatsSample& s) { return s.thermal_energy_j; }, IM_COL32(252, 176, 86, 245), mono_f, cw, ch);
            ImGui::SameLine(0.0f, 8.0f);
            draw_bar_card(tr(Key::HistRadius), st.rad_hist, IM_COL32(97, 207, 234, 215), cw, ch);
            ImGui::SameLine(0.0f, 8.0f);
            draw_bar_card(tr(Key::HistSpeed), st.spd_hist, IM_COL32(222, 181, 250, 215), cw, ch);
        }
        ImGui::End();
        ImGui::PopStyleVar();
    } else if (ui.drawer == ActiveDrawer::Optics) {
        const float card_w = 335.0f;
        ImGui::SetNextWindowPos(ImVec2(W - 16.0f, 14.0f), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(card_w, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.90f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        if (ImGui::Begin(tr(Key::OpticsTitle), nullptr, card_flags | ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::SeparatorText(tr(Key::SecSurface));
            const char* cmodes[] = {
                tr(Key::ModeRealistic), tr(Key::ModeTemp), tr(Key::ModeVelocity),
                tr(Key::ModeDensity), tr(Key::ModeMaterial)
            };
            int cm = static_cast<int>(render.color_mode);
            if (ImGui::Combo(tr(Key::Shading), &cm, cmodes, 5)) render.color_mode = static_cast<ColorMode>(cm);
            ImGui::Checkbox(tr(Key::SmoothIsosurface), &render.smooth_surface);
            if (render.smooth_surface) {
                ImGui::PushFont(mono_f);
                ImGui::SliderInt(tr(Key::BilateralRadius), &render.smooth_radius_px, 2, 16, "%d px");
                ImGui::PopFont();
                ImGui::BeginDisabled(ui.cpu_backend);
                ImGui::Checkbox(tr(Key::EclipseShadows), &render.eclipse_shadows);
                ImGui::EndDisabled();
            }
            ImGui::PushFont(mono_f);
            ImGui::SliderFloat(tr(Key::ParticleScale), &render.particle_size, 0.40f, 2.4f, "%.2f");
            ImGui::SliderFloat(tr(Key::Exposure), &render.exposure, 0.25f, 3.0f, "%.2f");
            ImGui::SliderFloat(tr(Key::MilkyWayBright), &render.sky_intensity, 0.0f, 2.0f, "%.2f");
            ImGui::PopFont();
            ImGui::Checkbox(tr(Key::AdditiveMode), &render.additive_blend);
            ImGui::Checkbox(tr(Key::MilkyWayBackdrop), &render.show_skybox);
            ImGui::Checkbox(tr(Key::ReferenceGrid), &render.show_grid);

            if (render.black_hole_active) {
                ImGui::SeparatorText(tr(Key::SecBlackHole));
                ImGui::PushFont(mono_f);
                ImGui::SliderFloat(tr(Key::KerrSpinLabel), &render.kerr_spin, -0.98f, 0.98f, "%.2f");
                ImGui::SliderFloat(tr(Key::KerrQualityLabel), &render.bh_quality, 0.50f, 2.0f, "%.2fx");
                ImGui::SliderFloat(tr(Key::KerrBeamingLabel), &render.bh_beaming, 0.0f, 1.5f, "%.2f");
                ImGui::PopFont();
            }

            bool vsync = ctx.vsync_enabled();
            if (ImGui::Checkbox(tr(Key::VSyncFifo), &vsync)) ctx.set_vsync(vsync);

            const char* langs[] = {"English", "简体中文"};
            int li = static_cast<int>(i18n::language());
            if (ImGui::Combo(tr(Key::LanguageLabel), &li, langs, 2)) {
                i18n::set_language(static_cast<i18n::Language>(li));
            }

            ImGui::SeparatorText(tr(Key::SecCamera));
            ImGui::PushFont(mono_f);
            float fov = static_cast<float>(camera.vertical_fov_deg);
            if (ImGui::SliderFloat(tr(Key::FovLabel), &fov, 20.0f, 95.0f, "%.1f deg")) camera.vertical_fov_deg = fov;
            ImGui::PopFont();
            ImGui::Checkbox(tr(Key::AutoOrbit), &controls.auto_orbit);

            if (ImGui::Button(tr(Key::ViewFront), ImVec2(98.0f, 0.0f))) {
                camera.anchor = {0.5, 0.0, 0.0};
                camera.offset = {0.0, -4.6, 1.25};
                camera.look_at(camera.anchor);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr(Key::ViewTop), ImVec2(98.0f, 0.0f))) {
                camera.anchor = {0.5, 0.0, 0.0};
                camera.offset = {0.0, -0.35, 5.4};
                camera.look_at(camera.anchor);
            }
            ImGui::SameLine();
            if (ImGui::Button(tr(Key::ViewClose), ImVec2(98.0f, 0.0f))) {
                camera.anchor = {0.0, 0.0, 0.0};
                camera.offset = {-1.7, -2.1, 0.65};
                camera.look_at(camera.anchor);
            }

            ImGui::Separator();
            ImGui::TextDisabled("%s", tr(Key::ControlsHint1));
            ImGui::TextDisabled("%s", tr(Key::ControlsHint2));
        }
        ImGui::End();
        ImGui::PopStyleVar();
    }

    // -------------------------------------------------------------------------
    // 5) About Modal
    // -------------------------------------------------------------------------
    if (ui.show_about_modal) {
        ImGui::OpenPopup(tr(Key::AboutTitle));
        ui.show_about_modal = false;
    }
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal(tr(Key::AboutTitle), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        if (ctx.logo_256_texture()) {
            ImGui::Image(reinterpret_cast<ImTextureID>(ctx.logo_256_texture()), ImVec2(96.0f, 96.0f));
            ImGui::SameLine(0.0f, 16.0f);
        }
        ImGui::BeginGroup();
        ImGui::TextColored(ImVec4(0.55f, 0.93f, 0.95f, 1.0f), "CaeloSPH  v%s", CAELOSPH_VERSION_STRING);
        ImGui::Text("%s", tr(Key::AboutSubtitle));
        ImGui::TextDisabled("%s", tr(Key::AboutPoweredBy));
        ImGui::Spacing();
        ImGui::Text("%s", tr(Key::AboutLicense));
        ImGui::PushFont(mono_f);
        ImGui::TextDisabled("%s: %s", tr(Key::AboutGpu), ctx.device_name().c_str());
        ImGui::PopFont();
        ImGui::TextDisabled("%s", tr(Key::AboutStarMap));
        ImGui::TextDisabled("%s", tr(Key::AboutPlanets));
        ImGui::TextDisabled("%s", tr(Key::AboutBlackHole));
        ImGui::TextDisabled("%s", tr(Key::AboutFonts));
        ImGui::EndGroup();

        ImGui::Separator();
        if (ImGui::Button(tr(Key::Close), ImVec2(120.0f, 0.0f))) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

} // namespace caelosph
