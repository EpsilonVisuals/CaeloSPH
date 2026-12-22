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
            i18n::tr_preset(DemoPreset::GalaxyMerger)
        };
        int cur_p = static_cast<int>(ui.active_preset);
        ImGui::SetNextItemWidth(258.0f);
        if (ImGui::Combo("##scenario", &cur_p, presets, 5)) {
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
            draw_shadow_text(fg, ui_f, ui_sz, ImVec2(x, y), IM_COL32(238, 246, 254, 240), i18n::tr_body_name(b.name));
            y += 22.0f;
            char line1[160]{};
            std::snprintf(line1, sizeof(line1), "R %.3f R_e | M %.4f M_e | %s",
                b.radius_m / kEarthRadius_m, b.mass_kg / kEarthMass_kg,
                b.differentiated ? tr(Key::DifferentiatedShort) : tr(Key::MonolithicShort));
            draw_shadow_text(fg, mono_f, mono_sz, ImVec2(x, y), IM_COL32(175, 196, 216, 220), line1);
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
    // 4) Contextual Floating Drawers
    // -------------------------------------------------------------------------
    const ImGuiWindowFlags card_flags =
        ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings;

    if (ui.drawer == ActiveDrawer::Catalog) {
        const float tray_w = std::min(790.0f, W - 32.0f);
        ImGui::SetNextWindowPos(ImVec2(W * 0.5f, dock_top_y - 10.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
        ImGui::SetNextWindowSize(ImVec2(tray_w, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.90f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 14.0f);
        if (ImGui::Begin(tr(Key::CatalogTitle), nullptr, card_flags | ImGuiWindowFlags_AlwaysAutoResize)) {
            struct CardDef { Key title; Key sub; const char* id; Vec3 pos_re; Vec3 vel_kms; ImVec4 accent; };
            const double off = static_cast<double>(ui.setup.bodies.size()) * 1.1;
            const CardDef cards[] = {
                {Key::BodyEarth,   Key::BodyEarthSub,   "Earth",    {off, 0.0, 0.0},           {-2.0, 0.0, 0.0},  {0.22f, 0.56f, 0.88f, 0.9f}},
                {Key::BodyMercury, Key::BodyMercurySub, "Mercury",  {2.2 + off * 0.3, 0.4, 0}, {-4.8, -0.8, 0.0}, {0.62f, 0.60f, 0.58f, 0.9f}},
                {Key::BodyMars,    Key::BodyMarsSub,    "Mars",     {-2.3 - off * 0.3, 0.6, 0},{4.5, -0.7, 0.0},  {0.82f, 0.42f, 0.25f, 0.9f}},
                {Key::BodyMoon,    Key::BodyMoonSub,    "Moon",     {1.8, 1.5, 0.0},           {-3.2, -2.0, 0.0}, {0.72f, 0.74f, 0.78f, 0.9f}},
                {Key::BodyJovian,  Key::BodyJovianSub,  "GasGiant", {4.4, -1.4, 0.0},          {-3.0, 1.0, 0.0},  {0.85f, 0.66f, 0.46f, 0.9f}},
            };

            const float card_w = (tray_w - 24.0f - 4.0f * 8.0f) / 5.0f;
            for (int i = 0; i < 5; ++i) {
                if (i > 0) ImGui::SameLine(0.0f, 8.0f);
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(cards[i].accent.x * 0.28f, cards[i].accent.y * 0.28f, cards[i].accent.z * 0.28f, 0.86f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(cards[i].accent.x * 0.48f, cards[i].accent.y * 0.48f, cards[i].accent.z * 0.48f, 0.96f));
                ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 10.0f);
                char btn[128]{};
                std::snprintf(btn, sizeof(btn), "%s\n%s##cat%d", tr(cards[i].title), tr(cards[i].sub), i);
                if (ImGui::Button(btn, ImVec2(card_w, 58.0f))) {
                    auto b = make_catalog_body(cards[i].id, cards[i].pos_re * kEarthRadius_m, cards[i].vel_kms * 1e3);
                    ui.setup.bodies.push_back(b);
                    ui.selected_body = static_cast<int>(ui.setup.bodies.size()) - 1;
                    ui.rebuild_cloud_requested = true;
                    ui.drawer = ActiveDrawer::Bodies;
                }
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(2);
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
            for (int i = 0; i < static_cast<int>(ui.setup.bodies.size()); ++i) {
                if (i > 0 && (i % 3) != 0) ImGui::SameLine(0.0f, 6.0f);
                char chip[96]{};
                std::snprintf(chip, sizeof(chip), "%s##chip%d", i18n::tr_body_name(ui.setup.bodies[i].name), i);
                if (pill_toggle(chip, ui.selected_body == i)) {
                    ui.selected_body = i;
                }
            }
            ImGui::Spacing();
            ImGui::Separator();

            if (ui.selected_body >= 0 && ui.selected_body < static_cast<int>(ui.setup.bodies.size())) {
                auto& body = ui.setup.bodies[ui.selected_body];
                bool dirty = false;

                if (ImGui::CollapsingHeader(tr(Key::SecStructure), ImGuiTreeNodeFlags_DefaultOpen)) {
                    ImGui::PushFont(mono_f);
                    float r_re = static_cast<float>(body.radius_m / kEarthRadius_m);
                    if (ImGui::DragFloat(tr(Key::RadiusRe), &r_re, 0.01f, 0.1f, 8.0f, "%.5f")) {
                        body.radius_m = static_cast<double>(r_re) * kEarthRadius_m;
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    float m_me = static_cast<float>(body.mass_kg / kEarthMass_kg);
                    if (ImGui::DragFloat(tr(Key::MassMe), &m_me, 0.01f, 0.005f, 50.0f, "%.5f")) {
                        body.mass_kg = static_cast<double>(m_me) * kEarthMass_kg;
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
                    const char* mats[] = {tr(Key::MatSilicate), tr(Key::MatIron), tr(Key::MatIce), tr(Key::MatIdealGas)};
                    int mid = static_cast<int>(body.mantle_material);
                    if (ImGui::Combo(tr(Key::Material), &mid, mats, 4)) {
                        body.mantle_material = static_cast<MaterialId>(mid); dirty = true;
                    }

                    ImGui::PushFont(mono_f);
                    float pos[3] = {
                        static_cast<float>(body.position_m.x / kEarthRadius_m),
                        static_cast<float>(body.position_m.y / kEarthRadius_m),
                        static_cast<float>(body.position_m.z / kEarthRadius_m)
                    };
                    if (ImGui::DragFloat3(tr(Key::PositionRe), pos, 0.02f, -20.0f, 20.0f, "%.3f")) {
                        body.position_m = {pos[0] * kEarthRadius_m, pos[1] * kEarthRadius_m, pos[2] * kEarthRadius_m};
                        ui.setup.impact_target.active = false;
                        dirty = true;
                    }
                    float vel[3] = {
                        static_cast<float>(body.velocity_m_s.x * 1e-3),
                        static_cast<float>(body.velocity_m_s.y * 1e-3),
                        static_cast<float>(body.velocity_m_s.z * 1e-3)
                    };
                    if (ImGui::DragFloat3(tr(Key::VelocityKms), vel, 0.05f, -40.0f, 40.0f, "%.3f")) {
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

                    if (ui.setup.bodies.size() > 1) {
                        if (ImGui::Button(tr(Key::RemoveBody), ImVec2(-1.0f, 0.0f))) {
                            ui.setup.bodies.erase(ui.setup.bodies.begin() + ui.selected_body);
                            ui.selected_body = std::max(0, ui.selected_body - 1);
                            dirty = true;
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
