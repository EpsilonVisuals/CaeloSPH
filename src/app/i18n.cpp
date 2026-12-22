#include "app/i18n.hpp"
#include <SDL3/SDL.h>
#include <cstring>

namespace caelosph::i18n {
namespace {
Language g_lang = Language::En;
} // namespace

void init_system_language() {
    int count = 0;
    SDL_Locale** locales = SDL_GetPreferredLocales(&count);
    if (locales) {
        for (int i = 0; i < count; ++i) {
            if (locales[i] && locales[i]->language && std::strncmp(locales[i]->language, "zh", 2) == 0) {
                g_lang = Language::ZhCN;
                break;
            }
        }
        SDL_free(locales);
    }
}

Language language() { return g_lang; }
void set_language(Language lang) { g_lang = lang; }
void toggle_language() { g_lang = (g_lang == Language::En) ? Language::ZhCN : Language::En; }

const char* tr(Key key) {
    const bool zh = (g_lang == Language::ZhCN);
    switch (key) {
    case Key::AboutTitle:          return zh ? "关于 CaeloSPH" : "About CaeloSPH";
    case Key::AboutSubtitle:       return zh ? "开源天体物理 SPH 与 N-Body 仿真引擎" : "Open-Source Astrophysical SPH & N-Body Simulator";
    case Key::AboutPoweredBy:      return zh ? "基于 Caelovista Vulkan 1.3 架构驱动" : "Powered by Caelovista Vulkan 1.3 Architecture";
    case Key::AboutLicense:        return zh ? "开源协议: GNU GPLv3" : "License: GNU General Public License v3.0 (GPLv3)";
    case Key::AboutGpu:            return zh ? "图形设备" : "GPU";
    case Key::AboutStarMap:        return zh ? "银河星图: NASA/GSFC SVS Deep Star Maps 2020 (公有领域)" : "Star Map: NASA/GSFC SVS Deep Star Maps 2020 (Public Domain)";
    case Key::AboutPlanets:        return zh ? "行星贴图: Solar System Scope (CC BY 4.0) | NASA LROC / JPL" : "Planets: Solar System Scope (CC BY 4.0) | NASA LROC / JPL";
    case Key::AboutBlackHole:      return zh ? "克尔黑洞 RK4 着色器: 适配自 baopinshui/NPGS (GNU GPLv3)" : "Kerr Black Hole RK4: Adapted from baopinshui/NPGS (GNU GPLv3)";
    case Key::AboutFonts:          return zh ? "界面字体: Montserrat | JetBrains Mono | Noto Sans SC (OFL 1.1)" : "Fonts: Montserrat | JetBrains Mono | Noto Sans SC (OFL 1.1)";
    case Key::AboutTooltip:        return zh ? "关于 CaeloSPH (GPLv3 | Caelovista 技术)" : "About CaeloSPH (GPLv3 | Caelovista Tech)";
    case Key::Close:               return zh ? "关闭" : "Close";
    case Key::HudHiddenHint:       return zh ? "界面已隐藏 (按 H 恢复)" : "HUD hidden (press H to restore)";

    case Key::PresetEarthMercury:   return zh ? "地球 - 水星大撞击" : "Earth - Mercury Impact";
    case Key::PresetTheiaMoon:      return zh ? "忒伊亚成月 (Hull 2024)" : "Theia Impact (Hull 2024)";
    case Key::PresetTheiaTillotson: return zh ? "忒伊亚成月 (Ruiz-Bonilla 2021)" : "Theia Tillotson (Ruiz-Bonilla 2021)";
    case Key::PresetAccretionDisk:  return zh ? "黑洞吸积盘" : "Black Hole Accretion Disk";
    case Key::PresetGalaxyMerger:   return zh ? "双螺旋星系并合" : "Spiral Galaxy Merger";
    case Key::PresetBetaLyrae:      return zh ? "渐台二双星洛希瓣 (Beta Lyrae)" : "Beta Lyrae (Roche Lobe)";
    case Key::PresetEmptySandbox:   return zh ? "空沙盒场景" : "Empty Sandbox";

    case Key::Run:                 return zh ? " 运行 " : "  Run  ";
    case Key::Pause:               return zh ? " 暂停 " : " Pause ";
    case Key::RunPauseTip:         return zh ? "运行 / 暂停 GPU 物理演算 (Space)" : "Run / Pause GPU Physics (Space)";
    case Key::Step:                return zh ? "单步" : "Step";
    case Key::Reset:               return zh ? "重置" : "Reset";
    case Key::SubstepsTip:         return zh ? "每渲染帧执行的物理子步数" : "Physics substeps per rendered frame";
    case Key::DrawerCatalog:       return zh ? "+ 天体库" : "+ Catalog";
    case Key::DrawerBodies:        return zh ? "天体与求解" : "Bodies";
    case Key::DrawerTelemetry:     return zh ? "物理遥测" : "Telemetry";
    case Key::DrawerOptics:        return zh ? "光学与镜头" : "Optics";

    case Key::DifferentiatedShort: return zh ? "核幔分层" : "Differentiated";
    case Key::MonolithicShort:     return zh ? "均质结构" : "Monolithic";
    case Key::EquilibriumReady:    return zh ? "静水力学平衡就绪" : "Hydrostatic Equilibrium Ready";
    case Key::SolverSph:           return zh ? "GPU LBVH + Tillotson SPH" : "GPU LBVH + Tillotson SPH";
    case Key::SolverNBody:         return zh ? "GPU LBVH 纯引力 N-Body" : "GPU LBVH N-Body";

    case Key::CatalogTitle:        return zh ? "天体模板库 (点击 3D 视口放置或指定坐标)" : "Celestial Catalog (click 3D viewport or set coordinates)";
    case Key::CatalogPlaceInView:  return zh ? "3D 视口放置" : "3D Click Place";
    case Key::CatalogSnapGrid:     return zh ? "网格吸附" : "Snap Grid";
    case Key::CatalogSpawnBtn:     return zh ? "在此坐标放置" : "Spawn Here";
    case Key::CatalogVelMode:      return zh ? "初速度" : "Velocity";
    case Key::CatalogVelManual:    return zh ? "手动" : "Manual";
    case Key::CatalogVelZero:      return zh ? "静止" : "Rest";
    case Key::CatalogVelOrbit:     return zh ? "圆轨道" : "Orbit";
    case Key::CatalogHintPlace:    return zh ? "左键点击: 放置 | 左键拖动: 拉出初速度矢量 | 右键拖动: 旋转镜头 | Esc: 退出" : "LMB Click: Place | LMB Drag: Aim Velocity | RMB Drag: Orbit | Esc: Exit";
    case Key::CatalogDragVelHint:  return zh ? "松开左键以当前速度矢量发射" : "Release LMB to launch with aimed velocity";
    case Key::BodyEarth:           return zh ? "地球" : "Earth";
    case Key::BodyEarthSub:        return zh ? "1.0 R_e | 铁核硅酸盐幔" : "1.0 R_e | Iron/Silicate";
    case Key::BodyMercury:         return zh ? "水星" : "Mercury";
    case Key::BodyMercurySub:      return zh ? "0.38 R_e | 高密度铁核" : "0.38 R_e | Heavy Core";
    case Key::BodyMars:            return zh ? "火星" : "Mars";
    case Key::BodyMarsSub:         return zh ? "0.53 R_e | 岩质行星" : "0.53 R_e | Rocky";
    case Key::BodyMoon:            return zh ? "月球" : "Moon";
    case Key::BodyMoonSub:         return zh ? "0.27 R_e | 硅酸盐卫星" : "0.27 R_e | Silicate";
    case Key::BodyJovian:          return zh ? "气态巨行星" : "Jovian Giant";
    case Key::BodyJovianSub:       return zh ? "2.5 R_e | 理想气体包层" : "2.5 R_e | Gas Envelope";
    case Key::CatalogExoticLabel:  return zh ? "奇异沙盒天体" : "Exotic Sandbox";
    case Key::BodyGoldNugget:      return zh ? "黄金行星块" : "Gold Nugget";
    case Key::BodyGoldNuggetSub:   return zh ? "0.65 R_e | 纯金 Tillotson" : "0.65 R_e | Pure Au EOS";
    case Key::BodyDonutPlanet:     return zh ? "甜甜圈行星" : "Donut Planet";
    case Key::BodyDonutPlanetSub:  return zh ? "2.0 R_e | 离心平衡环面" : "2.0 R_e | Spinning Torus";
    case Key::BodyCubeEarth:       return zh ? "立方体地球" : "Cube Earth";
    case Key::BodyCubeEarthSub:    return zh ? "1.0 R_e | 立方自引力坍缩" : "1.0 R_e | Gravity Collapse";

    case Key::BodiesTitle:         return zh ? "天体与物理求解器" : "Bodies & Solver";
    case Key::SecStructure:        return zh ? "结构与运动学" : "Structure & Kinematics";
    case Key::RadiusRe:            return zh ? "半径 (R_e)" : "Radius (R_e)";
    case Key::MassMe:              return zh ? "质量 (M_e)" : "Mass (M_e)";
    case Key::Differentiated:      return zh ? "核幔分层结构" : "Differentiated Core/Mantle";
    case Key::CoreFraction:        return zh ? "核心质量占比" : "Core Fraction";
    case Key::Material:            return zh ? "地幔材质" : "Material";
    case Key::MatSilicate:         return zh ? "硅酸盐 (Tillotson)" : "Silicate (Tillotson)";
    case Key::MatIron:             return zh ? "铁核 (Tillotson)" : "Iron (Tillotson)";
    case Key::MatIce:              return zh ? "水冰 (Tillotson)" : "Water Ice";
    case Key::MatIdealGas:         return zh ? "理想气体 (gamma=5/3)" : "Ideal Gas";
    case Key::MatGold:             return zh ? "黄金 (Au Tillotson)" : "Gold (Au Tillotson)";
    case Key::PositionRe:          return zh ? "位置 (R_e)" : "Position (R_e)";
    case Key::VelocityKms:         return zh ? "速度 (km/s)" : "Velocity (km/s)";
    case Key::Particles:           return zh ? "天体粒子数" : "Particles";
    case Key::FocusBody:           return zh ? "聚焦镜头 (F)" : "Focus (F)";
    case Key::DuplicateBody:       return zh ? "复制天体" : "Duplicate";
    case Key::RemoveBody:          return zh ? "移除天体" : "Remove";
    case Key::ClearScene:          return zh ? "清空场景" : "Clear All";
    case Key::EmptySceneTitle:     return zh ? "空沙盒场景" : "Empty Sandbox";
    case Key::EmptySceneHint:      return zh ? "点击 + 天体库 在 3D 视口中自由放置天体" : "Open + Catalog to place bodies in the 3D viewport";
    case Key::OpenCatalogBtn:      return zh ? "打开 + 天体库 放置天体" : "Open + Catalog to Spawn";
    case Key::SecSolver:           return zh ? "物理求解器与预平衡松弛" : "Physics Solver & Hydrostatic Relaxation";
    case Key::PresetTotal:         return zh ? "场景总粒子预算" : "Preset Total";
    case Key::SphHydro:            return zh ? "启用 SPH 流体动力学" : "SPH Hydrodynamics";
    case Key::PreRelaxPlanets:     return zh ? "行星自动临界阻尼预平衡" : "Pre-Relax Planets (Critical Damping)";
    case Key::RelaxSteps:          return zh ? "松弛步数" : "Relax Steps";
    case Key::ReEquilibrateNow:    return zh ? "立即重新预平衡" : "Re-Equilibrate Now";
    case Key::BhTheta:             return zh ? "Barnes-Hut 张角 Theta" : "Barnes-Hut Theta";
    case Key::CflFactor:           return zh ? "CFL 时间步系数" : "CFL Factor";
    case Key::DtMultiplier:        return zh ? "时间步倍率" : "dt Multiplier";
    case Key::ViscAlpha:           return zh ? "人工粘性 Alpha" : "Viscosity Alpha";

    case Key::TelemetryTitle:      return zh ? "物理守恒量与分布遥测" : "Physics Telemetry & Conservation";
    case Key::StatIdle:            return zh ? "待机" : "Idle";
    case Key::ChartMomentum:       return zh ? "总动量" : "Momentum";
    case Key::ChartAngMomentum:    return zh ? "总角动量" : "Angular Momentum";
    case Key::ChartKinetic:        return zh ? "总动能" : "Kinetic Energy";
    case Key::ChartThermal:        return zh ? "总内能" : "Thermal Energy";
    case Key::HistRadius:          return zh ? "径向分布 (0..4 R_ref)" : "Radial Distribution (0..4 R_ref)";
    case Key::HistSpeed:           return zh ? "速度分布 (0..2.5 V_ref)" : "Speed Distribution (0..2.5 V_ref)";

    case Key::OpticsTitle:         return zh ? "光学渲染与相机" : "Optics & Camera";
    case Key::SecSurface:          return zh ? "曲面与着色" : "Surface & Shading";
    case Key::Shading:             return zh ? "着色模式" : "Shading";
    case Key::ModeRealistic:       return zh ? "2K 跟随贴图真实表面" : "2K Advected Surface";
    case Key::ModeTemp:            return zh ? "温度黑体辐射" : "Temperature (Blackbody)";
    case Key::ModeVelocity:        return zh ? "速度场分布" : "Velocity Field";
    case Key::ModeDensity:         return zh ? "对数密度场" : "Log Density";
    case Key::ModeMaterial:        return zh ? "材质分类" : "Material ID";
    case Key::SmoothIsosurface:    return zh ? "屏幕空间平滑等值面" : "Smooth Screen-Space Isosurface";
    case Key::BilateralRadius:     return zh ? "双边滤波半径" : "Bilateral Radius";
    case Key::EclipseShadows:      return zh ? "LBVH 实时日食阴影" : "LBVH Solar Eclipse Shadows";
    case Key::ParticleScale:       return zh ? "粒子缩放" : "Particle Scale";
    case Key::Exposure:            return zh ? "曝光增益" : "Exposure";
    case Key::MilkyWayBright:      return zh ? "银河背景亮度" : "Milky Way Brightness";
    case Key::AdditiveMode:        return zh ? "加法发光气体模式" : "Additive Luminous Mode";
    case Key::MilkyWayBackdrop:    return zh ? "显示 NASA 银河背景" : "Milky Way Backdrop";
    case Key::ReferenceGrid:       return zh ? "显示参考网格" : "Reference Grid";
    case Key::SecBlackHole:        return zh ? "克尔黑洞 (NPGS RK4)" : "Kerr Black Hole (NPGS RK4)";
    case Key::KerrSpinLabel:       return zh ? "黑洞自旋 a*" : "Kerr Spin a*";
    case Key::KerrQualityLabel:    return zh ? "RK4 测地线精度" : "RK4 Quality";
    case Key::KerrBeamingLabel:    return zh ? "相对论多普勒聚束" : "Relativistic Beaming";
    case Key::VSyncFifo:           return zh ? "垂直同步 (FIFO)" : "Vertical Sync (FIFO)";
    case Key::LanguageLabel:       return zh ? "界面语言" : "Language";
    case Key::SecCamera:           return zh ? "相机与机位" : "Camera Presets";
    case Key::FovLabel:            return zh ? "垂直视野角" : "FOV";
    case Key::AutoOrbit:           return zh ? "柔和自动环绕" : "Gentle Auto-Orbit";
    case Key::ViewFront:           return zh ? "正面视角" : "Front View";
    case Key::ViewTop:             return zh ? "俯视轨道" : "Top Orbital";
    case Key::ViewClose:           return zh ? "近距特写" : "Close-Up";
    case Key::ControlsHint1:       return zh ? "H: 隐藏界面 | Esc: 关闭面板 | Space: 运行/暂停" : "H: Hide HUD | Esc: Close Drawer | Space: Run/Pause";
    case Key::ControlsHint2:       return zh ? "右键拖动: 环绕 | 左键: 环顾 | WASD/QE: 飞行 | 滚轮: 缩放" : "RMB: Orbit | LMB: Look | WASD/QE: Fly | Wheel: Zoom";
    }
    return "";
}

const char* tr_preset(DemoPreset preset) {
    switch (preset) {
    case DemoPreset::EarthMercuryImpact: return tr(Key::PresetEarthMercury);
    case DemoPreset::TheiaMoonImpact:    return tr(Key::PresetTheiaMoon);
    case DemoPreset::TheiaTillotson:     return tr(Key::PresetTheiaTillotson);
    case DemoPreset::AccretionDisk:      return tr(Key::PresetAccretionDisk);
    case DemoPreset::GalaxyMerger:       return tr(Key::PresetGalaxyMerger);
    case DemoPreset::BetaLyrae:          return tr(Key::PresetBetaLyrae);
    case DemoPreset::EmptySandbox:       return tr(Key::PresetEmptySandbox);
    default: return tr(Key::PresetEarthMercury);
    }
}

const char* tr_body_name(const std::string& name) {
    if (g_lang != Language::ZhCN) return name.c_str();
    if (name == "Earth") return "地球";
    if (name == "Proto-Earth") return "原始地球";
    if (name == "Mercury") return "水星";
    if (name == "Mars") return "火星";
    if (name == "Theia") return "忒伊亚";
    if (name == "Moon") return "月球";
    if (name == "Jovian Giant") return "气态巨行星";
    if (name == "Gold Nugget") return "黄金行星块";
    if (name == "Donut Planet") return "甜甜圈行星";
    if (name == "Cube Earth") return "立方体地球";
    if (name == "Accretion Disk") return "黑洞吸积盘";
    if (name == "Kerr Black Hole") return "克尔黑洞";
    if (name == "Galaxy A") return "星系 A";
    if (name == "Galaxy B") return "星系 B";
    if (name == "Beta Lyr Donor") return "渐台二供质星 (B6-8 II)";
    if (name == "Beta Lyr Gainer" || name == "Beta Lyr Accretor") return "渐台二吸积星与盘 (B0.5 V)";
    return name.c_str();
}

} // namespace caelosph::i18n
