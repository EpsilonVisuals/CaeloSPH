#pragma once
#include "caelosph/initial_conditions.hpp"
#include "caelosph/material.hpp"

namespace caelosph::i18n {

enum class Language : int {
    En   = 0,
    ZhCN = 1,
};

void init_system_language();
Language language();
void set_language(Language lang);
void toggle_language();

enum class Key {
    // Brand & Common
    AboutTitle,
    AboutSubtitle,
    AboutPoweredBy,
    AboutLicense,
    AboutGpu,
    AboutStarMap,
    AboutPlanets,
    AboutBlackHole,
    AboutFonts,
    AboutTooltip,
    Close,
    HudHiddenHint,

    // Presets
    PresetEarthMercury,
    PresetTheiaMoon,
    PresetTheiaTillotson,
    PresetAccretionDisk,
    PresetGalaxyMerger,
    PresetBetaLyrae,
    PresetEmptySandbox,

    // Command Dock
    Run,
    Pause,
    RunPauseTip,
    Step,
    Reset,
    SubstepsTip,
    DrawerCatalog,
    DrawerBodies,
    DrawerTelemetry,
    DrawerOptics,

    // Observatory Readout
    DifferentiatedShort,
    MonolithicShort,
    EquilibriumReady,
    SolverSph,
    SolverNBody,

    // Catalog Drawer
    CatalogTitle,
    CatalogPlaceInView,
    CatalogSnapGrid,
    CatalogSpawnBtn,
    CatalogVelMode,
    CatalogVelManual,
    CatalogVelZero,
    CatalogVelOrbit,
    CatalogHintPlace,
    CatalogDragVelHint,
    BodyEarth,
    BodyEarthSub,
    BodyMercury,
    BodyMercurySub,
    BodyMars,
    BodyMarsSub,
    BodyMoon,
    BodyMoonSub,
    BodyJovian,
    BodyJovianSub,
    CatalogExoticLabel,
    BodyGoldNugget,
    BodyGoldNuggetSub,
    BodyDonutPlanet,
    BodyDonutPlanetSub,
    BodyCubeEarth,
    BodyCubeEarthSub,

    // Bodies & Solver Drawer
    BodiesTitle,
    SecStructure,
    RadiusRe,
    MassMe,
    Differentiated,
    CoreFraction,
    Material,
    MatSilicate,
    MatIron,
    MatIce,
    MatIdealGas,
    MatGold,
    PositionRe,
    VelocityKms,
    Particles,
    FocusBody,
    DuplicateBody,
    RemoveBody,
    ClearScene,
    EmptySceneTitle,
    EmptySceneHint,
    OpenCatalogBtn,
    SecSolver,
    PresetTotal,
    SphHydro,
    PreRelaxPlanets,
    RelaxSteps,
    ReEquilibrateNow,
    BhTheta,
    CflFactor,
    DtMultiplier,
    ViscAlpha,

    // Telemetry Drawer
    TelemetryTitle,
    StatIdle,
    ChartMomentum,
    ChartAngMomentum,
    ChartKinetic,
    ChartThermal,
    HistRadius,
    HistSpeed,

    // Optics Drawer
    OpticsTitle,
    SecSurface,
    Shading,
    ModeRealistic,
    ModeTemp,
    ModeVelocity,
    ModeDensity,
    ModeMaterial,
    SmoothIsosurface,
    BilateralRadius,
    EclipseShadows,
    ParticleScale,
    Exposure,
    MilkyWayBright,
    AdditiveMode,
    MilkyWayBackdrop,
    ReferenceGrid,
    SecBlackHole,
    KerrSpinLabel,
    KerrQualityLabel,
    KerrBeamingLabel,
    VSyncFifo,
    LanguageLabel,
    SecCamera,
    FovLabel,
    AutoOrbit,
    ViewFront,
    ViewTop,
    ViewClose,
    ControlsHint1,
    ControlsHint2,
};

const char* tr(Key key);
const char* tr_preset(DemoPreset preset);
const char* tr_body_name(const std::string& name);

} // namespace caelosph::i18n
