#include "caelosph/cpu_sph_solver.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace caelosph {
namespace {
double coord(Vec3 p, int axis) { return axis == 0 ? p.x : axis == 1 ? p.y : p.z; }
bool finite(Vec3 p) { return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z); }
bool hydrodynamic(const CpuSphParticle& p) { return (p.metadata.flags & 8u) == 0; }

template<class F> void parallel_for(std::size_t n, unsigned threads, F f) {
    unsigned count = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    count = static_cast<unsigned>(std::min<std::size_t>(count, std::max<std::size_t>(1, n / 128)));
    if (count == 1) { for (std::size_t i = 0; i < n; ++i) f(i); return; }
    std::vector<std::jthread> workers;
    workers.reserve(count - 1);
    for (unsigned t = 0; t < count; ++t) {
        auto work = [&, t] {
            for (std::size_t i = n * t / count; i < n * (t + 1) / count; ++i) f(i);
        };
        if (t + 1 == count) work();
        else workers.emplace_back(work);
    }
}

double w(double r, double h) {
    const double q = r / h;
    if (q >= 2.0) return 0.0;
    const double t = 1.0 - 0.5 * q;
    return (21.0 / (16.0 * kPi * h*h*h)) * t*t*t*t * (2*q + 1);
}
double grad_over_r(double r, double h) {
    const double q = r / h;
    if (q >= 2.0) return 0.0;
    const double t = 1.0 - 0.5 * q;
    return -5.0 * (21.0 / (16.0 * kPi * h*h*h)) * t*t*t / (h*h);
}

struct Node {
    Vec3 lo{}, hi{}, com{};
    double mass{}, max_h{};
    std::size_t begin{}, end{}, left{}, right{};
    bool leaf() const { return left == 0; }
};
class Tree {
public:
    explicit Tree(const std::vector<CpuSphParticle>& p) : p_(p), order_(p.size()) {
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        nodes_.reserve(p.size() * 2);
        if (!p.empty()) make(0, p.size());
    }
    void refresh_h() { if (!nodes_.empty()) refresh(0); }
    template<class F> void neighbors(Vec3 pi, double hi, bool symmetric, F f) const {
        if (!nodes_.empty()) query(0, pi, hi, symmetric, f);
    }
    void gravity(std::size_t i, double theta, double soft, Vec3& a, double& phi) const {
        if (!nodes_.empty()) grav(0, i, theta*theta, soft, a, phi);
    }
private:
    std::size_t make(std::size_t begin, std::size_t end) {
        Node node{};
        node.begin = begin; node.end = end;
        node.lo = node.hi = p_[order_[begin]].position;
        for (auto k=begin; k<end; ++k) {
            const auto& p=p_[order_[k]];
            node.lo={std::min(node.lo.x,p.position.x),std::min(node.lo.y,p.position.y),std::min(node.lo.z,p.position.z)};
            node.hi={std::max(node.hi.x,p.position.x),std::max(node.hi.y,p.position.y),std::max(node.hi.z,p.position.z)};
            node.mass+=p.mass; node.com+=p.position*p.mass; node.max_h=std::max(node.max_h,p.h);
        }
        if (node.mass>0) node.com=node.com/node.mass;
        const std::size_t idx=nodes_.size();
        nodes_.push_back(node);
        if (end-begin>16) {
            const auto d=node.hi-node.lo;
            const int axis=d.x>=d.y && d.x>=d.z ? 0 : d.y>=d.z ? 1 : 2;
            const auto mid=begin+(end-begin)/2;
            std::nth_element(order_.begin()+begin, order_.begin()+mid, order_.begin()+end,
                [&](std::size_t a,std::size_t b) {
                    const double xa=coord(p_[a].position,axis), xb=coord(p_[b].position,axis);
                    return xa<xb || (xa==xb && a<b);
                });
            const auto l=make(begin,mid), r=make(mid,end);
            nodes_[idx].left=l; nodes_[idx].right=r;
        }
        return idx;
    }
    double refresh(std::size_t i) {
        auto& n=nodes_[i];
        n.max_h=0;
        if (n.leaf()) for (auto k=n.begin;k<n.end;++k) n.max_h=std::max(n.max_h,p_[order_[k]].h);
        else n.max_h=std::max(refresh(n.left),refresh(n.right));
        return n.max_h;
    }
    static double distance_sq(const Node& n,Vec3 p) {
        return (p-Vec3{std::clamp(p.x,n.lo.x,n.hi.x),std::clamp(p.y,n.lo.y,n.hi.y),std::clamp(p.z,n.lo.z,n.hi.z)}).length_sq();
    }
    template<class F> void query(std::size_t idx, Vec3 pi, double hi, bool sym, F& f) const {
        const auto& n=nodes_[idx];
        const double cut=2*(sym?std::max(hi,n.max_h):hi);
        if(distance_sq(n,pi)>cut*cut)return;
        if(n.leaf()) { for(auto k=n.begin;k<n.end;++k)f(order_[k]); }
        else { query(n.left,pi,hi,sym,f); query(n.right,pi,hi,sym,f); }
    }
    void grav(std::size_t idx,std::size_t i,double theta2,double soft,Vec3& a,double& phi)const {
        const auto& n=nodes_[idx]; const auto& p=p_[i];
        if(n.mass==0)return;
        const auto d=n.com-p.position, span=n.hi-n.lo;
        const double side=std::max({span.x,span.y,span.z});
        auto add=[&](Vec3 r,double mass,double h){
            double eps=std::max(1e-4,soft*std::max(p.h,h));
            double inv=1/std::sqrt(r.length_sq()+eps*eps);
            a+=r*(mass*inv*inv*inv); phi-=mass*inv;
        };
        // Never accept a monopole in a node whose bounds contain the target.
        if(theta2>0 && distance_sq(n,p.position)>0 && d.length_sq()>1e-10 &&
           side*side<theta2*d.length_sq()) { add(d,n.mass,n.max_h); return; }
        if(n.leaf()) {
            for(auto k=n.begin;k<n.end;++k) {
                auto j=order_[k];if(j!=i)add(p_[j].position-p.position,p_[j].mass,p_[j].h);
            }
        } else { grav(n.left,i,theta2,soft,a,phi); grav(n.right,i,theta2,soft,a,phi); }
    }
    const std::vector<CpuSphParticle>& p_;
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
};
} // namespace

CpuSphOptions CpuSphOptions::from_scene(const SceneSetup& scene){
    CpuSphOptions o;
    o.theta=scene.bh_theta; o.softening_scale=scene.softening_scale; o.cfl=scene.cfl_factor;
    o.alpha_visc=scene.alpha_visc; o.beta_visc=scene.beta_visc; o.sph=scene.enable_sph;
    return o;
}
CpuSphSolver::CpuSphSolver(const ParticleCloud& c,CpuSphOptions o)
    :visual_(c.visual),units_(c.units),opts_(o),suggested_camera_distance_(c.suggested_camera_distance) {
    if(!c.count() || c.vel_h.size()!=c.count() || c.thermo.size()!=c.count() ||
       c.mat_flags.size()!=c.count() || c.visual.size()!=c.count())
        throw std::invalid_argument("Invalid CPU particle cloud");
    if(!std::isfinite(o.theta)||o.theta<0||!std::isfinite(o.cfl)||o.cfl<=0||
       !std::isfinite(o.softening_scale)||o.softening_scale<0||
       !std::isfinite(o.alpha_visc)||o.alpha_visc<0||!std::isfinite(o.beta_visc)||o.beta_visc<0)
        throw std::invalid_argument("Invalid CPU options");
    if(!(units_.length_m>0 && units_.mass_kg>0 && units_.time_s>0 && units_.velocity_m_s>0 &&
         units_.density_kg_m3>0 && units_.energy_j_kg>0 && units_.pressure_pa>0))
        throw std::invalid_argument("Invalid unit scale");
    double min_h=std::numeric_limits<double>::infinity(),max_h=0;
    particles_.reserve(c.count());
    for(std::size_t i=0;i<c.count();++i){
        auto a=c.pos_mass[i];auto b=c.vel_h[i];auto t=c.thermo[i];
        CpuSphParticle p{};
        p.position={a.x,a.y,a.z};p.velocity={b.vx,b.vy,b.vz};p.mass=a.mass;p.h=b.h;
        p.density=t.density;p.internal_energy=t.internal_energy;p.temperature=t.temperature;p.pressure=t.pressure;p.metadata=c.mat_flags[i];
        if(!finite(p.position)||!finite(p.velocity)||!(p.mass>0)||!std::isfinite(p.mass)||
           !(p.h>0)||!std::isfinite(p.h)||!std::isfinite(p.internal_energy)||p.internal_energy<0)
            throw std::invalid_argument("Invalid CPU particle state");
        min_h=std::min(min_h,p.h);max_h=std::max(max_h,p.h);particles_.push_back(p);
    }
    h_min_=std::max(1e-3,min_h*0.35);h_max_=std::max(h_min_*4,max_h*4);
    forces(true);update_dt();
}
void CpuSphSolver::update_eos(CpuSphParticle& p){
    auto eos=evaluate_eos_si(static_cast<MaterialId>(p.metadata.material_id),
        std::max(1e-4,p.density*units_.density_kg_m3),p.internal_energy*units_.energy_j_kg);
    p.pressure=eos.pressure/units_.pressure_pa;
    p.temperature=std::max(50.0,eos.temperature);
    p.sound_speed=eos.sound_speed/units_.velocity_m_s;
}

void CpuSphSolver::forces(bool adjust_h){
    Tree tree(particles_);
    const auto n=particles_.size();
    // Density phase: only write to the target particle; neighbors' positions, masses, and velocities are immutable.
    if(opts_.sph) parallel_for(n,opts_.threads,[&](std::size_t i){
        auto& p=particles_[i];
        if(!hydrodynamic(p)){p.sound_speed=.05;p.balsara=0;p.neighbors=0;p.pressure=-1;return;}
        if(opts_.adaptive_h)p.h=std::clamp(p.h,h_min_,h_max_);
        double rho=0,div=0;Vec3 curl{};unsigned count=0;
        auto sum=[&](){
            rho=p.mass*w(0,p.h);div=0;curl={};count=1;
            tree.neighbors(p.position,p.h,false,[&](std::size_t j){
                if(j==i||!hydrodynamic(particles_[j]))return;
                const auto& q=particles_[j];auto rij=p.position-q.position;
                const double r2=rij.length_sq();
                if(r2>=4*p.h*p.h)return;
                double r=std::sqrt(r2);rho+=q.mass*w(r,p.h);++count;
                auto grad=rij*grad_over_r(r,p.h),vji=q.velocity-p.velocity;
                div+=q.mass*vji.dot(grad);curl+=vji.cross(grad)*q.mass;
            });
        };
        sum();
        if(adjust_h&&opts_.adaptive_h){
            double h=std::clamp(p.h*std::clamp(std::cbrt(40.0/std::max(4u,count)),.80,1.14),h_min_,h_max_);
            // Recompute at the final h, unlike a conditional GPU subgroup early-out.
            if(h!=p.h){p.h=h;sum();}
        }
        p.density=std::max(rho,1e-6);p.neighbors=count;
        update_eos(p);
        const double abs_div=std::abs(div)/p.density,abs_curl=curl.length()/p.density;
        p.balsara=abs_div/std::max(abs_div+abs_curl+1e-4*p.sound_speed/std::max(p.h,1e-5),1e-7);
    });
    tree.refresh_h();
    // Separate phase; all EOS values and smoothing lengths are now immutable.
    parallel_for(n,opts_.threads,[&](std::size_t i){
        auto& p=particles_[i]; Vec3 a{};double phi=0,dudt=0;
        if(opts_.gravity)tree.gravity(i,opts_.theta,opts_.softening_scale,a,phi);
        if(opts_.sph&&hydrodynamic(p)) {
            const double rho_p=std::max(p.density,1e-6);
            const double pr=p.pressure/(rho_p*rho_p);
            tree.neighbors(p.position,p.h,true,[&](std::size_t j){
                if(j==i||!hydrodynamic(particles_[j]))return;
                const auto& q=particles_[j]; const auto r=p.position-q.position,v=p.velocity-q.velocity;
                const double r2=r.length_sq(),cut=2*std::max(p.h,q.h);
                if(r2<=1e-12||r2>=cut*cut)return;
                const double dist=std::sqrt(r2),gw=.5*(grad_over_r(dist,p.h)+grad_over_r(dist,q.h));
                const auto grad=r*gw; const double rho_q=std::max(q.density,1e-6),rho_bar=.5*(rho_p+rho_q);
                double visc=0;double vr=v.dot(r);
                if(vr<0){
                    const double hbar=.5*(p.h+q.h), csbar=.5*(p.sound_speed+q.sound_speed);
                    const double mu=hbar*vr/(r2+.01*hbar*hbar);
                    visc=.5*(p.balsara+q.balsara)*(-opts_.alpha_visc*csbar*mu+opts_.beta_visc*mu*mu)/rho_bar;
                }
                const double factor=pr+q.pressure/(rho_q*rho_q)+visc;
                a-=grad*(q.mass*factor);dudt+=.5*q.mass*factor*v.dot(grad);
                if(opts_.conduction){
                    const double signal=std::sqrt(std::abs(p.pressure-q.pressure)/rho_bar);
                    dudt+=q.mass*.01*signal*(p.internal_energy-q.internal_energy)/rho_bar*gw*dist;
                }
            });
        }
        p.acceleration=a;p.potential=phi;p.dudt=dudt;
    });
}
void CpuSphSolver::update_dt(){
    double dt=0.08;
    for(const auto& p:particles_){
        const double cs=std::max(p.sound_speed,.05);
        if(opts_.sph&&hydrodynamic(p))dt=std::min(dt,opts_.cfl*p.h/(cs+.6*opts_.alpha_visc*cs+.25*p.velocity.length()));
        dt=std::min(dt,opts_.cfl*std::sqrt(std::max(p.h,.001)/std::max(p.acceleration.length(),.0001)));
    }
    // Do not impose the GPU's lower timestep floor; that could violate CFL at extreme states.
    if(!(dt>0)||!std::isfinite(dt))throw std::runtime_error("Invalid CPU adaptive timestep");
    next_dt_=next_dt_>0?std::min(dt,1.15*next_dt_):dt;
}
void CpuSphSolver::set_options(CpuSphOptions o) {
    if (!std::isfinite(o.theta) || o.theta < 0 || !std::isfinite(o.cfl) || o.cfl <= 0 ||
        !std::isfinite(o.softening_scale) || o.softening_scale < 0 ||
        !std::isfinite(o.alpha_visc) || o.alpha_visc < 0 ||
        !std::isfinite(o.beta_visc) || o.beta_visc < 0)
        throw std::invalid_argument("Invalid CPU options");
    const bool reevaluate = o.theta != opts_.theta || o.softening_scale != opts_.softening_scale ||
        o.alpha_visc != opts_.alpha_visc || o.beta_visc != opts_.beta_visc ||
        o.gravity != opts_.gravity || o.sph != opts_.sph || o.conduction != opts_.conduction ||
        o.adaptive_h != opts_.adaptive_h;
    const bool cfl_changed = o.cfl != opts_.cfl;
    opts_ = o;
    if (reevaluate) forces(false);
    if (reevaluate || cfl_changed) update_dt();
}
void CpuSphSolver::step(double dt,double damping){
    if(dt==0)dt=next_dt_;
    if(!(dt>0)||!std::isfinite(dt)||!(damping>0&&damping<=1))throw std::invalid_argument("Invalid CPU step");
    const bool hold=damping<1;
    parallel_for(particles_.size(),opts_.threads,[&](std::size_t i){
        auto& p=particles_[i]; p.velocity+=p.acceleration*(.5*dt);p.position+=p.velocity*dt;
        if(!hold&&opts_.sph&&hydrodynamic(p))p.internal_energy=std::max(1e-5,p.internal_energy+.5*dt*p.dudt);
    });
    for(const auto& p:particles_)if(!finite(p.position)||!finite(p.velocity)||!std::isfinite(p.internal_energy)) throw std::runtime_error("Nonfinite CPU drift");
    forces(true);
    parallel_for(particles_.size(),opts_.threads,[&](std::size_t i){
        auto& p=particles_[i];p.velocity=(p.velocity+p.acceleration*(.5*dt))*damping;
        if(!hold&&opts_.sph&&hydrodynamic(p))p.internal_energy=std::max(1e-5,p.internal_energy+.5*dt*p.dudt);
        if(opts_.sph&&hydrodynamic(p))update_eos(p);
    });
    for(const auto& p:particles_)if(!finite(p.velocity)||!finite(p.acceleration)||!std::isfinite(p.internal_energy)||!std::isfinite(p.pressure))throw std::runtime_error("Nonfinite CPU kick");
    time_+=dt;update_dt();
}
CpuSphStats CpuSphSolver::stats()const{
    CpuSphStats s{};s.time_s=time_*units_.time_s;s.next_dt_s=next_dt_*units_.time_s;
    std::size_t hydro_n=0;
    for(const auto& p:particles_){s.mass+=p.mass;s.kinetic+=.5*p.mass*p.velocity.length_sq();
        s.potential+=.5*p.mass*p.potential;s.thermal+=p.mass*p.internal_energy;
        s.momentum+=p.velocity*p.mass;s.angular_momentum+=p.position.cross(p.velocity)*p.mass;
        s.max_speed=std::max(s.max_speed,p.velocity.length());if(opts_.sph&&hydrodynamic(p)){s.mean_neighbors+=p.neighbors;++hydro_n;}}
    if(hydro_n)s.mean_neighbors/=static_cast<double>(hydro_n);
    return s;
}
ParticleCloud CpuSphSolver::snapshot()const{
    ParticleCloud c;c.units=units_;c.suggested_camera_distance=suggested_camera_distance_;c.sph_enabled=opts_.sph;c.reserve(particles_.size());c.visual=visual_;
    for(const auto& p:particles_){
        c.pos_mass.push_back({float(p.position.x),float(p.position.y),float(p.position.z),float(p.mass)});
        c.vel_h.push_back({float(p.velocity.x),float(p.velocity.y),float(p.velocity.z),float(p.h)});
        c.thermo.push_back({float(p.density),float(p.internal_energy),float(p.temperature),float(p.pressure)});
        c.mat_flags.push_back(p.metadata);
    }return c;
}
} // namespace caelosph
