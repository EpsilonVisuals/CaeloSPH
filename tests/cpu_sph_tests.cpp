#include "caelosph/cpu_sph_solver.hpp"
#include "caelosph/cpu_reference.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace caelosph;

static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static ParticleCloud sample(unsigned n){
    ParticleCloud c;c.units=UnitScale::from_length_mass(kEarthRadius_m,kEarthMass_kg);c.reserve(n);
    for(unsigned i=0;i<n;++i){
        double x=.12*(i%6)-.3,y=.12*((i/6)%6)-.3,z=.12*(i/36)-.3;
        c.pos_mass.push_back({float(x),float(y),float(z),1.0f/n});
        c.vel_h.push_back({float(-.04*x),float(-.04*y),float(-.04*z),float(.13+.014*(i%4))});
        c.thermo.push_back({0,.02f+float(i%2)*.001f,0,0});
        c.mat_flags.push_back({3,0,2,i});c.visual.push_back({});
    }return c;
}
int main(){
    try{
        auto c=sample(216);
        CpuSphOptions opts;opts.theta=0;opts.sph=false;opts.adaptive_h=false;opts.threads=1;
        CpuSphSolver exact(c,opts);auto reference=compute_exact_gravity_cpu(c,opts.softening_scale);
        for(unsigned i=0;i<c.count();++i)require((reference[i]-exact.particles()[i].acceleration).length()<1e-11,"exact gravity");
        opts.theta=.35;CpuSphSolver approximate(c,opts);double error=0,scale=0;
        for(unsigned i=0;i<c.count();++i){error+=(reference[i]-approximate.particles()[i].acceleration).length_sq();scale+=reference[i].length_sq();}
        require(std::sqrt(error/scale)<.03,"BH gravity error");
        opts.sph=true;opts.gravity=false;opts.theta=0;
        CpuSphSolver sph(c,opts);
        Vec3 force{};double power=0;
        const auto& p=sph.particles();
        for(std::size_t i=0;i<p.size();++i){
            double density=0;unsigned neighbors=0;
            for(const auto& q:p){double r=(p[i].position-q.position).length()/p[i].h;if(r<2){auto t=1-.5*r;
                density+=q.mass*21/(16*kPi*p[i].h*p[i].h*p[i].h)*t*t*t*t*(2*r+1);++neighbors;}}
            require(std::abs(p[i].density-density)<1e-12,"tree density vs direct kernel sum");
            require(p[i].neighbors==neighbors,"neighbor counts");
            force+=p[i].acceleration*p[i].mass;
            power+=p[i].mass*(p[i].velocity.dot(p[i].acceleration)+p[i].dudt);
        }
        require(force.length()<1e-11,"SPH pair momentum");
        require(std::abs(power)<1e-11,"SPH pressure/viscosity/conduction power balance");
        auto s0=sph.stats();for(int i=0;i<10;++i)sph.step(.0001);auto s1=sph.stats();
        require((s1.momentum-s0.momentum).length()<1e-10,"integrated momentum");
        require(std::abs(s1.total_energy()-s0.total_energy())/std::abs(s0.total_energy())<.0001,"short-step energy");
        opts.gravity=true;opts.theta=.55;opts.adaptive_h=true;
        auto larger=sample(432);CpuSphSolver one(larger,opts);
        opts.threads=4;CpuSphSolver four(larger,opts);
        for(int i=0;i<3;++i){one.step(.0001);four.step(.0001);}
        for(std::size_t i=0;i<larger.count();++i){
            const auto& a=one.particles()[i];const auto& b=four.particles()[i];
            require((a.position-b.position).length()==0&&a.density==b.density,"thread reproducibility");
            require(std::isfinite(a.density)&&a.density>0&&a.h>0,"adaptive h finite");
        }
        require(one.snapshot().mat_flags[42].particle_id==42,"snapshot IDs");
        const auto time_before = one.stats().time_s;
        opts.sph=false; opts.gravity=false; one.set_options(opts);
        require(one.particles()[42].acceleration.length()==0,"live disable forces");
        one.step(.0001);
        opts.sph=true; opts.gravity=true; one.set_options(opts);
        require(one.particles()[42].acceleration.length()>0,"live restore forces");
        require(one.stats().time_s>time_before,"live changes preserve simulation time");
        require(one.snapshot().mat_flags[42].particle_id==42,"live changes preserve IDs");
        std::cout<<"CPU SPH tests passed (exact gravity, BH, neighbor density, momentum, energy, threads).\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
