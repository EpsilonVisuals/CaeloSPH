#include "caelosph/cpu_sph_solver.hpp"
#include "caelosph/initial_conditions.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

using namespace caelosph;

int main(int argc, char** argv) {
    try {
        unsigned n=4096,steps=20,threads=0;
        int preset=0; double dt=0,theta=-1;
        bool exact=false,fixed_h=false;
        std::string csv;
        for(int i=1;i<argc;++i){
            const std::string arg=argv[i];
            auto value=[&](){if(i+1>=argc)throw std::invalid_argument("Missing value: "+arg);return std::string(argv[++i]);};
            auto integer=[&](){auto s=value();std::size_t end=0;auto v=std::stoll(s,&end);if(end!=s.size()||v<0||v>std::numeric_limits<unsigned>::max())throw std::invalid_argument("Invalid value: "+arg);return static_cast<unsigned>(v);};
            if(arg=="--particles")n=integer();
            else if(arg=="--steps")steps=integer();
            else if(arg=="--threads")threads=integer();
            else if(arg=="--preset"){auto v=integer();if(v>5)throw std::invalid_argument("Invalid preset");preset=static_cast<int>(v);}
            else if(arg=="--theta")theta=std::stod(value());
            else if(arg=="--dt-sim")dt=std::stod(value());
            else if(arg=="--exact")exact=true;
            else if(arg=="--fixed-h")fixed_h=true;
            else if(arg=="--csv")csv=value();
            else if(arg=="--help"){
                std::cout<<"CaeloSPH CPU solver\n"
                    <<"--preset 0 Earth-Mercury | 1 Theia Hull | 2 Theia Tillotson | 3 disk | 4 galaxies | 5 Beta Lyrae\n"
                    <<"--particles N --steps N --threads N (0=auto) --theta B --exact\n"
                    <<"--fixed-h --dt-sim X (0=adaptive) --csv FILE (final state)\n";return 0;
            }else throw std::invalid_argument("Unknown option: "+arg);
        }
        if(n<2||n>500000||threads>256||!std::isfinite(dt)||dt<0||!std::isfinite(theta)||theta< -1)
            throw std::invalid_argument("Invalid options");
        auto setup=make_preset_setup(static_cast<DemoPreset>(preset),n);
        auto cloud=build_particle_cloud(setup,42);
        if(cloud.count()!=n)std::cerr<<"Requested "<<n<<" particles; scene initializer generated "<<cloud.count()<<".\n";
        auto opts=CpuSphOptions::from_scene(setup);
        opts.threads=threads;opts.adaptive_h=!fixed_h;
        if(theta>=0)opts.theta=theta;
        if(exact)opts.theta=0;
        const auto start=std::chrono::steady_clock::now();
        CpuSphSolver solver(cloud,opts);
        const auto pre=solver.stats();
        const auto run_start=std::chrono::steady_clock::now();
        for(unsigned i=0;i<steps;++i)solver.step(dt);
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-run_start).count();
        const auto init=std::chrono::duration<double>(run_start-start).count();
        const auto st=solver.stats();
        std::cout<<std::setprecision(12)
            <<"particles="<<solver.particles().size()<<" steps="<<steps<<" init_s="<<init
            <<" wall_s="<<elapsed<<" steps_per_s="<<(elapsed>0?steps/elapsed:0)
            <<" sim_time_s="<<st.time_s<<" next_dt_s="<<st.next_dt_s<<" mean_neighbors="<<st.mean_neighbors
            <<" energy_relative_change="<<(st.total_energy()-pre.total_energy())/std::max(1e-30,std::abs(pre.total_energy()))
            <<" momentum_change="<<(st.momentum-pre.momentum).length()
            <<" angular_momentum_change="<<(st.angular_momentum-pre.angular_momentum).length()<<"\n";
        if(!csv.empty()){
            std::ofstream out(csv);
            if(!out)throw std::runtime_error("Cannot open output CSV");
            const auto& u=solver.units();
            out<<"id,body,material,flags,x_m,y_m,z_m,vx_m_s,vy_m_s,vz_m_s,mass_kg,h_m,rho_kg_m3,u_J_kg,P_Pa,T_K,ax_m_s2,ay_m_s2,az_m_s2,dudt_J_kg_s,neighbors\n";
            out<<std::setprecision(17);
            const double as=u.velocity_m_s/u.time_s,du=u.energy_j_kg/u.time_s;
            for(const auto& p:solver.particles()){
                auto x=p.position*u.length_m,v=p.velocity*u.velocity_m_s,a=p.acceleration*as;
                out<<p.metadata.particle_id<<','<<p.metadata.body_id<<','<<p.metadata.material_id<<','<<p.metadata.flags<<','
                   <<x.x<<','<<x.y<<','<<x.z<<','<<v.x<<','<<v.y<<','<<v.z<<','<<p.mass*u.mass_kg<<','<<p.h*u.length_m<<','
                   <<p.density*u.density_kg_m3<<','<<p.internal_energy*u.energy_j_kg<<','<<p.pressure*u.pressure_pa<<','<<p.temperature<<','
                   <<a.x<<','<<a.y<<','<<a.z<<','<<p.dudt*du<<','<<p.neighbors<<'\n';
            }
            if(!out)throw std::runtime_error("CSV write failed");
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"CPU solver: "<<e.what()<<'\n';return 1;}
}
