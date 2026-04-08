#pragma once
#include <vector>
#include <array>
#include <string>

struct Particle {
    std::array<double, 3> r; // position
    std::array<double, 3> v; // velocity
    std::array<double, 3> f; // force
    double mass;
    double radius;
};

struct SimulationParameters {
    double kn = 1e5;
    double gamma_n = 50.0;
    double dt = 1e-5;
    double Lx = 1.0, Ly = 1.0, Lz = 1.0;
    double R = 0.02;
    double mass = 0.01;
    double g = 9.81;
};

class DEMSolver {
public:
    std::vector<Particle> particles;
    SimulationParameters params;
    
    // Performance metrics
    double time_particle_contacts = 0;
    double time_wall_contacts = 0;
    double time_integration = 0;
    double time_output = 0;
    
    void initialize_particles(int N);
    void zero_forces();
    void add_gravity();
    void compute_particle_contacts();
    void compute_wall_contacts();
    void integrate_particles();
    double compute_kinetic_energy();
    void write_output(const std::string& filename);
};
