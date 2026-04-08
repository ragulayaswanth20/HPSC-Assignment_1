#include "dem_solver.h"
#include <fstream>
#include <cmath>
#include <random>
#include <chrono>
#include <omp.h>

void DEMSolver::initialize_particles(int N) {
    particles.clear();
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> distX(params.R * 1.01, params.Lx - params.R * 1.01);
    std::uniform_real_distribution<double> distY(params.R * 1.01, params.Ly - params.R * 1.01);
    std::uniform_real_distribution<double> distZ(params.R * 1.01, params.Lz - params.R * 1.01);

    int attempts = 0;
    while (particles.size() < N && attempts < 1000000) {
        attempts++;
        Particle p;
        p.r = {distX(gen), distY(gen), distZ(gen)};
        p.v = {0, 0, 0};
        p.f = {0, 0, 0};
        p.mass = params.mass;
        p.radius = params.R;
        
        bool overlap = false;
        for (const auto& other : particles) {
            double dx = p.r[0] - other.r[0];
            double dy = p.r[1] - other.r[1];
            double dz = p.r[2] - other.r[2];
            double dist2 = dx*dx + dy*dy + dz*dz;
            if (dist2 < 4.0 * params.R * params.R) {
                overlap = true;
                break;
            }
        }
        if (!overlap) {
            particles.push_back(p);
            attempts = 0;
        }
    }
}

void DEMSolver::zero_forces() {
    int N = (int)particles.size();
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        particles[i].f[0] = 0.0;
        particles[i].f[1] = 0.0;
        particles[i].f[2] = 0.0;
    }
}

void DEMSolver::add_gravity() {
    int N = (int)particles.size();
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        particles[i].f[2] -= particles[i].mass * params.g;
    }
}

void DEMSolver::compute_particle_contacts() {
    auto start = std::chrono::high_resolution_clock::now();
    int N = (int)particles.size();
    
    #pragma omp parallel
    {
        std::vector<std::array<double, 3>> f_loc(N, {0.0, 0.0, 0.0});
        
        #pragma omp for schedule(dynamic, 10)
        for (int i = 0; i < N - 1; ++i) {
            for (int j = i + 1; j < N; ++j) {
                double rx = particles[j].r[0] - particles[i].r[0];
                double ry = particles[j].r[1] - particles[i].r[1];
                double rz = particles[j].r[2] - particles[i].r[2];
                
                double dij = std::sqrt(rx*rx + ry*ry + rz*rz);
                double delta = particles[i].radius + particles[j].radius - dij;
                
                if (delta > 0) {
                    double nx = rx / dij;
                    double ny = ry / dij;
                    double nz = rz / dij;
                    
                    double vx = particles[j].v[0] - particles[i].v[0];
                    double vy = particles[j].v[1] - particles[i].v[1];
                    double vz = particles[j].v[2] - particles[i].v[2];
                    double vn = vx*nx + vy*ny + vz*nz;
                    
                    double Fn = params.kn * delta - params.gamma_n * vn;
                    if (Fn < 0.0) Fn = 0.0;
                    
                    double fx = Fn * nx;
                    double fy = Fn * ny;
                    double fz = Fn * nz;
                    
                    f_loc[i][0] += fx;
                    f_loc[i][1] += fy;
                    f_loc[i][2] += fz;
                    
                    f_loc[j][0] -= fx;
                    f_loc[j][1] -= fy;
                    f_loc[j][2] -= fz;
                }
            }
        }
        
        #pragma omp critical
        {
            for (int i = 0; i < N; ++i) {
                particles[i].f[0] += f_loc[i][0];
                particles[i].f[1] += f_loc[i][1];
                particles[i].f[2] += f_loc[i][2];
            }
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    time_particle_contacts += std::chrono::duration<double>(end - start).count();
}

void DEMSolver::compute_wall_contacts() {
    auto start = std::chrono::high_resolution_clock::now();
    int N = (int)particles.size();
    
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        auto& p = particles[i];
        
        double delta = p.radius - p.r[0];
        if (delta > 0) {
            double vn = p.v[0];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[0] += Fn;
        }
        
        delta = p.r[0] + p.radius - params.Lx;
        if (delta > 0) {
            double vn = -p.v[0];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[0] -= Fn;
        }

        delta = p.radius - p.r[1];
        if (delta > 0) {
            double vn = p.v[1];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[1] += Fn;
        }
        
        delta = p.r[1] + p.radius - params.Ly;
        if (delta > 0) {
            double vn = -p.v[1];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[1] -= Fn;
        }

        delta = p.radius - p.r[2];
        if (delta > 0) {
            double vn = p.v[2];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[2] += Fn;
        }
        
        delta = p.r[2] + p.radius - params.Lz;
        if (delta > 0) {
            double vn = -p.v[2];
            double Fn = params.kn * delta - params.gamma_n * vn;
            if (Fn > 0) p.f[2] -= Fn;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    time_wall_contacts += std::chrono::duration<double>(end - start).count();
}

void DEMSolver::integrate_particles() {
    auto start = std::chrono::high_resolution_clock::now();
    int N = (int)particles.size();
    
    #pragma omp parallel for
    for (int i = 0; i < N; ++i) {
        auto& p = particles[i];
        p.v[0] += (p.f[0] / p.mass) * params.dt;
        p.v[1] += (p.f[1] / p.mass) * params.dt;
        p.v[2] += (p.f[2] / p.mass) * params.dt;
        
        p.r[0] += p.v[0] * params.dt;
        p.r[1] += p.v[1] * params.dt;
        p.r[2] += p.v[2] * params.dt;
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    time_integration += std::chrono::duration<double>(end - start).count();
}

double DEMSolver::compute_kinetic_energy() {
    double ke = 0.0;
    int N = (int)particles.size();
    #pragma omp parallel for reduction(+:ke)
    for (int i = 0; i < N; ++i) {
        ke += 0.5 * particles[i].mass * (particles[i].v[0]*particles[i].v[0] + 
                                         particles[i].v[1]*particles[i].v[1] + 
                                         particles[i].v[2]*particles[i].v[2]);
    }
    return ke;
}

void DEMSolver::write_output(const std::string& filename) {
    auto start = std::chrono::high_resolution_clock::now();
    
    std::ofstream out(filename);
    out << "x,y,z,vx,vy,vz\n";
    for(const auto& p: particles) {
        out << p.r[0] << "," << p.r[1] << "," << p.r[2] << "," 
            << p.v[0] << "," << p.v[1] << "," << p.v[2] << "\n";
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    time_output += std::chrono::duration<double>(end - start).count();
}
