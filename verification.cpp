#include "verification.h"
#include "dem_solver.h"
#include <iostream>
#include <fstream>
#include <cmath>
#include <vector>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include <chrono>
#include "neighbour_search.h"

void test_1_freefall() {
    std::cout << "Running Test 1 - Free Fall...\n";
    
    std::vector<double> dt_values = {1e-3, 1e-4, 1e-5, 1e-6};
    std::ofstream err_out("freefall_error.csv");
    err_out << "dt,L2_error\n";
    
    for (double dt : dt_values) {
        DEMSolver solver;
        solver.params.dt = dt;
        solver.particles.clear();
        Particle p;
        p.r = {0.5, 0.5, 0.5}; // z0=0.5m
        p.v = {0, 0, 0};
        p.f = {0, 0, 0};
        p.mass = solver.params.mass;
        p.radius = solver.params.R;
        solver.particles.push_back(p);
        
        std::ofstream out;
        bool is_target_dt = (std::abs(dt - 1e-5) < 1e-9);
        if (is_target_dt) {
            out.open("freefall_data.csv");
            out << "t,z_num,z_analytical,vz_num,vz_analytical\n";
        }
        
        double t = 0;
        double t_max = 0.2;
        int steps = std::round(t_max / dt);
        
        double L2_error_sq = 0.0;
        int n_samples = 0;
        
        if (is_target_dt) {
            out << 0.0 << "," << solver.particles[0].r[2] << "," << 0.5 << "," 
                << solver.particles[0].v[2] << "," << 0.0 << "\n";
        }
        
        for (int i = 1; i <= steps; ++i) {
            solver.zero_forces();
            solver.add_gravity();
            solver.integrate_particles();
            t += dt;
            
            double z_ana = 0.5 - 0.5 * 9.81 * t * t;
            double vz_ana = -9.81 * t;
            double diff = solver.particles[0].r[2] - z_ana;
            
            L2_error_sq += diff * diff;
            n_samples++;
            
            if (is_target_dt && (i % std::max(1, (int)(0.001 / dt)) == 0 || i == steps)) {
                out << t << "," << solver.particles[0].r[2] << "," << z_ana << ","
                    << solver.particles[0].v[2] << "," << vz_ana << "\n";
            }
        }
        
        double L2_error = std::sqrt(L2_error_sq / n_samples);
        err_out << dt << "," << L2_error << "\n";
        
        if (is_target_dt) {
            out.close();
        }
    }
    err_out.close();
}

void test_2_constant_velocity() {
    std::cout << "Running Test 2 - Constant Velocity...\n";
    DEMSolver solver;
    solver.params.g = 0.0; // gravity = 0
    solver.params.dt = 1e-5;
    
    Particle p;
    p.r = {0.2, 0.2, 0.8};
    p.v = {0.5, 0.3, 1.0};
    p.f = {0, 0, 0};
    p.mass = solver.params.mass;
    p.radius = solver.params.R;
    solver.particles.push_back(p);
    
    std::ofstream out("const_vel_data.csv");
    out << "Time,Z Position\n";
    
    double t = 0;
    double t_max = 0.05;
    int steps = std::round(t_max / solver.params.dt);
    
    double max_err = 0;
    
    for (int i = 0; i <= steps; ++i) {
        if (i % 100 == 0) {
            out << t << "," << solver.particles[0].r[2] << "\n";
        }
        
        double dvx = std::abs(solver.particles[0].v[0] - 0.5);
        double dvy = std::abs(solver.particles[0].v[1] - 0.3);
        double dvz = std::abs(solver.particles[0].v[2] - 1.0);
        max_err = std::max({max_err, dvx, dvy, dvz});
        
        if (i < steps) {
            solver.zero_forces();
            solver.compute_wall_contacts(); 
            solver.integrate_particles();
            t += solver.params.dt;
        }
    }
    out.close();
    std::cout << "Constant Velocity Max Error: " << max_err << "\n";
}

void test_3_particle_bounce() {
    std::cout << "Running Test 3 - Particle Bounce...\n";
    std::ofstream out("bounce_data.csv");
    out << "Time,Z Position\n";
    
    double dt = 1e-4;
    double t_max = 3.0; 
    
    DEMSolver solver;
    solver.params.dt = dt;
    solver.params.gamma_n = 4.346; // Tuned to achieve ~0.8 restitution coefficient
    Particle p;
    p.r = {0.5, 0.5, 1.0};
    p.v = {0, 0, 0};
    p.f = {0, 0, 0};
    p.mass = solver.params.mass;
    p.radius = solver.params.R;
    solver.particles.push_back(p);
    
    double t = 0;
    int steps = std::round(t_max / dt);
    
    for (int i = 0; i <= steps; ++i) {
        if (i % 100 == 0) { 
            out << t << "," << solver.particles[0].r[2] << "\n";
        }
        
        if (i < steps) {
            solver.zero_forces();
            solver.add_gravity();
            solver.compute_wall_contacts();
            solver.integrate_particles();
            t += dt;
        }
    }
    out.close();
}

void test_4_parallel_verify() {
    std::cout << "Running Test 4 - Parallel Validation...\n";
    int N = 200;
    int timesteps = 100;
    
    omp_set_num_threads(1);
    DEMSolver solver_serial;
    solver_serial.initialize_particles(N);
    
    DEMSolver solver_parallel;
    solver_parallel.params = solver_serial.params;
    for (const auto& p : solver_serial.particles) {
        solver_parallel.particles.push_back(p);
    }
    
    for (int step = 0; step < timesteps; ++step) {
        solver_serial.zero_forces();
        solver_serial.add_gravity();
        solver_serial.compute_particle_contacts();
        solver_serial.compute_wall_contacts();
        solver_serial.integrate_particles();
    }
    
    omp_set_num_threads(omp_get_max_threads()); 
    for (int step = 0; step < timesteps; ++step) {
        solver_parallel.zero_forces();
        solver_parallel.add_gravity();
        solver_parallel.compute_particle_contacts();
        solver_parallel.compute_wall_contacts();
        solver_parallel.integrate_particles();
    }
    
    double max_diff = 0.0;
    for (int i = 0; i < N; ++i) {
        double d0 = std::abs(solver_serial.particles[i].r[0] - solver_parallel.particles[i].r[0]);
        double d1 = std::abs(solver_serial.particles[i].r[1] - solver_parallel.particles[i].r[1]);
        double d2 = std::abs(solver_serial.particles[i].r[2] - solver_parallel.particles[i].r[2]);
        max_diff = std::max({max_diff, d0, d1, d2});
    }
    
    std::cout << "Max position difference (serial vs parallel): " << std::scientific << max_diff << "\n";
}

void test_5_neighbour_search() {
    std::cout << "Running Test 5 - Neighbour Search Validation...\n";
    std::vector<int> N_values = {200, 500, 1000, 2000};
    std::ofstream out("neighbour_comparison.csv");
    out << "N,brute_time_s,neigh_time_s,brute_pairs,neigh_pairs\n";
    
    omp_set_num_threads(omp_get_max_threads());
    
    for (int N : N_values) {
        DEMSolver solver_brute;
        solver_brute.initialize_particles(N);
        DEMSolver solver_neigh;
        solver_neigh.params = solver_brute.params;
        for (const auto& p : solver_brute.particles) solver_neigh.particles.push_back(p);
        
        NeighbourSearch ns;
        
        int timesteps = 10; // sufficient for average performance
        double brute_time = 0;
        double neigh_time = 0;
        long long brute_pairs = (long long)N * (N - 1) / 2;
        long long neigh_pairs = 0;
        
        for (int step = 0; step < timesteps; ++step) {
            solver_brute.zero_forces();
            auto start_b = std::chrono::high_resolution_clock::now();
            solver_brute.compute_particle_contacts();
            auto end_b = std::chrono::high_resolution_clock::now();
            brute_time += std::chrono::duration<double>(end_b - start_b).count();
            
            solver_neigh.zero_forces();
            auto start_n = std::chrono::high_resolution_clock::now();
            ns.build_grid(solver_neigh);
            ns.compute_contacts(solver_neigh);
            auto end_n = std::chrono::high_resolution_clock::now();
            neigh_time += std::chrono::duration<double>(end_n - start_n).count();
            
            neigh_pairs += ns.candidate_pairs_examined;
            
            solver_brute.integrate_particles(); // advance to next step to have movement
            solver_neigh.integrate_particles();
        }
        
        neigh_pairs /= timesteps; // average pairs per step
        out << N << "," << (brute_time/timesteps) << "," << (neigh_time/timesteps) << "," << brute_pairs << "," << neigh_pairs << "\n";
        std::cout << "N = " << N << " | Brute: " << (brute_time/timesteps) << "s (" << brute_pairs << " pairs) | Neigh: " << (neigh_time/timesteps) << "s (" << neigh_pairs << " pairs)\n";
    }
    out.close();
}

void run_verification_tests() {
    test_1_freefall();
    test_2_constant_velocity();
    test_3_particle_bounce();
    test_4_parallel_verify();
    test_5_neighbour_search();
    std::cout << "Verification tests completed.\n";
}
