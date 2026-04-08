#include "dem_solver.h"
#include "verification.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <iomanip>
#include <omp.h>

void run_simulation_experiment(int N) {
    std::cout << "Running experiment for N = " << N << "...\n";
    DEMSolver solver;
    solver.initialize_particles(N);
    
    int timesteps = 1000;
    std::ofstream ke_out("ke_N" + std::to_string(N) + ".csv");
    ke_out << "t,ke\n";
    
    double t = 0.0;
    for (int step = 0; step <= timesteps; ++step) {
        if (step % 50 == 0) {
            solver.write_output("output_N" + std::to_string(N) + "_step" + std::to_string(step) + ".csv");
            std::cout << "Step " << step << " / " << timesteps << "\n";
        }
        
        ke_out << t << "," << solver.compute_kinetic_energy() << "\n";
        
        if (step < timesteps) {
            solver.zero_forces();
            solver.add_gravity();
            solver.compute_particle_contacts();
            solver.compute_wall_contacts();
            solver.integrate_particles();
            t += solver.params.dt;
        }
    }
    ke_out.close();
    std::cout << "Experiment for N = " << N << " finished.\n";
}

void run_profiling(int N) {
    std::cout << "Running profiling for N = " << N << " (100 timesteps)...\n";
    DEMSolver solver;
    solver.initialize_particles(N);
    
    int timesteps = 100;
    double t = 0.0;
    
    auto start_all = std::chrono::high_resolution_clock::now();
    for (int step = 0; step <= timesteps; ++step) {
        // Just profiling the solver methods, no disk output needed except maybe once
        if (step < timesteps) {
            solver.zero_forces();
            solver.add_gravity();
            solver.compute_particle_contacts();
            solver.compute_wall_contacts();
            solver.integrate_particles();
            t += solver.params.dt;
        }
    }
    // Simulate one write_output call
    solver.write_output("profiling_dummy_output.csv");
    
    auto end_all = std::chrono::high_resolution_clock::now();
    double time_total = std::chrono::duration<double>(end_all - start_all).count();
    
    std::cout << "    =========================================================\n";
    std::cout << "    | Function                     | Time (s) | % Total |\n";
    std::cout << "    ---------------------------------------------------------\n";
    
    auto print_row = [&](const std::string& name, double time) {
        double pct = (time_total > 0) ? (time / time_total * 100.0) : 0.0;
        printf("    | %-28s | %8.3f | %6.1f%% |\n", name.c_str(), time, pct);
    };
    
    print_row("compute_particle_contacts", solver.time_particle_contacts);
    print_row("compute_wall_contacts", solver.time_wall_contacts);
    print_row("integrate_particles", solver.time_integration);
    print_row("write_output", solver.time_output);
    std::cout << "    ---------------------------------------------------------\n";
    print_row("Total Simulation Time", time_total);
    std::cout << "    =========================================================\n";
    
    std::ofstream out("profiling_results.csv");
    out << "Function,Time_s,Percent\n";
    out << "compute_particle_contacts," << solver.time_particle_contacts << "," << (solver.time_particle_contacts/time_total*100) << "\n";
    out << "compute_wall_contacts," << solver.time_wall_contacts << "," << (solver.time_wall_contacts/time_total*100) << "\n";
    out << "integrate_particles," << solver.time_integration << "," << (solver.time_integration/time_total*100) << "\n";
    out << "write_output," << solver.time_output << "," << (solver.time_output/time_total*100) << "\n";
    out << "Total Simulation Time," << time_total << ",100.0\n";
    out.close();
}

void run_performance() {
    std::cout << "Running Performance Analysis...\n";
    std::vector<int> N_values = {200, 1000, 5000};
    std::vector<int> p_values = {1, 2, 4, 8};
    
    std::ofstream out("performance_results.csv");
    out << "N,threads,time_s,speedup,efficiency\n";
    
    for (int N : N_values) {
        std::cout << "\nTiming for N = " << N << "\n";
        double T1 = -1.0;
        
        for (int p : p_values) {
            omp_set_num_threads(p);
            DEMSolver solver;
            solver.initialize_particles(N);
            
            int timesteps = 500;
            auto start = std::chrono::high_resolution_clock::now();
            for (int step = 0; step < timesteps; ++step) {
                solver.zero_forces();
                solver.add_gravity();
                solver.compute_particle_contacts();
                solver.compute_wall_contacts();
                solver.integrate_particles();
            }
            auto end = std::chrono::high_resolution_clock::now();
            double Tp = std::chrono::duration<double>(end - start).count();
            
            if (p == 1) {
                T1 = Tp;
            }
            
            double speedup = T1 / Tp;
            double efficiency = speedup / p;
            
            out << N << "," << p << "," << Tp << "," << speedup << "," << efficiency << "\n";
            std::cout << "Threads " << p << ": " << Tp << " s (Speedup " << speedup << "x, Efficiency " << efficiency << ")\n";
        }
    }
    out.close();
}

int main(int argc, char** argv) {
    if (argc > 1) {
        std::string mode = argv[1];
        if (mode == "--test") {
            run_verification_tests();
            return 0;
        } else if (mode == "--profile") {
            run_profiling(5000); // the prompt says 'make profile -> run profiling for N=5000'
            return 0;
        } else if (mode == "--performance") {
            run_performance();
            return 0;
        }
    }
    
    // Normal run: Simulation Experiments
    std::vector<int> N_values = {200, 1000, 5000};
    for (int N : N_values) {
        run_simulation_experiment(N);
    }
    
    return 0;
}
