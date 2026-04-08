#include "neighbour_search.h"
#include <cmath>
#include <iostream>
#include <omp.h>
#include <algorithm>

void NeighbourSearch::build_grid(const DEMSolver& solver) {
    double R_max = solver.params.R; 
    cell_size = 2.0 * R_max;
    
    nx = std::max(1, (int)std::floor(solver.params.Lx / cell_size));
    ny = std::max(1, (int)std::floor(solver.params.Ly / cell_size));
    nz = std::max(1, (int)std::floor(solver.params.Lz / cell_size));
    
    cell_size = std::max({solver.params.Lx / nx, solver.params.Ly / ny, solver.params.Lz / nz});
    nx = (int)std::ceil(solver.params.Lx / cell_size);
    ny = (int)std::ceil(solver.params.Ly / cell_size);
    nz = (int)std::ceil(solver.params.Lz / cell_size);
    
    cells.assign(nx * ny * nz, std::vector<int>());
    
    for (size_t i = 0; i < solver.particles.size(); ++i) {
        const auto& p = solver.particles[i];
        int cx = std::max(0, std::min(nx - 1, (int)std::floor(p.r[0] / cell_size)));
        int cy = std::max(0, std::min(ny - 1, (int)std::floor(p.r[1] / cell_size)));
        int cz = std::max(0, std::min(nz - 1, (int)std::floor(p.r[2] / cell_size)));
        int idx = cx + cy * nx + cz * nx * ny;
        cells[idx].push_back((int)i);
    }
}

void NeighbourSearch::compute_contacts(DEMSolver& solver) {
    int N = (int)solver.particles.size();
    candidate_pairs_examined = 0;
    long long local_pairs = 0;
    
    #pragma omp parallel reduction(+:local_pairs)
    {
        std::vector<std::array<double, 3>> f_loc(N, {0.0, 0.0, 0.0});
        
        #pragma omp for schedule(dynamic, 10)
        for (int i = 0; i < N; ++i) {
            const auto& p = solver.particles[i];
            int cx = std::max(0, std::min(nx - 1, (int)std::floor(p.r[0] / cell_size)));
            int cy = std::max(0, std::min(ny - 1, (int)std::floor(p.r[1] / cell_size)));
            int cz = std::max(0, std::min(nz - 1, (int)std::floor(p.r[2] / cell_size)));
            
            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        int nx_c = cx + dx;
                        int ny_c = cy + dy;
                        int nz_c = cz + dz;
                        
                        if (nx_c >= 0 && nx_c < nx && ny_c >= 0 && ny_c < ny && nz_c >= 0 && nz_c < nz) {
                            int cell_idx = nx_c + ny_c * nx + nz_c * nx * ny;
                            for (int j : cells[cell_idx]) {
                                if (i >= j) continue; 
                                
                                local_pairs++;
                                double rx = solver.particles[j].r[0] - p.r[0];
                                double ry = solver.particles[j].r[1] - p.r[1];
                                double rz = solver.particles[j].r[2] - p.r[2];
                                
                                double dij = std::sqrt(rx*rx + ry*ry + rz*rz);
                                double delta = p.radius + solver.particles[j].radius - dij;
                                
                                if (delta > 0) {
                                    double n_x = rx / dij;
                                    double n_y = ry / dij;
                                    double n_z = rz / dij;
                                    
                                    double vx = solver.particles[j].v[0] - p.v[0];
                                    double vy = solver.particles[j].v[1] - p.v[1];
                                    double vz = solver.particles[j].v[2] - p.v[2];
                                    double vn = vx*n_x + vy*n_y + vz*n_z;
                                    
                                    double Fn = solver.params.kn * delta - solver.params.gamma_n * vn;
                                    if (Fn < 0.0) Fn = 0.0;
                                    
                                    double fx = Fn * n_x;
                                    double fy = Fn * n_y;
                                    double fz = Fn * n_z;
                                    
                                    f_loc[i][0] += fx;
                                    f_loc[i][1] += fy;
                                    f_loc[i][2] += fz;
                                    
                                    f_loc[j][0] -= fx;
                                    f_loc[j][1] -= fy;
                                    f_loc[j][2] -= fz;
                                }
                            }
                        }
                    }
                }
            }
        }
        
        #pragma omp critical
        {
            for (int i = 0; i < N; ++i) {
                solver.particles[i].f[0] += f_loc[i][0];
                solver.particles[i].f[1] += f_loc[i][1];
                solver.particles[i].f[2] += f_loc[i][2];
            }
        }
    }
    candidate_pairs_examined = local_pairs;
}
