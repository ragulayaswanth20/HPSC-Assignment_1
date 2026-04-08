#pragma once
#include "dem_solver.h"
#include <vector>

class NeighbourSearch {
public:
    double cell_size;
    int nx, ny, nz;
    std::vector<std::vector<int>> cells;
    
    // Performance counters
    long long candidate_pairs_examined = 0;
    
    void build_grid(const DEMSolver& solver);
    void compute_contacts(DEMSolver& solver);
};
