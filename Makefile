CXX = g++
CXXFLAGS = -std=c++17 -O2 -fopenmp
DEBUGFLAGS = -std=c++17 -O0 -g -fopenmp

all:
	$(CXX) $(CXXFLAGS) -o dem_solver main.cpp dem_solver.cpp verification.cpp neighbour_search.cpp

debug:
	$(CXX) $(DEBUGFLAGS) -o dem_solver_debug main.cpp dem_solver.cpp verification.cpp neighbour_search.cpp

run_tests: all
	./dem_solver --test

profile: all
	./dem_solver --profile

performance: all
	./dem_solver --performance

plots:
	python plot_results.py

clean:
	del /f dem_solver.exe dem_solver_debug.exe *.csv *.pdf 2>nul || rm -f dem_solver dem_solver_debug *.csv *.pdf
