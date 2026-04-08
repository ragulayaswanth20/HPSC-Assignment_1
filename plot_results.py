import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

plt.rcParams.update({'font.size': 12})

def plot_freefall_trajectory():
    if not os.path.exists('freefall_data.csv'): return
    df = pd.read_csv('freefall_data.csv')
    plt.figure(figsize=(8,6))
    plt.plot(df['t'], df['z_num'], 'o', label='Numerical', markevery=max(1, len(df)//20))
    plt.plot(df['t'], df['z_analytical'], '-', label='Analytical')
    plt.xlabel('Time (s)')
    plt.ylabel('Height z (m)')
    plt.title('Free Fall Trajectory')
    plt.legend()
    plt.grid(True)
    plt.savefig('freefall_trajectory.pdf', dpi=300)
    plt.close()

def plot_freefall_error():
    if not os.path.exists('freefall_error.csv'): return
    df = pd.read_csv('freefall_error.csv')
    plt.figure(figsize=(8,6))
    plt.loglog(df['dt'], df['L2_error'], 'o-', label='L2 Error')
    
    # Reference slope 1
    dt_vals = df['dt'].values
    ref_y = dt_vals * (df['L2_error'].values[0] / dt_vals[0])
    plt.loglog(dt_vals, ref_y, 'k--', label='First-order slope (O(dt))')
    
    plt.xlabel('Timestep $\Delta t$ (s)')
    plt.ylabel('Position Error (L2 norm)')
    plt.title('Time Integration Error Convergence')
    plt.legend()
    plt.grid(True)
    plt.savefig('freefall_error.pdf', dpi=300)
    plt.close()

def plot_bounce_height():
    if not os.path.exists('bounce_data.csv'): return
    df = pd.read_csv('bounce_data.csv')
    plt.figure(figsize=(8,6))
    if 'gamma_n' in df.columns:
        for gamma in df['gamma_n'].unique():
            sub = df[df['gamma_n'] == gamma]
            plt.plot(sub['t'], sub['z'], label=f'$\gamma_n={gamma}$')
        plt.xlabel('Time (s)')
        plt.ylabel('Height z (m)')
        plt.title('Particle Bounce with Damping')
        plt.legend()
        plt.grid(True)
    else:
        plt.plot(df['Time'], df['Z Position'])
        plt.xlabel('Time')
        plt.ylabel('Z Position')
        plt.title('Bounce Test')
        
    plt.savefig('bounce_height.pdf', dpi=300)
    plt.savefig('bounce_height.jpg', dpi=300)
    plt.close()

def plot_kinetic_energy():
    plt.figure(figsize=(8,6))
    colors = {200: 'r', 1000: 'g', 5000: 'b'}
    found = False
    for N in [200, 1000, 5000]:
        fname = f'ke_N{N}.csv'
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            plt.plot(df['t'], df['ke'], color=colors.get(N, 'k'), label=f'N={N}')
            found = True
    if found:
        plt.xlabel('Time (s)')
        plt.ylabel('Kinetic Energy (J)')
        plt.title('Kinetic Energy vs Time')
        plt.yscale('log') # since KE varies immensely often, or linear.
        plt.legend()
        plt.grid(True)
        plt.savefig('kinetic_energy.pdf', dpi=300)
    plt.close()

def plot_particle_snapshot():
    # Attempt to plot initial and final snapshots for N=5000, fallback to 1000 or 200
    N_target = None
    for N in [5000, 1000, 200]:
        if os.path.exists(f'output_N{N}_step0.csv') and os.path.exists(f'output_N{N}_step1000.csv'):
            N_target = N
            break
            
    if not N_target: return
    
    fig = plt.figure(figsize=(14,6))
    
    # Plot t=0
    df0 = pd.read_csv(f'output_N{N_target}_step0.csv')
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(df0['x'], df0['y'], df0['z'], s=5, alpha=0.5)
    ax1.set_xlim([0, 1])
    ax1.set_ylim([0, 1])
    ax1.set_zlim([0, 1])
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title(f'Snapshot t=0 (N={N_target})')
    
    # Plot final
    dff = pd.read_csv(f'output_N{N_target}_step1000.csv')
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(dff['x'], dff['y'], dff['z'], s=5, alpha=0.5)
    ax2.set_xlim([0, 1])
    ax2.set_ylim([0, 1])
    ax2.set_zlim([0, 1])
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Y (m)')
    ax2.set_zlabel('Z (m)')
    ax2.set_title(f'Snapshot t=final (N={N_target})')
    
    plt.savefig('particle_snapshot.pdf', dpi=300)
    plt.close()

def plot_performance():
    if not os.path.exists('performance_results.csv'): return
    df = pd.read_csv('performance_results.csv')
    
    # Plot Speedup
    plt.figure(figsize=(8,6))
    colors = {200: 'r', 1000: 'g', 5000: 'b'}
    for N in df['N'].unique():
        sub = df[df['N'] == N]
        plt.plot(sub['threads'], sub['speedup'], marker='o', label=f'N={N}', color=colors.get(N, 'k'))
        
    # Ideal speedup
    max_threads = df['threads'].max()
    plt.plot([1, max_threads], [1, max_threads], 'k--', label='Ideal Speedup')
    
    plt.xlabel('Number of Threads (p)')
    plt.ylabel('Speedup S(p)')
    plt.title('Parallel Speedup vs Threads')
    plt.legend()
    plt.grid(True)
    plt.savefig('speedup.pdf', dpi=300)
    plt.close()
    
    # Plot Efficiency
    plt.figure(figsize=(8,6))
    for N in df['N'].unique():
        sub = df[df['N'] == N]
        plt.plot(sub['threads'], sub['efficiency'], marker='o', label=f'N={N}', color=colors.get(N, 'k'))
        
    # Ideal efficiency
    plt.plot([1, max_threads], [1.0, 1.0], 'k--', label='Ideal Efficiency')
    
    plt.xlabel('Number of Threads (p)')
    plt.ylabel('Efficiency E(p)')
    plt.title('Parallel Efficiency vs Threads')
    plt.legend()
    plt.grid(True)
    plt.savefig('efficiency.pdf', dpi=300)
    plt.close()

def plot_neighbour():
    if not os.path.exists('neighbour_comparison.csv'): return
    df = pd.read_csv('neighbour_comparison.csv')
    
    plt.figure(figsize=(8,6))
    plt.loglog(df['N'], df['brute_time_s'], marker='o', label='Brute Force')
    plt.loglog(df['N'], df['neigh_time_s'], marker='s', label='Neighbour Search')
    
    # Reference lines
    Ns = df['N'].values
    ref_n2 = Ns**2 * (df['brute_time_s'].values[0] / (Ns[0]**2))
    ref_n = Ns * (df['neigh_time_s'].values[-1] / (Ns[-1])) # anchoring to the last one is better
    
    plt.loglog(Ns, ref_n2, 'k--', label='$O(N^2)$')
    plt.loglog(Ns, ref_n, 'r--', label='$O(N)$')
    
    plt.xlabel('Number of Particles N')
    plt.ylabel('Runtime per step (s)')
    plt.title('Brute Force vs Neighbour Search Scaling')
    plt.legend()
    plt.grid(True)
    plt.savefig('neighbour_scaling.pdf', dpi=300)
    plt.close()

def plot_constant_velocity():
    if not os.path.exists('const_vel_data.csv'): return
    df = pd.read_csv('const_vel_data.csv')
    plt.figure(figsize=(8,6))
    if 'Z Position' in df.columns:
        plt.plot(df['Time'], df['Z Position'], label='Numerical')
    else:
        plt.plot(df['t'], df['z'], label='Numerical')
    
    plt.xlabel('Time')
    plt.ylabel('Z Position')
    plt.title('Constant Velocity Test')
    plt.legend()
    plt.savefig('const_vel.pdf', dpi=300)
    plt.savefig('const_vel.jpg', dpi=300)
    plt.close()

if __name__ == '__main__':
    plot_freefall_trajectory()
    plot_freefall_error()
    plot_bounce_height()
    plot_kinetic_energy()
    plot_particle_snapshot()
    plot_performance()
    plot_neighbour()
    plot_constant_velocity()
    print("Plots generated for all tasks up to 9.")
