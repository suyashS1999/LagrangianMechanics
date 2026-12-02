import os
import sys
import time
import pickle
import concurrent.futures as cf

# one BLAS thread per run: the runs themselves are executed in parallel
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
	os.environ[_v] = '1';

import numpy as np
import matplotlib
matplotlib.use('Agg')

# ==========================================================================
# MMS convergence study of the remeshing (relabelling) step.
# For each (p_xy, p_t) = (p, p) and N = M in N_list (Ndt = 10*N, T_end = 1),
# runs
#   - 'main'   : barotropicFuild3DSpaceTimeSolver.main()            (reference)
#   - 'split'  : main_remesh(momentum_transfer = 'split')
#   - 'hybrid' : main_remesh(momentum_transfer = 'hybrid')
# The remeshing runs remesh every N slabs, i.e. at t = 0.1, 0.2, ..., 0.9:
# the number of remeshes (9) is the same on every mesh, so the remap error
# does not accumulate with refinement and the remeshed runs should converge
# at the same rate as main().
# Quadrature: p_hiDOP = 2p + 4 (k = p + 4) for solve and error evaluation;
# this reproduces the p_hiDOP = 25 errors of data/mms to 4-5 digits at a
# fraction of the cost and memory.
# Runs are scheduled under a memory budget (mem_budget_GB, estimated from
# measured peak RSS with a pessimistic N^3 scaling).
# Every solution is pickled in results_dir. The hiDOP reconstructions
# (zeroForms_r: pressure, rho; Ndt*N^2*(p_hiDOP+1)^3 doubles each) are dropped
# before pickling -- they are recomputable from the DOFs (see
# recompute_errors.py).
# Errors are appended to results_dir/convergence_errors.txt.
# Usage: python3 T001-barotropic_fluid_3d_spaceTime_v2/batch_convergence_remesh.py [n_workers] [mem_budget_GB]
# ==========================================================================
N_list = [2, 3, 4, 5, 6, 7, 8];			# N = M (elements per direction)
p_list = [1, 2, 3, 4];					# p_xy = p_t
modes = ['main', 'split', 'hybrid'];
n_remesh = 9;							# remeshes at t = 0.1, ..., 0.9

here = os.path.dirname(os.path.abspath(__file__));
results_dir = os.path.join(here, 'data', 'mms_remesh');
error_file = os.path.join(results_dir, 'convergence_errors.txt');
header = '# mode  p_xy  p_t  N  M  Ndt  remesh_every  h  dt  phi_H1_st_error  runtime_s  status\n';

# measured peak RSS [GB] at (p, N) with p_hiDOP = 2p + 4; scaled by (N/N_ref)^3 (pessimistic)
mem_ref = {1: (0.15, 6), 2: (0.16, 6), 3: (0.19, 4), 4: (0.28, 3)};
def memEstimate(job):
	_, p, N = job;
	m, Nr = mem_ref[p];
	return max(0.2, m*(N/Nr)**3) + 0.1;

def run(job):
	mode, p, N = job;
	sys.path[:0] = [os.path.dirname(here), here];
	import caseSetup
	from barotropic_flow import barotropicFuild3DSpaceTimeSolver
	Ndt = 10*N;
	remesh_every = Ndt//(n_remesh + 1) if mode != 'main' else 0;
	case_defObj = caseSetup.mms(dt = 1./Ndt);
	solver = barotropicFuild3DSpaceTimeSolver(N, N, Ndt, p, p, p + 4, case_defObj);
	st = time.time();
	status, error = 'ok', np.nan;
	try:
		if mode == 'main':
			soln = solver.main(plotOn = False);
		else:
			soln = solver.main_remesh(remesh_every = remesh_every, momentum_transfer = mode, plotOn = False, verbose = False);
		error = soln.errors['phi_H1_st_error'];
		soln.zeroForms_r = {};
		name = 'soln_fluid_%s_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(mode, case_defObj.name, N, N, Ndt, case_defObj.T, p, p, solver.p_hiDOP);
		with open(os.path.join(results_dir, name), 'wb') as f:
			pickle.dump(soln, f, protocol = pickle.HIGHEST_PROTOCOL);
	except Exception as e:
		status = 'FAILED:%s'%str(e).replace(' ', '_').replace('\n', '_');
	h, dt = 1./N, case_defObj.T;
	return '%s  %d  %d  %d  %d  %d  %d  %.8e  %.8e  %.8e  %.2f  %s\n'%(mode, p, p, N, N, Ndt, remesh_every, h, dt, error, time.time() - st, status);

if __name__ == '__main__':
	os.makedirs(results_dir, exist_ok = True);
	done = set();
	if os.path.isfile(error_file):
		for line in open(error_file):
			if line.startswith('#') or not line.strip(): continue;
			a = line.split();
			if a[-1] == 'ok': done.add((a[0], int(a[1]), int(a[3])));
	else:
		with open(error_file, 'w') as f: f.write(header);
	jobs = [(m, p, N) for p in p_list for N in N_list for m in modes if (m, p, N) not in done];
	jobs.sort(key = lambda j: -(j[1] + 1)**4*j[2]**3);		# most expensive first
	n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 30;
	budget = float(sys.argv[2]) if len(sys.argv) > 2 else 60.;
	print('%d runs on <= %d workers, memory budget %.0f GB (largest run est. %.1f GB)'%(len(jobs), n_workers, budget, max(map(memEstimate, jobs))), flush = True);
	pending, running, used = list(jobs), {}, 0.;
	with cf.ProcessPoolExecutor(n_workers) as ex:
		while pending or running:
			# start runs (most expensive first) while the estimated memory fits in the budget
			i = 0;
			while i < len(pending) and len(running) < n_workers:
				m = memEstimate(pending[i]);
				if used + m <= budget or not running:
					job = pending.pop(i); running[ex.submit(run, job)] = m; used += m;
				else:
					i += 1;
			done_f, _ = cf.wait(running, return_when = cf.FIRST_COMPLETED);
			for fut in done_f:
				used -= running.pop(fut);
				line = fut.result();
				with open(error_file, 'a') as f: f.write(line);
				print(line.strip(), flush = True);
