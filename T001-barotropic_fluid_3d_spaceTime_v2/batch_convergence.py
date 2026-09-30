import time
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import caseSetup
from barotropic_flow import barotropicFuild3DSpaceTimeSolver

# ==========================================================================
# Mesh / polynomial degree refinement sweep for the MMS convergence study.
# For each (p_xy, p_t) = (p, p) with p in p_list, runs N = M = N_list with
# Ndt = 10*N, saves each solution (same naming convention as barotropic_flow.py)
# and appends the space-time H1 error to a single text file.
# ==========================================================================
N_list = [1, 2, 3, 4, 5, 6, 7, 8, 9];   # N = M (elements per direction)
p_list = [1, 2, 3, 4];               # p_xy = p_t

results_dir = './T001-barotropic_fluid_3d_spaceTime_v2/data/mms';
os.makedirs(results_dir, exist_ok = True);
error_file = '%s/convergence_errors.txt' % results_dir;

header = '# p_xy  p_t  N  M  Ndt  h  dt  phi_H1_st_error  runtime_s  status\n';
completed = set();
if os.path.isfile(error_file):
	with open(error_file, 'r') as f:
		for line in f:
			if line.startswith('#') or not line.strip():
				continue;
			parts = line.split();
			p_xy_done, p_t_done, N_done = int(parts[0]), int(parts[1]), int(parts[2]);
			status_done = parts[-1];
			if status_done == 'ok':
				completed.add((p_xy_done, p_t_done, N_done));
else:
	with open(error_file, 'w') as f:
		f.write(header);

for p in p_list:
	for N in N_list:
		if (p, p, N) in completed:
			print('Skipping p_xy = p_t = %d, N = M = %d (already computed)' % (p, N));
			continue;

		M = N;
		Ndt = 100*N;
		case_defObj = caseSetup.mms(dt = 1./Ndt);
		h = (case_defObj.X0[1] - case_defObj.X0[0])/N;
		dt = case_defObj.T;

		print('\n=== p_xy = p_t = %d,  N = M = %d,  Ndt = %d ===' % (p, N, Ndt));
		solver = barotropicFuild3DSpaceTimeSolver(N, M, Ndt, p, p, 25 - p, case_defObj);

		st = time.time();
		status = 'ok';
		error = np.nan;
		try:
			soln = solver.main(saveSoln = True, plotOn = False);
			error = soln.errors['phi_H1_st_error'];
		except Exception as e:
			status = 'FAILED:%s' % str(e).replace(' ', '_').replace('\n', '_');
			print('  FAILED: %s' % e);
		finally:
			plt.close('all');
		elapsed = time.time() - st;

		with open(error_file, 'a') as f:
			f.write('%d  %d  %d  %d  %d  %.8e  %.8e  %.8e  %.4f  %s\n' % (p, p, N, M, Ndt, h, dt, error, elapsed, status));

		print('  -> error = %.6e,  time = %.2fs,  status = %s' % (error, elapsed, status));

print('\nDone. Errors written to %s' % error_file);
