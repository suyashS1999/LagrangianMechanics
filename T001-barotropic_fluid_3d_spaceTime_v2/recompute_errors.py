"""
The space-time H1 errors in convergence_errors.txt were integrated with too
low an order (p_hiDOP = p_xy + 4, set at solve time). This reloads every
saved solution .pkl, rebuilds its mesh/basis with a much higher-order
integration rule (p_hiDOP = 25) -- the DOFs themselves are untouched, only
the quadrature used to evaluate the error integral changes -- and rewrites
convergence_errors.txt with the corrected error values.
"""
import glob
import os
import time
import pickle
import shutil
import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime

p_hiDOP_new = 35;
data_dir = './T001-barotropic_fluid_3d_spaceTime_v2/data/mms';
error_file = '%s/convergence_errors.txt' % data_dir;

def recomputeH1Error(soln, p_hiDOP):
	msh_old = soln.mesh;
	case_defObj = soln.case_defObj;

	# Rebuild the mesh/basis at high integration order; N, M, p_xy, p_t (the
	# actual solution DOFs) are unchanged -- only the quadrature grid is finer.
	msh = mesh3dspaceTimeTransfinite(msh_old.X0, msh_old.X1, msh_old.T, msh_old.N, msh_old.M, msh_old.p_xy, msh_old.p_t, msh_old.Phi, msh_old.dPhi, msh_old.mapping_parms, p_hiDOP);
	msh.transfiniteMesh();
	sem = SEM3DspaceTime(msh);

	psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
	psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
	E10xy = sem.E10_xy();

	phi_x0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
	phi_y0 = np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
	X0, Y0 = sem.reconstruct(phi_x0, psi0), sem.reconstruct(phi_y0, psi0);

	phi_x = soln.zeroForms['phi_x'];
	phi_y = soln.zeroForms['phi_y'];
	u_x = soln.oneForms['u_x'];
	u_y = soln.oneForms['u_y'];
	Ndt = phi_x.shape[-1] - 1;

	metric = msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...];
	phi_H1_st_error = 0.;
	for t_idx in range(Ndt):
		Tn = t_idx*msh.T + msh.t_hiDOP;

		phi_x_r = sem.reconstruct(phi_x[:, :, t_idx + 1], psi0);
		phi_y_r = sem.reconstruct(phi_y[:, :, t_idx + 1], psi0);
		u_x_r = sem.reconstruct(u_x[:, :, t_idx + 1], psi_t);
		u_y_r = sem.reconstruct(u_y[:, :, t_idx + 1], psi_t);

		D_phi_x = E10xy@phi_x[:, :, t_idx + 1];
		D_phi_y = E10xy@phi_y[:, :, t_idx + 1];
		gradx_phi_x_r = sem.reconstruct(D_phi_x, psi_u);
		grady_phi_x_r = sem.reconstruct(D_phi_x, psi_v);
		gradx_phi_y_r = sem.reconstruct(D_phi_y, psi_u);
		grady_phi_y_r = sem.reconstruct(D_phi_y, psi_v);

		phi_H1_st_error += sem.l2norm2(phi_x_r - case_defObj.phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(phi_y_r - case_defObj.phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(u_x_r - case_defObj.u_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(u_y_r - case_defObj.u_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(gradx_phi_x_r - case_defObj.gradx_phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(grady_phi_x_r - case_defObj.grady_phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(gradx_phi_y_r - case_defObj.gradx_phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric) + \
							sem.l2norm2(grady_phi_y_r - case_defObj.grady_phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric);

	return phi_H1_st_error**0.5, msh.N, msh.M, Ndt, msh.p_xy, msh.p_t;

def loadErrorFile(path):
	header = None;
	rows = [];
	with open(path, 'r') as f:
		for line in f:
			if line.startswith('#'):
				header = line;
				continue;
			if not line.strip():
				continue;
			rows.append(line.split());
	return header, rows;

def writeErrorFile(path, header, rows):
	with open(path, 'w') as f:
		if header:
			f.write(header);
		for row in rows:
			f.write('  '.join(row) + '\n');

if __name__ == '__main__':
	# Tag the backup with the target order so successive recomputes at
	# different p_hiDOP don't clobber each other's "before" snapshot.
	backup_file = error_file.replace('.txt', '_pre_p_hiDOP%d.bak.txt' % p_hiDOP_new);
	shutil.copy(error_file, backup_file);
	header, rows = loadErrorFile(error_file);

	pkl_files = sorted(glob.glob('%s/soln_fluid_mms_*.pkl' % data_dir));
	print('Found %d saved solutions to reprocess.\n' % len(pkl_files));

	for i, pkl_path in enumerate(pkl_files):
		print('[%d/%d] %s' % (i + 1, len(pkl_files), os.path.basename(pkl_path)));
		st = time.time();
		with open(pkl_path, 'rb') as f:
			soln = pickle.load(f);

		if not hasattr(soln.case_defObj, 'phi_x_exactFunc'):
			print('  no exact solution on this case, skipping');
			continue;

		new_error, N, M, Ndt, p_xy, p_t = recomputeH1Error(soln, p_hiDOP_new);
		del soln;

		matched = False;
		for row in rows:
			if int(row[0]) == p_xy and int(row[1]) == p_t and int(row[2]) == N and int(row[3]) == M and int(row[4]) == Ndt:
				row[7] = '%.8e' % new_error;
				matched = True;
				break;
		if not matched:
			print('  WARNING: no matching row in %s for p_xy = %d, p_t = %d, N = %d, M = %d, Ndt = %d' % (error_file, p_xy, p_t, N, M, Ndt));

		print('  H1 error (p_hiDOP = %d) = %.6e   [%.1fs]' % (p_hiDOP_new, new_error, time.time() - st));

		# Flush progress to disk after every file (not just at the end) so a
		# crash partway through a long run doesn't lose everything already
		# recomputed.
		writeErrorFile(error_file, header, rows);

	print('\nUpdated %s (previous values backed up to %s)' % (error_file, backup_file));
