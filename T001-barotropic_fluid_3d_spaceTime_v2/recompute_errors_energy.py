"""
Error of the saved MMS solutions in an energy norm derived from the Hamiltonian H = K + W (no potential energy: g = 0).

For the barotropic law p(J) = P_ref (rho_0/J)^gamma (+ const) the stored energy per reference volume is
    W(J) = P_ref rho_0^gamma J^(1 - gamma)/(gamma - 1)          (p = -W'(J); constants and terms linear in J drop out below)
and W is strictly convex (W'' = gamma P_ref rho_0^gamma J^(-gamma - 1) = K/J > 0). The error is measured with the relative
energy (Bregman divergence of H), plus an L2 term on phi itself so that the norm also sees the displacement:

    ||e||_E^2 = int_0^T int_Omega [ |phi_h - phi|^2  +  rho_0 |d_t phi_h - d_t phi|^2  +  2 D_W(J_h | J) ] dX dt
    D_W(J_h | J) = W(J_h) - W(J) - W'(J) (J_h - J)  >= 0,   = 1/2 (K/J) (J_h - J)^2 + O((J_h - J)^3)

i.e. phi in L2, its time derivative weighted with the density (kinetic energy) and J weighted with the bulk modulus
(internal energy). For gamma = 2 (the MMS case): D_W = P_ref rho_0^2 (J_h - J)^2 / (J^2 J_h). The curl part of grad phi, which
stores no energy in a barotropic fluid, is NOT in this norm (unlike the space-time H1 norm).

Every saved solution is re-evaluated with a high-order quadrature (p_hiDOP = max(p_xy, p_t) + 10); d_t phi_h = E10_t phi_h
(the stored u), J_h = det grad_X phi_h from E10_xy phi_h. The space-time H1 error is recomputed with the same rule for comparison.
Writes data/mms/convergence_errors_energy.txt (one row per run, split into the three contributions).

Usage (from the repo root): python3 T001-barotropic_fluid_3d_spaceTime_v2/recompute_errors_energy.py [n_workers]
"""
import os, sys, glob, re, time, pickle
import numpy as np
from multiprocessing import Pool
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [root, os.path.dirname(os.path.abspath(__file__))]
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime

data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data/mms')
out_file = os.path.join(data_dir, 'convergence_errors_energy.txt')
extra_quad = 10

def relEnergyW(Jh, J, C, gamma):
	"""Bregman divergence of W(J) = C J^(1-gamma)/(gamma-1) (gamma = 1: W = -C ln J)."""
	if gamma == 1: return C*(Jh/J - 1 - np.log(Jh/J))
	return C/(gamma - 1)*(Jh**(1 - gamma) - J**(1 - gamma)) + C*J**(-gamma)*(Jh - J)

def energyError(path):
	st = time.time()
	with open(path, 'rb') as f: soln = pickle.load(f)
	m0, c = soln.mesh, soln.case_defObj
	msh = mesh3dspaceTimeTransfinite(m0.X0, m0.X1, m0.T, m0.N, m0.M, m0.p_xy, m0.p_t, m0.Phi, m0.dPhi, m0.mapping_parms, max(m0.p_xy, m0.p_t) + extra_quad)
	msh.transfiniteMesh(); sem = SEM3DspaceTime(msh)
	psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP)
	psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP)
	E10xy, E10t = sem.E10_xy(), sem.E10_t()
	K = msh.N*msh.M
	X0 = sem.reconstruct(np.tile(msh.x[:, :, :, 0].reshape(K, -1, order = 'F').T, (msh.p_t + 1, 1)), psi0)
	Y0 = sem.reconstruct(np.tile(msh.y[:, :, :, 0].reshape(K, -1, order = 'F').T, (msh.p_t + 1, 1)), psi0)
	metric = msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]
	l2 = lambda f: sem.l2norm2(f, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric)
	rho0 = c.rho0Func(X0, Y0); Cw = c.P_ref*rho0**c.gamma

	phi_x, phi_y = soln.zeroForms['phi_x'], soln.zeroForms['phi_y']
	Ndt = phi_x.shape[-1] - 1
	e = dict(phi = 0., u = 0., J = 0., grad = 0.); minJh = np.inf
	for n in range(Ndt):
		Tn = n*msh.T + msh.t_hiDOP
		px, py = phi_x[:, :, n + 1], phi_y[:, :, n + 1]
		e['phi'] += l2(sem.reconstruct(px, psi0) - c.phi_x_exactFunc(X0, Y0, Tn)) + l2(sem.reconstruct(py, psi0) - c.phi_y_exactFunc(X0, Y0, Tn))
		ux, uy = sem.reconstruct(E10t@px, psi_t), sem.reconstruct(E10t@py, psi_t)
		e['u'] += l2(np.sqrt(rho0)*(ux - c.u_x_exactFunc(X0, Y0, Tn))) + l2(np.sqrt(rho0)*(uy - c.u_y_exactFunc(X0, Y0, Tn)))
		Dx, Dy = E10xy@px, E10xy@py
		Fh = [sem.reconstruct(Dx, psi_u), sem.reconstruct(Dx, psi_v), sem.reconstruct(Dy, psi_u), sem.reconstruct(Dy, psi_v)]
		F = [c.gradx_phi_x_exactFunc(X0, Y0, Tn), c.grady_phi_x_exactFunc(X0, Y0, Tn), c.gradx_phi_y_exactFunc(X0, Y0, Tn), c.grady_phi_y_exactFunc(X0, Y0, Tn)]
		Jh, J = Fh[0]*Fh[3] - Fh[1]*Fh[2], F[0]*F[3] - F[1]*F[2]
		minJh = min(minJh, Jh.min())
		e['J'] += np.einsum('Kxyt, Kxyt, x, y, t ->', 2*relEnergyW(Jh, J, Cw, c.gamma), metric, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP)
		e['grad'] += sum(l2(a - b) for a, b in zip(Fh, F))
	E = (e['phi'] + e['u'] + e['J'])**0.5
	H1 = (e['phi'] + e['u'] + e['grad'])**0.5
	return (msh.p_xy, msh.p_t, msh.N, msh.M, Ndt, 1/msh.N, msh.T, E, e['phi']**0.5, e['u']**0.5, e['J']**0.5, H1, minJh, time.time() - st)

if __name__ == '__main__':
	nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
	# the main series: Ndt = 10 N, p_t = p_xy, solved with p_hiDOP = p + 4 (the hiDOP25 files are a separate dt = h/100 study)
	files = [f for f in sorted(glob.glob(os.path.join(data_dir, 'soln_fluid_mms_*.pkl'))) if not f.endswith('hiDOP25.pkl')]
	files.sort(key = lambda f: os.path.getsize(f), reverse = True)			# largest first for load balance
	print('%d solutions, %d workers' % (len(files), nw), flush = True)
	rows = []
	with Pool(nw) as pool:
		for r in pool.imap_unordered(energyError, files):
			rows.append(r); print('p = %d  N = %2d  E = %.4e  (phi %.3e, u %.3e, J %.3e)  H1 = %.4e  min J_h = %.3f  [%.0f s]' % (r[0], r[2], r[7], r[8], r[9], r[10], r[11], r[12], r[13]), flush = True)
	rows.sort()
	with open(out_file, 'w') as f:
		f.write('# p_xy  p_t  N  M  Ndt  h  dt  energy_error  phi_L2  rho0_dtphi_L2  J_relEnergy  phi_H1_st_error  min_Jh  runtime_s  status\n')
		for r in rows: f.write('%d  %d  %d  %d  %d  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.8e  %.6f  %.1f  ok\n' % r)
	print('wrote', out_file)
