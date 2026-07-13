import numpy as np
from numeriX_spaceTime._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime.solution import Solution
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os
import pickle

# ==========================================================================
# ========================= Solver object ==================================
# ==========================================================================
class barotropicFuild3DSpaceTimeSolver():
	def __init__(self, N, M, Ndt, p_xy, p_t, k, case_defObj: caseSetup.setUpTemplate) -> None:
		self.case_defObj = case_defObj;
		self.p_xy = p_xy;
		self.p_t = p_t;
		self.p_hiDOP = p_xy + k;
		self.N = N;
		self.M = M;
		self.Ndt = Ndt;
		self.X0 = case_defObj.X0;
		self.X1 = case_defObj.X1;
		self.T = case_defObj.T;
		self.TFinal = self.Ndt*self.T;
		self.test_name = case_defObj.name;
		self.saveDir = './T004-viscous_barotropic_fluid_3d_spaceTime/data/%s'%(self.test_name);
		self.figAnimSaveDir = '%s/figs_anim'%self.saveDir;
		if not os.path.isdir(self.saveDir): os.makedirs(self.saveDir);
		if not os.path.isdir(self.figAnimSaveDir): os.makedirs(self.figAnimSaveDir);
		self.tol = 1e-10;
		self.max_iter = 30;
		self.iter_blend_factor = 0.3;
		self.anderson_depth = 4;
		self.anderson_reg = 0.;

	def assembleTopologicalOperators(self, sem: SEM3DspaceTime):
		E10xy = sem.E10_xy();
		E10_t = sem.E10_t();
		tEgamma0_loc_t = sem.tEgamma0_loc_t();
		Egamma0_loc_t = sem.Egamma0_loc();
		Egamma0_x, B_x = sem.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_x, BC_R = self.case_defObj.BC_R_x, BC_B = self.case_defObj.BC_B_x, BC_T = self.case_defObj.BC_T_x);
		Egamma0_y, B_y = sem.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_y, BC_R = self.case_defObj.BC_R_y, BC_B = self.case_defObj.BC_B_y, BC_T = self.case_defObj.BC_T_y);
		return E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, B_x, B_y;

	def assembleMetricOperators(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, rho0):
		M1_t = sem.massMatrix(1, weight = rho0, hiDOP = True);
		M1inv_t = sem.massMatrix(1, weight = rho0, inv = True, hiDOP = True);
		return M1_t, M1inv_t;

	def computeSourceTerms(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, fx, fy, test_func):
		source_x = sem.l2innerProduct(test_func, fx[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);
		source_y = sem.l2innerProduct(test_func, fy[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);
		return source_x, source_y;

	def HodgeTensor(self, basis_k, basis_l, P_W, wx, wy, wt, opt_path = 'greedy'):
		H = np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', basis_k, basis_l, P_W, wx, wy, wt, optimize = opt_path);
		return H;

	def detJacobianCalc(self, E10xy, phi_x, phi_y, sem: SEM3DspaceTime, psi_u, psi_v):
		D_phi_x = E10xy@phi_x;
		D_phi_y = E10xy@phi_y;

		Dx_phi_x_r = sem.reconstruct(D_phi_x, psi_u);
		Dy_phi_x_r = sem.reconstruct(D_phi_x, psi_v);
		Dx_phi_y_r = sem.reconstruct(D_phi_y, psi_u);
		Dy_phi_y_r = sem.reconstruct(D_phi_y, psi_v);

		det_J = Dx_phi_x_r*Dy_phi_y_r - Dx_phi_y_r*Dy_phi_x_r;
		return det_J;

	def computeVelocityGradient(self, E10_t, E10xy, phi_x, phi_y, sem: SEM3DspaceTime, psi_t_GLL, psi_u, psi_v):
		u_x = E10_t@phi_x;
		u_y = E10_t@phi_y;
		u_x_r_pointwise = sem.reconstruct(u_x, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;
		u_y_r_pointwise = sem.reconstruct(u_y, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;
	
		du_x = E10xy@u_x_r_pointwise;
		du_y = E10xy@u_y_r_pointwise;

		du_x_dx = sem.reconstruct(du_x, psi_u);
		du_x_dy = sem.reconstruct(du_x, psi_v);
	
		du_y_dx = sem.reconstruct(du_y, psi_u);
		du_y_dy = sem.reconstruct(du_y, psi_v);
	
		return du_x_dx, du_x_dy, du_y_dx, du_y_dy;

	def computeCauchyStressVisc(self, du_x_dx, du_x_dy, du_y_dx, du_y_dy):
		mu = self.case_defObj.mu;
		Lambda = self.case_defObj.Lambda;

		sigma_xx = 2*mu*du_x_dx + Lambda*(du_x_dx + du_y_dy);
		sigma_xy = mu*(du_x_dy + du_y_dx);
		sigma_yy = 2*mu*du_y_dy + Lambda*(du_x_dx + du_y_dy);

		return sigma_xx, sigma_xy, sigma_yy;
		
	def assembleGlobalSysF(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		n_elems = msh.N*msh.M;
		local_sys = []*n_elems;
		local_rhs = np.zeros((n_elems, self.size_local_sys));
		zeros_vec_pi_xy = np.zeros(2*msh.p_t*msh.nNodes_per_elem);

		for i in range(n_elems):
			DP_11 = E10xy.T@H_xy[i]@E10xy;
			DP_22 = E10xy.T@H_yx[i]@E10xy;

			DP_x_conservative = DP_11 - DP_22;
			DP_y_conservative = DP_22 - DP_11;

			D_xx_visc = -E10xy.T@H_xy_12[i]@E10xy + E10xy.T@H_yx_12[i]@E10xy;
			D_xy_visc = E10xy.T@H_xy_11[i]@E10xy - E10xy.T@H_yx_11[i]@E10xy;
			D_yx_visc = -E10xy.T@H_xy_22[i]@E10xy + E10xy.T@H_yx_22[i]@E10xy;
			D_yy_visc = E10xy.T@H_xy_12[i]@E10xy - E10xy.T@H_yx_12[i]@E10xy;

			D_xx = D_xx_visc;
			D_xy = DP_x_conservative + D_xy_visc;
			D_yx = DP_y_conservative + D_yx_visc;
			D_yy = D_yy_visc;

			local_sys_i = sp.bmat([[M1inv_t[i], None, -E10_t, None, None, None], \
									[None, M1inv_t[i], None, -E10_t, None, None], \
									[E10_t.T, None, D_xx, D_xy, tEgamma0_loc_t, None], \
									[None, E10_t.T, D_yx, D_yy, None, tEgamma0_loc_t], \
									[None, None, Egamma0_loc_t, None, None, None], \
									[None, None, None, Egamma0_loc_t, None, None]], format = 'csr');
			local_sys.append(local_sys_i);

			local_rhs[i, ...] = np.concatenate((zeros_vec_pi_xy, pi_x[:, i] + source_x[i, ...].flatten() + traction_x[:, i], pi_y[:, i] + source_y[i, ...].flatten() + traction_y[:, i], phi_x[:, i], phi_y[:, i]));
		
		global_sys = sp.block_diag(local_sys, format = 'csr');
		global_rhs = local_rhs.flatten();

		if Egamma0_x.shape[0] == 0:
			return global_sys, global_rhs;

		sys = sp.bmat([[global_sys, Egamma0_x.T, Egamma0_y.T], \
					[Egamma0_x, None, None], \
					[Egamma0_y, None, None]], format = 'csr');
		
		F = np.concatenate((global_rhs, Bc_x, Bc_y));

		return sys, F;

	def computeConservation(self, sys, F, SOLN, solution, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, E10_t, psi_u, psi_v, psi_t_GLL):
		main_block_size = (self.size_local_sys)*msh.N*msh.M;
		f = F[:main_block_size].reshape(-1, msh.N*msh.M, order = 'F');
		
		linear_momentum_x_error = np.sum(solution[self.idx_pi_x, :]) - np.sum(f[self.idx_phi_x, :]);
		linear_momentum_y_error = np.sum(solution[self.idx_pi_y, :]) - np.sum(f[self.idx_phi_y, :]);

		angular_momentum_error = np.sum(solution[self.idx_pi_x, :]*solution[self.idx_phi_y, :][msh.nNodes_per_elem:, :] - solution[self.idx_pi_y, :]*solution[self.idx_phi_x, ...][msh.nNodes_per_elem:, :]) - (solution[self.idx_phi_y, :].flatten()@f[self.idx_phi_x, :].flatten() + solution[self.idx_phi_x, :].flatten()@f[self.idx_phi_y, :].flatten());

		u_x = E10_t@solution[self.idx_phi_x, :];
		u_y = E10_t@solution[self.idx_phi_y, :];
		u_x_r_pointwise = sem.reconstruct(u_x, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;
		u_y_r_pointwise = sem.reconstruct(u_y, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;

		test_vec = np.zeros_like(solution);
		test_vec[self.idx_phi_x, :] = u_x_r_pointwise;
		test_vec[self.idx_phi_y, :] = u_y_r_pointwise;
		TEST_VEC = np.zeros_like(SOLN);
		TEST_VEC[:main_block_size] = test_vec.flatten();

		energy_error = TEST_VEC@sys@SOLN - TEST_VEC@F;

		return np.abs(linear_momentum_x_error), np.abs(linear_momentum_y_error), np.abs(angular_momentum_error), np.abs(energy_error);


	def _anderson_accelerate(self, g_history, f_history):
		q = len(f_history)
		if q == 0:
			return g_history[-1]
		F = np.column_stack(f_history)
		G = F.T@F
		K = np.empty((q + 1, q + 1))
		K[:q, :q] = G + self.anderson_reg*np.eye(q)
		K[:q, q] = 1.0
		K[q, :q] = 1.0
		K[q, q] = 0.0
		rhs = np.zeros(q + 1)
		rhs[q] = 1.0
		alpha = np.linalg.solve(K, rhs)[:q]
		X = np.column_stack(g_history)
		return X@alpha

	def main(self, saveSoln = False, plotOn = True, savePlots = False):
		msh = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi, self.case_defObj.dPhi, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem = SEM3DspaceTime(msh);
		soln = Solution(msh, sem, self.case_defObj);
		msh.transfiniteMesh();
		msh.plotMesh();
		# plt.show();

		# Local index slices for the different types of DoFs
		self.idx_pi_x_st = slice(0, msh.p_t*msh.nNodes_per_elem);
		self.idx_pi_y_st = slice(self.idx_pi_x_st.stop, self.idx_pi_x_st.stop + msh.p_t*msh.nNodes_per_elem);
		self.idx_phi_x = slice(self.idx_pi_y_st.stop, self.idx_pi_y_st.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
		self.idx_phi_y = slice(self.idx_phi_x.stop, self.idx_phi_x.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
		self.idx_pi_x = slice(self.idx_phi_y.stop, self.idx_phi_y.stop + msh.nNodes_per_elem);
		self.idx_pi_y = slice(self.idx_pi_x.stop, self.idx_pi_x.stop + msh.nNodes_per_elem);
		self.size_local_sys = self.idx_pi_y.stop;

		# Get mimetic topological operators
		E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, B_x, B_y = self.assembleTopologicalOperators(sem);
		idx_gammas = Egamma0_x.shape[0] + Egamma0_y.shape[0];

		# Get initial coniditons and mimetic metric dependent operators
		psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		_, _, psi_t_GLL = sem.k_formBasis(1, msh.xi, msh.eta, msh.tau);

		phi_x0, phi_y0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1)), np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
		rho0 = self.case_defObj.rho0Func(sem.reconstruct(phi_x0, psi0), sem.reconstruct(phi_y0, psi0));
		det_J0 = self.detJacobianCalc(E10xy, phi_x0, phi_y0, sem, psi_u, psi_v);

		M1_t, M1inv_t = self.assembleMetricOperators(msh, sem, rho0);
		# Needs fixing for general initial conditions
		# pi_x0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_x0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		# pi_y0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_y0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		gravity_source_x, gravity_source_y = self.computeSourceTerms(msh, sem, rho0*self.case_defObj.gravity_x, rho0*self.case_defObj.gravity_y, psi0);

		pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u, psi_v, det_J0, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, optimize = 'optimal')[0];

		# Initialise gobal solution vector
		P_ref = self.case_defObj.P_ref;
		gamma = self.case_defObj.gamma;
		P_ambient = self.case_defObj.P_ambient - P_ref*rho0**gamma;

		phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
		phi_x[:, :, 0] = phi_x0;
		phi_y[:, :, 0] = phi_y0;
		pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
		# pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0[:msh.nNodes_per_elem, :];
		# pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0[:msh.nNodes_per_elem, :];
		u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
		pressure_r = np.zeros((Ndt + 1, *det_J0.shape));
		pressure_r[0, ...] = P_ref*(rho0/det_J0)**gamma;
		rho_r = np.zeros((Ndt + 1, *det_J0.shape));
		rho_r[0, ...] = rho0/det_J0;
		inital_mass = np.einsum('Kxyt, x, y, t ->', rho_r[0, ...]*det_J0*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);
		mass_error, linear_momentum_x_error, linear_momentum_y_error, angular_momentum_error, energy_error = np.zeros(Ndt), np.zeros(Ndt), np.zeros(Ndt), np.zeros(Ndt), np.zeros(Ndt);
		main_block_size = (self.size_local_sys)*msh.N*msh.M;
		SOLN = np.zeros(main_block_size + idx_gammas);

		left_elem_idx = np.arange(0, msh.N*msh.M, msh.N);
		left_node_idx = np.arange(0, msh.nNodes_per_elem*msh.p_t, msh.p_xy + 1);
		right_elem_idx = np.arange(msh.N - 1, msh.N*msh.M, msh.N);
		right_node_idx = np.arange(msh.p_xy, msh.nNodes_per_elem*msh.p_t, msh.p_xy + 1);
		bottom_elem_idx = np.arange(0, msh.N, 1);
		bottom_node_idx = (np.arange(msh.p_t)[:, None]*msh.nNodes_per_elem + np.arange(0, msh.p_xy + 1, 1)).ravel();
		top_elem_idx = np.arange(msh.N*(msh.M - 1), msh.N*msh.M, 1);
		top_node_idx = (np.arange(msh.p_t)[:, None]*msh.nNodes_per_elem + np.arange(msh.p_xy*(msh.p_xy + 1), msh.nNodes_per_elem, 1)).ravel();

		# Start time march
		for t_idx in range(self.Ndt):
			iteration = 0;
			resd = 1;
			anderson_g = []
			anderson_f = []
			c_x = np.zeros(1);
			c_y = np.zeros(1);
			traction_x = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M));
			traction_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M));
			if self.case_defObj.BC_L_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_L_Func(msh.y[left_elem_idx, 0, :-1, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_x_L_Func(msh.y[left_elem_idx[-1], 0, -1, :], t_idx*msh.T + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
			elif self.case_defObj.BC_L_x == 'natural-traction':
				traction_x[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_x_L_Func(msh.y[left_elem_idx, 0, :, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_R_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_R_Func(msh.y[right_elem_idx, -1, :-1, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_x_R_Func(msh.y[right_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_R_x == 'natural-traction':
				traction_x[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_x_R_Func(msh.y[right_elem_idx, -1, :, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_B_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_B_Func(msh.x[bottom_elem_idx, :-1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_x_B_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
				# c_x = np.concatenate((c_x, self.case_defObj.u_x_B_Func(msh.x[bottom_elem_idx, 1:-1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, 1:-1, 0, :]).flatten()));
			elif self.case_defObj.BC_B_x == 'natural-traction':
				traction_x[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_x_B_Func(msh.x[bottom_elem_idx, :, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_T_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_T_Func(msh.x[top_elem_idx, :-1, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_x_T_Func(msh.x[top_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_T_x == 'natural-traction':
				traction_x[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_x_T_Func(msh.x[top_elem_idx, :, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

			if self.case_defObj.BC_L_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_L_Func(msh.y[left_elem_idx, 0, :-1, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_y_L_Func(msh.y[left_elem_idx[-1], 0, -1, :], t_idx*msh.T + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
			elif self.case_defObj.BC_L_y == 'natural-traction':
				traction_y[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_y_L_Func(msh.y[left_elem_idx, 0, :, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(left_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_R_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_R_Func(msh.y[right_elem_idx, -1, :-1, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_y_R_Func(msh.y[right_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_R_y == 'natural-traction':
				traction_y[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_y_R_Func(msh.y[right_elem_idx, -1, :, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_B_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_B_Func(msh.x[bottom_elem_idx, :-1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_y_B_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
			elif self.case_defObj.BC_B_y == 'natural-traction':
				traction_y[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_y_B_Func(msh.x[bottom_elem_idx, :, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_T_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_T_Func(msh.x[top_elem_idx, :-1, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_y_T_Func(msh.x[top_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_T_y == 'natural-traction':
				traction_y[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_y_T_Func(msh.x[top_elem_idx, :, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

			Bc_x = B_x@c_x;
			Bc_y = B_y@c_y;

			phi_x_new, phi_y_new = phi_x[:, :, t_idx].copy(), phi_y[:, :, t_idx].copy();
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;
				P_W = P_ref*((rho0/det_J0)**gamma) + P_ambient;
				du_x_dx, du_x_dy, du_y_dx, du_y_dy = self.computeVelocityGradient(E10_t, E10xy, phi_x_new, phi_y_new, sem, psi_t_GLL, psi_u, psi_v);
				sigma11, sigma12, sigma22 = self.computeCauchyStressVisc(du_x_dx, du_x_dy, du_y_dx, du_y_dy);

				# Pressure Hodge matrices
				H_xy = self.HodgeTensor(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx = self.HodgeTensor(psi_v, psi_u, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				# Viscous stress Hodge matrices
				H_xy_11 = -self.HodgeTensor(psi_u, psi_v, sigma11*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12 = -self.HodgeTensor(psi_u, psi_v, sigma12*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22 = -self.HodgeTensor(psi_u, psi_v, sigma22*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11 = -self.HodgeTensor(psi_v, psi_u, sigma11*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_12 = -self.HodgeTensor(psi_v, psi_u, sigma12*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_22 = -self.HodgeTensor(psi_v, psi_u, sigma22*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);

				sys, rhs = self.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx], gravity_source_x, gravity_source_y, traction_x, traction_y);

				SOLN_candidate = la.spsolve(sys, rhs)
				anderson_g.append(SOLN_candidate)
				anderson_f.append(SOLN_candidate - SOLN)
				if len(anderson_g) > self.anderson_depth:
					anderson_g.pop(0)
					anderson_f.pop(0)

				if len(anderson_g) == 1:
					SOLN = SOLN_candidate
				else:
					SOLN = self._anderson_accelerate(anderson_g, anderson_f)
				# SOLN = la.spsolve(sys, F);
				
				solution = SOLN[:main_block_size].reshape(-1, msh.N*msh.M, order = 'F');

				phi_x_new = solution[self.idx_phi_x, :];
				phi_y_new = solution[self.idx_phi_y, :];

				det_J_new = self.detJacobianCalc(E10xy, phi_x_new, phi_y_new, sem, psi_u, psi_v);

				resd = np.linalg.norm(det_J_new - det_J0);
				det_J0 = det_J_new.copy();
				print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');
			
			if np.isnan(resd):
				print("\nNaN detected in residual. Stopping simulation.")
				break;

			pi_x[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_x, :].copy();
			pi_y[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_y, :].copy();
			phi_x[:, :, t_idx + 1] = solution[self.idx_phi_x, :].copy();
			phi_y[:, :, t_idx + 1] = solution[self.idx_phi_y, :].copy();
			u_x[:, :, t_idx + 1] = E10_t@phi_x[:, :, t_idx + 1];
			u_y[:, :, t_idx + 1] = E10_t@phi_y[:, :, t_idx + 1];
			pressure_r[t_idx + 1, ...] = P_ref*((rho0/det_J_new)**gamma);
			rho_r[t_idx + 1, ...] = rho0/det_J_new;
			mass_error[t_idx] = (np.einsum('Kxyt, x, y, t ->', rho_r[t_idx + 1, ...]*det_J0*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP));
			linear_momentum_x_error[t_idx], linear_momentum_y_error[t_idx], angular_momentum_error[t_idx], energy_error[t_idx] = self.computeConservation(sys, rhs, SOLN, solution, msh, sem, E10_t, psi_u, psi_v, psi_t_GLL);

		print('\n');

		soln.twoForms['pi_x'] = pi_x;
		soln.twoForms['pi_y'] = pi_y;
		soln.zeroForms['phi_x'] = phi_x;
		soln.zeroForms['phi_y'] = phi_y;
		soln.oneForms['u_x'] = u_x;
		soln.oneForms['u_y'] = u_y;
		soln.zeroForms_r['pressure'] = pressure_r;
		soln.zeroForms_r['rho'] = rho_r;
		soln.conserved_qunatities['mass'] = mass_error;
		soln.conserved_qunatities['linear_momentum_x'] = linear_momentum_x_error;
		soln.conserved_qunatities['linear_momentum_y'] = linear_momentum_y_error;
		soln.conserved_qunatities['angular_momentum'] = angular_momentum_error;
		soln.conserved_qunatities['energy'] = energy_error;

		if saveSoln:
			with open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
		
		if plotOn:
			self.postPlot(soln, savePlots = savePlots, conservation_error = True);
		return soln;

	def conservationError(self, soln, savePlots = False, savename = ''):
		t = self.case_defObj.T*np.arange(self.Ndt);
		fig = plt.figure(figsize = (9, 8));
		ax0 = fig.add_subplot(511);
		ax1 = fig.add_subplot(512);
		ax2 = fig.add_subplot(513);
		ax3 = fig.add_subplot(514);
		ax4 = fig.add_subplot(515);
		ax0.tick_params(axis = 'x', labelbottom = False);
		ax1.tick_params(axis = 'x', labelbottom = False);
		ax2.tick_params(axis = 'x', labelbottom = False);
		ax3.tick_params(axis = 'x', labelbottom = False);
		# ax3 = fig.add_subplot(311);
		axs = [ax0, ax1, ax2, ax3, ax4];
		ax4.set_xlabel(r'$t$');
		ax0.plot(t, soln.conserved_qunatities['mass'], markersize = 0, color = 'C0', linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \rho \: \mathrm{d} \Omega \right| $');
		ax1.plot(t, soln.conserved_qunatities['linear_momentum_x'], markersize = 0, color = 'C1',linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \pi_x \big|_{t^{n + 1}} - \pi_x \big|_{t^n} \: \mathrm{d} \Omega \right| $');
		ax2.plot(t, soln.conserved_qunatities['linear_momentum_y'], markersize = 0, color = 'C3', linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \pi_y \big|_{t^{n + 1}} - \pi_y \big|_{t^n} \: \mathrm{d} \Omega \right|$');
		ax3.plot(t, soln.conserved_qunatities['angular_momentum'], markersize = 0, color = 'C4',linewidth = 1., label = r'$\displaystyle  \left| \int_{\Omega} \zeta \big|_{t^{n + 1}} - \zeta \big|_{t^n} \: \mathrm{d} \Omega \right|$');
		ax4.plot(t, soln.conserved_qunatities['energy'], markersize = 0, color = 'C5',linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} (\mathcal{K} + \mathcal{W}) \big|_{t^{n + 1}} - (\mathcal{K} + \mathcal{W}) \big|_{t^{n}}  \: \mathrm{d} \Omega \right| $');
		# ax0.set_yscale('log');
		ax1.set_yscale('log');
		ax2.set_yscale('log');
		ax3.set_yscale('log');
		ax4.set_yscale('log');
		# ax0.set_ylim([1e-18, 1e-14]);
		ax1.set_ylim([1e-18, 1e-14]);
		ax2.set_ylim([1e-18, 1e-14]);
		ax3.set_ylim([1e-16, 1e-12]);
		ax4.set_ylim([1e-18, 1e-14]);
		ax0.grid(True);
		ax1.grid(True);
		ax2.grid(True);
		ax3.grid(True);
		ax4.grid(True);
		ax0.minorticks_on();
		ax1.minorticks_on();
		ax2.minorticks_on();
		ax3.minorticks_on();
		ax4.minorticks_on();
		ax0.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
		ax1.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
		ax2.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
		ax3.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
		ax4.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
		# ax0.legend(bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left',
		# 			ncol = 3, mode = 'expand', borderaxespad = 0., handletextpad = 0.5);
		handles, labels = [], [];
		for ax in axs:
			h, l = ax.get_legend_handles_labels();
			handles += h;
			labels += l;

		# Global legend
		ax0.legend(handles, labels, bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left', ncol = 3, mode = 'expand', borderaxespad = 0., handletextpad = 0.5);
		if (savePlots): fig.savefig('%s_consrvation_error.pdf'%(savename));
		plt.show();
		return 0;
	
	def postPlot(self, soln: Solution, savePlots = False, skip_frames = 1, conservation_error = False):
		msh = soln.mesh;
		sem = SEM3DspaceTime(msh);
		psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		_, _, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

		phi_x_r = sem.reconstruct(soln.zeroForms['phi_x'][..., ::skip_frames], psi0);
		phi_y_r = sem.reconstruct(soln.zeroForms['phi_y'][..., ::skip_frames], psi0);
		u_x_r = sem.reconstruct(soln.oneForms['u_x'][..., ::skip_frames], psi_t);
		u_y_r = sem.reconstruct(soln.oneForms['u_y'][..., ::skip_frames], psi_t);
		pressure_r = soln.zeroForms_r['pressure'][..., ::skip_frames];
		rho_r = soln.zeroForms_r['rho'][..., ::skip_frames];

		x_max = np.max(phi_x_r);
		x_min = np.min(phi_x_r);
		y_max = np.max(phi_y_r);
		y_min = np.min(phi_y_r);

		if conservation_error:
			self.conservationError(soln, savePlots = savePlots, savename = '%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pdf'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP));
		
		# ============================================================================
		# Animation of the Flowmap
		# ============================================================================
		from matplotlib.animation import FuncAnimation

		# fig = plt.figure(figsize = (6, 18));
		fig = plt.figure();
		ax = fig.add_subplot(111);

		ax.set_xlim(x_min - 0.05, x_max + 0.05);
		ax.set_ylim(y_min - 0.05, y_max + 0.05);
		ax.set_aspect('equal');
		ax.set_xlabel(r'$x$');
		ax.set_ylabel(r'$y$');

		# Time text
		time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);
		pressure_levels = np.linspace(0.8, 1.2, 20);
		rho_levels = np.linspace(1.0, 5.0, 8);

		def update_frame(frame):
			"""Update animation frame."""
			t_idx = frame

			# Get current and reference positions
			x_curr = phi_x_r[t_idx, :, :, :, -1];
			y_curr = phi_y_r[t_idx, :, :, :, -1];
			u_x_curr = u_x_r[t_idx, :, :, :, -1];
			u_y_curr = u_y_r[t_idx, :, :, :, -1];
			u_y_curr = u_y_r[t_idx, :, :, :, -1];
			pressure_r_curr = pressure_r[t_idx, :, :, :, -1];
			rho_r_curr = rho_r[t_idx, :, :, :, -1];

			u_mag = np.sqrt(u_x_curr**2 + u_y_curr**2);
			# Clear axes for redraw
			ax.clear();

			# Plot 1: Current flowmap positions
			ax.contourf(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(pressure_r_curr), cmap = 'inferno', levels = pressure_levels, alpha = 0.8, extend = 'both');
			# ax.contourf(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.scatter(x_curr, y_curr, s = 15, c = u_mag, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
			ax.quiver(x_curr.flatten(), y_curr.flatten(), u_x_curr.flatten(), u_y_curr.flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 10);
			ax.set_xlim(x_min - 0.05, x_max + 0.05);
			ax.set_ylim(y_min - 0.05, y_max + 0.05);
			ax.set_aspect('equal');
			ax.set_xlabel(r'$x$');
			ax.set_ylabel(r'$y$');

			# Update time text
			current_time = t_idx*self.T;
			time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

			return fig,

		# Create animation
		print("Creating flowmap animation...")
		anim = FuncAnimation(fig, update_frame, frames = phi_x_r.shape[0], interval = 50, repeat = True);
		if savePlots: anim.save('%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 40, dpi = 300, writer = 'ffmpeg');

		plt.show()

if __name__ == '__main__':
	# Number of elements
	N = 6;
	M = 3;
	Ndt = 700;
	# Polynomial degree
	p_xy = 3;
	p_t = 1;
	k = 4;
	case_defObj = caseSetup.Couette_oscillating();
	solver = barotropicFuild3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	solver.main(saveSoln = 0, plotOn = 1, savePlots = 1);

	# soln = pickle.load(open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# solver.postPlot(soln, savePlots = False);
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T001-barotropic_fluid_3d_spaceTime/barotropic_flow_profile.prof');
	