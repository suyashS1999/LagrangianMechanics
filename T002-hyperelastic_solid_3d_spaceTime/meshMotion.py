import numpy as np
from numeriX_spaceTime._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime._3d_spaceTime.mimeticSEM import SEM3DspaceTime
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os

# ==========================================================================
# ========================= Solver object ==================================
# ==========================================================================
class hyperelasticSolid3DSpaceTimeSolver():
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
		self.saveDir = './T002-hyperelastic_solid_3d_spaceTime/data/%s'%(self.test_name);
		self.figAnimSaveDir = '%s/figs_anim'%self.saveDir;
		if not os.path.isdir(self.saveDir): os.makedirs(self.saveDir);
		if not os.path.isdir(self.figAnimSaveDir): os.makedirs(self.figAnimSaveDir);
		self.tol = 1e-10;
		self.max_iter = 30;
		self.iter_blend_factor = 0.;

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

	def right_cauchy_green(self, F11, F12, F21, F22):
		C11 = F11**2 + F21**2;
		C12 = F11*F12 + F21*F22;
		C22 = F12**2 + F22**2;
		return C11, C12, C22;

	def green_lagrange_strain(self, C11, C12, C22):
		E11 = 0.5*(C11 - 1);
		E12 = 0.5*C12;
		E22 = 0.5*(C22 - 1);
		return E11, E12, E22;

	def second_piola_kirchoff(self, C11, C12, C22):
		E11, E12, E22 = self.green_lagrange_strain(C11, C12, C22);
		trE = E11 + E22;

		S11 = self.case_defObj.Lambda*trE + 2*self.case_defObj.mu*E11;
		S12 = 2*self.case_defObj.mu*E12;
		S22 = self.case_defObj.Lambda*trE + 2*self.case_defObj.mu*E22;
		return S11, S12, S22;

	def cauchy_stress(self, F11, F12, F21, F22):
		C11, C12, C22 = self.right_cauchy_green(F11, F12, F21, F22);
		S11, S12, S22 = self.second_piola_kirchoff(C11, C12, C22);

		det_F = self.detJacobian(F11, F12, F21, F22);
		sigma11 = (F11*(S11*F11 + S12*F12) + F12*(S12*F11 + S22*F12))/det_F;
		sigma12 = (F11*(S11*F21 + S12*F22) + F12*(S12*F21 + S22*F22))/det_F;
		sigma22 = (F21*(S11*F21 + S12*F22) + F22*(S12*F21 + S22*F22))/det_F;
		return sigma11, sigma12, sigma22;

	def detJacobian(self, F11, F12, F21, F22):
		det_J = F11*F22 - F12*F21;
		return det_J;

	def getF(self, E10xy, phi_x, phi_y, sem: SEM3DspaceTime, psi_u, psi_v):
		D_phi_x = E10xy@phi_x;
		D_phi_y = E10xy@phi_y;

		F11 = sem.reconstruct(D_phi_x, psi_u);
		F12 = sem.reconstruct(D_phi_x, psi_v);
		F21 = sem.reconstruct(D_phi_y, psi_u);
		F22 = sem.reconstruct(D_phi_y, psi_v);
		return F11, F12, F21, F22;

	def HodgeTensor(self, basis_k, basis_l, stress_tensor_ij, wx, wy, wt, opt_path = 'greedy'):
		H = np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', basis_k, basis_l, stress_tensor_ij, wx, wy, wt, optimize = opt_path);
		return H;

	def assembleGlobalSysF(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		n_elems = msh.N*msh.M;
		local_sys = []*n_elems;
		local_rhs = np.zeros((n_elems, self.size_local_sys));
		zeros_vec_pi_xy = np.zeros(2*msh.p_t*msh.nNodes_per_elem);

		for i in range(n_elems):
			D_xx = -E10xy.T@H_xy_12[i]@E10xy + E10xy.T@H_yx_12[i]@E10xy;
			D_xy = E10xy.T@H_xy_11[i]@E10xy - E10xy.T@H_yx_11[i]@E10xy;
			D_yx = -E10xy.T@H_xy_22[i]@E10xy + E10xy.T@H_yx_22[i]@E10xy;
			D_yy = E10xy.T@H_xy_12[i]@E10xy - E10xy.T@H_yx_12[i]@E10xy;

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


	def main(self, plotOn = True):
		msh = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi, self.case_defObj.dPhi, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem = SEM3DspaceTime(msh);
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

		phi_x0, phi_y0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1)), np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
		rho0 = self.case_defObj.rho0Func(sem.reconstruct(phi_x0, psi0), sem.reconstruct(phi_y0, psi0));
		F11, F12, F21, F22 = self.getF(E10xy, phi_x0, phi_y0, sem, psi_u, psi_v);
		det_J0 = self.detJacobian(F11, F12, F21, F22);
		sigma11, sigma12, sigma22 = self.cauchy_stress(F11, F12, F21, F22);

		M1_t, M1inv_t = self.assembleMetricOperators(msh, sem, rho0);
		# Needs fixing for general initial conditions
		# pi_x0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_x0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		# pi_y0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_y0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		gravity_source_x, gravity_source_y = self.computeSourceTerms(msh, sem, rho0*self.case_defObj.gravity_x, rho0*self.case_defObj.gravity_y, psi0);

		pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u, psi_v, det_J0, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, optimize = 'optimal')[0];

		# Initialise gobal solution vector

		phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		dphi_x, dphi_y = np.zeros(((msh.p_t + 1)*msh.nEdges_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nEdges_per_elem, msh.N*msh.M, self.Ndt + 1));
		phi_x[:, :, 0] = phi_x0;
		phi_y[:, :, 0] = phi_y0;
		dphi_x[:, :, 0] = E10xy@phi_x[:, :, 0];
		dphi_y[:, :, 0] = E10xy@phi_y[:, :, 0];
		pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		# pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0;
		# pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0;
		u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));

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
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;

				H_xy_11 = -self.HodgeTensor(psi_u, psi_v, sigma11*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12 = -self.HodgeTensor(psi_u, psi_v, sigma12*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22 = -self.HodgeTensor(psi_u, psi_v, sigma22*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11 = -self.HodgeTensor(psi_v, psi_u, sigma11*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_12 = -self.HodgeTensor(psi_v, psi_u, sigma12*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_22 = -self.HodgeTensor(psi_v, psi_u, sigma22*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);

				sys, F = self.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx], gravity_source_x, gravity_source_y, traction_x, traction_y);

				SOLN += la.spsolve(sys, F - sys@SOLN);

				solution = SOLN[:main_block_size].reshape(-1, msh.N*msh.M, order = 'F');

				phi_x_new = (1 - self.iter_blend_factor)*solution[self.idx_phi_x, :] + self.iter_blend_factor*phi_x_new if iteration > 1 else solution[self.idx_phi_x, :];
				phi_y_new = (1 - self.iter_blend_factor)*solution[self.idx_phi_y, :] + self.iter_blend_factor*phi_y_new if iteration > 1 else solution[self.idx_phi_y, :];

				F11_new, F12_new, F21_new, F22_new = self.getF(E10xy, phi_x_new, phi_y_new, sem, psi_u, psi_v);
				det_J_new = self.detJacobian(F11_new, F12_new, F21_new, F22_new);
				sigma11, sigma12, sigma22 = self.cauchy_stress(F11_new, F12_new, F21_new, F22_new);

				resd = np.linalg.norm(det_J_new - det_J0);
				det_J0 = det_J_new.copy();
				print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');

			pi_x[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_x, :].copy();
			pi_y[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_y, :].copy();
			phi_x[:, :, t_idx + 1] = solution[self.idx_phi_x, :].copy();
			phi_y[:, :, t_idx + 1] = solution[self.idx_phi_y, :].copy();
			dphi_x[:, :, t_idx + 1] = E10xy@phi_x[:, :, t_idx + 1];
			dphi_y[:, :, t_idx + 1] = E10xy@phi_y[:, :, t_idx + 1];
			u_x[:, :, t_idx + 1] = E10_t@phi_x[:, :, t_idx + 1];
			u_y[:, :, t_idx + 1] = E10_t@phi_y[:, :, t_idx + 1];

		print('\n');

		def Phi(xi, eta, _, __, ___, ____, tau, t_idx, i, j):
			xi_ = xi[0, :];
			eta_ = eta[:, 0];
			basis = sem.basisEval(0, xi_, eta_, tau);
			x = sem.reconstruct(phi_x[:, i + j*msh.N, t_idx, np.newaxis], basis[np.newaxis, :]).reshape(xi.shape).T;
			y = sem.reconstruct(phi_y[:, i + j*msh.N, t_idx, np.newaxis], basis[np.newaxis, :]).reshape(xi.shape).T;
			return x, y;
	
		def dPhi(xi, eta, _, __, ___, ____, tau, t_idx, i, j):
			xi_ = xi[0, :];
			eta_ = eta[:, 0];
			basis_u, basis_v, _ = sem.basisEval(1, xi_, eta_, tau);
			XI, ETA, TAU = np.meshgrid(xi_, eta_, tau, indexing = 'ij');
			J = np.zeros((5, *XI.shape));
			contraVar_metric = np.zeros((3, *XI.shape));
			J[:, ...] = msh.get_J(XI, ETA, TAU, i, j);
			contraVar_metric[...] = msh.get_contraVar_metric(J);
			psi_u = np.vstack(((J[0, ...]*contraVar_metric[0, ...] + J[1, ...]*contraVar_metric[1, ...])*basis_u, (J[0, ...]*contraVar_metric[1, ...] + J[1, ...]*contraVar_metric[2, ...])*basis_v));
			psi_v = np.vstack(((J[2, ...]*contraVar_metric[0, ...] + J[3, ...]*contraVar_metric[1, ...])*basis_u, (J[2, ...]*contraVar_metric[1, ...] + J[3, ...]*contraVar_metric[2, ...])*basis_v));
			dx_xi = J[0, :, :, 0].T*sem.reconstruct(dphi_x[:, i + j*msh.N, t_idx, np.newaxis], psi_u[np.newaxis, :]).reshape(xi.shape).T;
			dx_eta = J[1, :, :, 0].T*sem.reconstruct(dphi_x[:, i + j*msh.N, t_idx, np.newaxis], psi_v[np.newaxis, :]).reshape(xi.shape).T;
			dy_xi = J[2, :, :, 0].T*sem.reconstruct(dphi_y[:, i + j*msh.N, t_idx, np.newaxis], psi_u[np.newaxis, :]).reshape(xi.shape).T;
			dy_eta = J[3, :, :, 0].T*sem.reconstruct(dphi_y[:, i + j*msh.N, t_idx, np.newaxis], psi_v[np.newaxis, :]).reshape(xi.shape).T;
			return dx_xi, dx_eta, dy_xi, dy_eta;
	
		def meshVelocity(xi, eta, tau, t_idx):
			_, _, psi_t = sem.k_formBasis(1, xi, eta, tau);
			mesh_u_x = sem.reconstruct(u_x[..., t_idx], psi_t);
			mesh_u_y = sem.reconstruct(u_y[..., t_idx], psi_t);
			return mesh_u_x, mesh_u_y;

		if plotOn:
			phi_x_r = sem.reconstruct(phi_x, psi0);
			phi_y_r = sem.reconstruct(phi_y, psi0);
			u_x_r = sem.reconstruct(u_x, psi_t);
			u_y_r = sem.reconstruct(u_y, psi_t);
			# ============================================================================
			# Animation of the Flowmap
			# ============================================================================
			from matplotlib.animation import FuncAnimation

			x_max = np.max(phi_x_r);
			x_min = np.min(phi_x_r);
			y_max = np.max(phi_y_r);
			y_min = np.min(phi_y_r);

			fig = plt.figure();
			ax = fig.add_subplot(111);

			ax.set_xlim(x_min - 0.05, x_max + 0.05);
			ax.set_ylim(y_min - 0.05, y_max + 0.05);
			ax.set_aspect('equal');
			ax.set_xlabel(r'$x$');
			ax.set_ylabel(r'$y$');

			# Time text
			time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);

			def update_frame(frame):
				"""Update animation frame."""
				t_idx = frame

				# Get current and reference positions
				x_curr = phi_x_r[t_idx, :, :, :, -1];
				y_curr = phi_y_r[t_idx, :, :, :, -1];
				u_x_curr = u_x_r[t_idx, :, :, :, -1];
				u_y_curr = u_y_r[t_idx, :, :, :, -1];
				u_y_curr = u_y_r[t_idx, :, :, :, -1];
				x_grid = msh.gridit(x_curr);
				y_grid = msh.gridit(y_curr);
				# rho_r_curr = rho_r[t_idx, :, :, :, -1];

				u_mag = np.sqrt(u_x_curr**2 + u_y_curr**2);
				# Clear axes for redraw
				ax.clear();

				# Plot 1: Current flowmap positions
				ax.scatter(x_curr, y_curr, s = 15, c = u_mag, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
				nx, ny = x_grid.shape
				# Lines in xi-direction
				for j in range(ny):
					ax.plot(
						x_grid[:, j],
						y_grid[:, j],
						color='black',
						linewidth=0.5,
						alpha=0.7
					)

				# Lines in eta-direction
				for i in range(nx):
					ax.plot(
						x_grid[i, :],
						y_grid[i, :],
						color='black',
						linewidth=0.5,
						alpha=0.7
					)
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
			anim = FuncAnimation(fig, update_frame, frames = self.Ndt, interval = self.T/1000, repeat = True);
			anim.save('./%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 1/self.T, dpi = 300, writer = 'ffmpeg');

			plt.show();
		
		return Phi, dPhi, meshVelocity;



if __name__ == '__main__':
	# Number of elements
	N = 4;
	M = 4;
	Ndt = 5000;
	# Polynomial degree
	p_xy = 2;
	p_t = 1;
	k = 0;
	case_defObj = caseSetup.movingMesh(dt = 0.002);
	solver = hyperelasticSolid3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	solver.main();
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T002-hyperelastic_solid_3d_spaceTime/hyperelastic_flow_profile.prof');
