import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os
import time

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
		self.saveDir = './T002-hyperelastic_solid_3d_spaceTime_v2/data/%s'%(self.test_name);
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

	def second_piola_kirchoff(self, C11, C12, C22, mu, Lambda):
		E11, E12, E22 = self.green_lagrange_strain(C11, C12, C22);
		trE = E11 + E22;

		S11 = Lambda*trE + 2*mu*E11;
		S12 = 2*mu*E12;
		S22 = Lambda*trE + 2*mu*E22;
		return S11, S12, S22;

	def cauchy_stress(self, F11, F12, F21, F22, mu, Lambda):
		C11, C12, C22 = self.right_cauchy_green(F11, F12, F21, F22);
		S11, S12, S22 = self.second_piola_kirchoff(C11, C12, C22, mu, Lambda);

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
		# This contraction is a batched matrix multiply in disguise: for each
		# element K, H[i,j] = sum_{xyt} basis_k[i,xyt] * (stress_tensor_ij*wx*wy*wt)[xyt] * basis_l[j,xyt].
		# np.einsum's generic path doesn't dispatch a repeated (non-contracted)
		# batch index like K to BLAS's batched gemm, but explicit reshape + the
		# `@` operator does (via np.matmul) - substantially faster than the
		# 6-index einsum for the sizes here.
		K, ni = basis_k.shape[0], basis_k.shape[1];
		nj = basis_l.shape[1];
		nq = basis_k.shape[2]*basis_k.shape[3]*basis_k.shape[4];
		quad = stress_tensor_ij*wx[:, np.newaxis, np.newaxis]*wy[np.newaxis, :, np.newaxis]*wt[np.newaxis, np.newaxis, :];
		A = (basis_k*quad[:, np.newaxis, ...]).reshape(K, ni, nq);
		B = basis_l.reshape(K, nj, nq);
		H = A@B.transpose(0, 2, 1);
		return H;

	def assembleGlobalSysF(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		n_elems = msh.N*msh.M;
		nN = msh.nNodes_per_elem;
		p_t = msh.p_t;

		# Same per-element block layout as T001's barotropic solver (see
		# self.idx_pi_x_st/idx_pi_y_st/idx_phi_x/idx_phi_y/idx_pi_x/idx_pi_y),
		# except the stress tensor couples phi_x/phi_y through all four
		# (C,C)/(C,D)/(D,C)/(D,D) blocks (D_xx, D_xy, D_yx, D_yy) rather than
		# just the two off-diagonal ones the scalar pressure produced. Building
		# n_elems separate sp.bmat(...) blocks + sp.block_diag(...) every Newton
		# iteration is the dominant cost (scipy's general bmat/coo machinery has
		# heavy per-call overhead); assemble the whole block-diagonal system
		# directly as one set of COO triplets instead.
		A = p_t*nN;
		B = p_t*nN;
		C = (p_t + 1)*nN;
		D = (p_t + 1)*nN;
		E = nN;
		F = nN;
		L = self.size_local_sys;
		off_A, off_B, off_C, off_D, off_E, off_F = 0, A, A + B, A + B + C, A + B + C + D, A + B + C + D + E;

		# E10xy is the same (small, dense) element-local operator for every element;
		# only the H tensors vary by element. Replacing the per-element sparse@dense@sparse
		# products with one batched dense contraction over all elements avoids
		# n_elems*6 separate sparse matmuls every Newton iteration.
		E10xy_dense = E10xy.toarray();
		S_xy_11 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_xy_11, E10xy_dense, optimize = True);
		S_xy_12 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_xy_12, E10xy_dense, optimize = True);
		S_xy_22 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_xy_22, E10xy_dense, optimize = True);
		S_yx_11 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_yx_11, E10xy_dense, optimize = True);
		S_yx_12 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_yx_12, E10xy_dense, optimize = True);
		S_yx_22 = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_yx_22, E10xy_dense, optimize = True);

		D_xx_all = -S_xy_12 + S_yx_12;
		D_xy_all = S_xy_11 - S_yx_11;
		D_yx_all = -S_xy_22 + S_yx_22;
		D_yy_all = S_xy_12 - S_yx_12;

		elem_offsets = np.arange(n_elems)*L;

		def dense_block_triplets(row_off, col_off, row_size, col_size, data_K):
			r, c = np.meshgrid(np.arange(row_size), np.arange(col_size), indexing = 'ij');
			r = r.ravel(); c = c.ravel();
			rows = (elem_offsets[:, np.newaxis] + row_off + r[np.newaxis, :]).ravel();
			cols = (elem_offsets[:, np.newaxis] + col_off + c[np.newaxis, :]).ravel();
			data = data_K.reshape(n_elems, -1).ravel();
			return rows, cols, data;

		def const_block_triplets(row_off, col_off, mat):
			coo = mat.tocoo();
			rows = (elem_offsets[:, np.newaxis] + row_off + coo.row[np.newaxis, :]).ravel();
			cols = (elem_offsets[:, np.newaxis] + col_off + coo.col[np.newaxis, :]).ravel();
			data = np.tile(coo.data, n_elems);
			return rows, cols, data;

		neg_E10_t = -E10_t;
		E10_t_T = E10_t.T;

		parts = [
			dense_block_triplets(off_A, off_A, A, A, M1inv_t),
			const_block_triplets(off_A, off_C, neg_E10_t),
			dense_block_triplets(off_B, off_B, B, B, M1inv_t),
			const_block_triplets(off_B, off_D, neg_E10_t),
			const_block_triplets(off_C, off_A, E10_t_T),
			dense_block_triplets(off_C, off_C, C, C, D_xx_all),
			dense_block_triplets(off_C, off_D, C, D, D_xy_all),
			const_block_triplets(off_C, off_E, tEgamma0_loc_t),
			const_block_triplets(off_D, off_B, E10_t_T),
			dense_block_triplets(off_D, off_C, D, C, D_yx_all),
			dense_block_triplets(off_D, off_D, D, D, D_yy_all),
			const_block_triplets(off_D, off_F, tEgamma0_loc_t),
			const_block_triplets(off_E, off_C, Egamma0_loc_t),
			const_block_triplets(off_F, off_D, Egamma0_loc_t),
		];

		rows = np.concatenate([p[0] for p in parts]);
		cols = np.concatenate([p[1] for p in parts]);
		data = np.concatenate([p[2] for p in parts]);

		global_sys = sp.csr_matrix((data, (rows, cols)), shape = (n_elems*L, n_elems*L));

		local_rhs = np.zeros((n_elems, L));
		local_rhs[:, off_C:off_D] = pi_x.T + source_x.reshape(n_elems, -1) + traction_x.T;
		local_rhs[:, off_D:off_E] = pi_y.T + source_y.reshape(n_elems, -1) + traction_y.T;
		local_rhs[:, off_E:off_F] = phi_x.T;
		local_rhs[:, off_F:L] = phi_y.T;
		global_rhs = local_rhs.flatten();

		if Egamma0_x.shape[0] == 0:
			return global_sys, global_rhs;

		sys = sp.bmat([[global_sys, Egamma0_x.T, Egamma0_y.T], \
					[Egamma0_x, None, None], \
					[Egamma0_y, None, None]], format = 'csr');

		F = np.concatenate((global_rhs, Bc_x, Bc_y));

		return sys, F;


	def main(self):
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
		sigma11, sigma12, sigma22 = self.cauchy_stress(F11, F12, F21, F22, self.case_defObj.mu, self.case_defObj.Lambda);

		M1_t, M1inv_t = self.assembleMetricOperators(msh, sem, rho0);
		# Needs fixing for general initial conditions
		# pi_x0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_x0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		# pi_y0 = np.einsum('Kil, lK -> iK', M1_t, self.case_defObj.pi_y0Func(phi_x0[:msh.p_t*msh.nNodes_per_elem, :], phi_y0[:msh.p_t*msh.nNodes_per_elem, :]));
		gravity_source_x, gravity_source_y = self.computeSourceTerms(msh, sem, rho0*self.case_defObj.gravity_x, rho0*self.case_defObj.gravity_y, psi0);

		pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u, psi_v, det_J0, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, optimize = 'optimal')[0];

		# Initialise gobal solution vector

		phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		phi_x[:, :, 0] = phi_x0;
		phi_y[:, :, 0] = phi_y0;
		pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		# pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0;
		# pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0;
		u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));

		rho_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		rho_r[0, ...] = rho0/det_J0;
		sigma11_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		sigma11_r[0, ...] = sigma11;
		sigma12_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		sigma12_r[0, ...] = sigma12;
		sigma22_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		sigma22_r[0, ...] = sigma22;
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
				sigma11, sigma12, sigma22 = self.cauchy_stress(F11_new, F12_new, F21_new, F22_new, self.case_defObj.mu, self.case_defObj.Lambda);

				resd = np.linalg.norm(det_J_new - det_J0);
				det_J0 = det_J_new.copy();
				print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');

			pi_x[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_x, :].copy();
			pi_y[:msh.nNodes_per_elem, :, t_idx + 1] = solution[self.idx_pi_y, :].copy();
			phi_x[:, :, t_idx + 1] = solution[self.idx_phi_x, :].copy();
			phi_y[:, :, t_idx + 1] = solution[self.idx_phi_y, :].copy();
			u_x[:, :, t_idx + 1] = E10_t@phi_x[:, :, t_idx + 1];
			u_y[:, :, t_idx + 1] = E10_t@phi_y[:, :, t_idx + 1];
			# rho_r[t_idx + 1, ...] = rho0/det_J_new;
			sigma11_r[t_idx + 1, ...] = sigma11;
			sigma12_r[t_idx + 1, ...] = sigma12;
			sigma22_r[t_idx + 1, ...] = sigma22;

		print('\n');

		phi_x_r = sem.reconstruct(phi_x, psi0);
		phi_y_r = sem.reconstruct(phi_y, psi0);
		u_x_r = sem.reconstruct(u_x, psi_t);
		u_y_r = sem.reconstruct(u_y, psi_t);

		x_max = np.max(phi_x_r);
		x_min = np.min(phi_x_r);
		y_max = np.max(phi_y_r);
		y_min = np.min(phi_y_r);

		# ============================================================================
		# Animation of the Flowmap
		# ============================================================================
		from matplotlib.animation import FuncAnimation

		fig = plt.figure();
		ax = fig.add_subplot(111);

		ax.set_xlim(x_min - 0.05, x_max + 0.05);
		ax.set_ylim(y_min - 0.05, y_max + 0.05);
		ax.set_aspect('equal');
		ax.set_xlabel(r'$x$');
		ax.set_ylabel(r'$y$');

		# Time text
		time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);
		# rho_levels = np.linspace(rho_r.min()*1.1, rho_r.max()*0.9, 5);
		sigma_levels = np.linspace(sigma11_r.min()*1.1, sigma11_r.max()*0.9, 10);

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
			# ax.contour(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.contourf(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(sigma11_r[t_idx, :, :, :, -1]), cmap = 'inferno', levels = sigma_levels, extend = 'both');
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
		# anim.save('./%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 1/self.T, dpi = 300, writer = 'ffmpeg');

		fig2 = plt.figure();
		ax2 = fig2.add_subplot(111);
		# ax.contour(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
		ax2.scatter(phi_x_r[-1, :, :, :, -1], phi_y_r[-1, :, :, :, -1], s = 15, edgecolor = 'k', alpha = 1.0);
		ax2.quiver(phi_x_r[-1, :, :, :, -1].flatten(), phi_y_r[-1, :, :, :, -1].flatten(), u_x_r[-1, :, :, :, -1].flatten(), u_y_r[-1, :, :, :, -1].flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 10);
		ax2.set_xlim(x_min - 0.05, x_max + 0.05);
		ax2.set_ylim(y_min - 0.05, y_max + 0.05);
		ax2.set_aspect('equal');
		ax2.set_xlabel(r'$x$');
		ax2.set_ylabel(r'$y$');

		plt.show()

if __name__ == '__main__':
	# Number of elements
	N = 4;
	M = 2;
	Ndt = 1000;
	# Polynomial degree
	p_xy = 4;
	p_t = 1;
	k = 3;
	case_defObj = caseSetup.clamped_beam();
	solver = hyperelasticSolid3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	solver.main();
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T002-hyperelastic_solid_3d_spaceTime/hyperelastic_flow_profile.prof');
