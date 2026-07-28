import time
import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime_v2.solution import Solution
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
		self.saveDir = './T001-barotropic_fluid_3d_spaceTime_v2/data/%s'%(self.test_name);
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

	def pressureHodge(self, basis_k, basis_l, P_W, wx, wy, wt, opt_path = 'greedy'):
		# This contraction is a batched matrix multiply in disguise: for each
		# element K, H[i,j] = sum_{xyt} basis_k[i,xyt] * (P_W*wx*wy*wt)[xyt] * basis_l[j,xyt].
		# np.einsum's generic path doesn't dispatch a repeated (non-contracted)
		# batch index like K to BLAS's batched gemm, but explicit reshape + the
		# `@` operator does (via np.matmul) - substantially faster than the
		# 6-index einsum for the sizes here.
		K, ni = basis_k.shape[0], basis_k.shape[1];
		nj = basis_l.shape[1];
		nq = basis_k.shape[2]*basis_k.shape[3]*basis_k.shape[4];
		quad = P_W*wx[:, np.newaxis, np.newaxis]*wy[np.newaxis, :, np.newaxis]*wt[np.newaxis, np.newaxis, :];
		A = (basis_k*quad[:, np.newaxis, ...]).reshape(K, ni, nq);
		B = basis_l.reshape(K, nj, nq);
		H = A@B.transpose(0, 2, 1);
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

	def assembleGlobalSysF(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		n_elems = msh.N*msh.M;
		nN = msh.nNodes_per_elem;
		p_t = msh.p_t;

		# The local block layout is identical for every element and every Newton
		# iteration (only the numeric values inside M1inv_t/DP_x/DP_y change) - see
		# self.idx_pi_x_st/idx_pi_y_st/idx_phi_x/idx_phi_y/idx_pi_x/idx_pi_y for the
		# same six-way split. Building n_elems separate sp.bmat(...) blocks and then
		# sp.block_diag(...) every iteration (the original approach) is by far the
		# dominant cost here (scipy's general bmat/coo machinery has heavy per-call
		# overhead); instead we assemble the whole block-diagonal system directly as
		# one set of COO triplets.
		A = p_t*nN;
		B = p_t*nN;
		C = (p_t + 1)*nN;
		D = (p_t + 1)*nN;
		E = nN;
		F = nN;
		L = self.size_local_sys;
		off_A, off_B, off_C, off_D, off_E, off_F = 0, A, A + B, A + B + C, A + B + C + D, A + B + C + D + E;

		# E10xy is the same (small, dense) element-local operator for every element;
		# only H_xy/H_yx vary by element. Replacing the per-element sparse@dense@sparse
		# product (E10xy.T@H_xy[i]@E10xy) with one batched dense contraction over all
		# elements avoids n_elems separate sparse matmuls every Newton iteration.
		E10xy_dense = E10xy.toarray();
		DP_11_all = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_xy, E10xy_dense, optimize = True);
		DP_22_all = np.einsum('ac, Kab, bd -> Kcd', E10xy_dense, H_yx, E10xy_dense, optimize = True);
		DP_x_all = DP_11_all - DP_22_all;
		DP_y_all = DP_22_all - DP_11_all;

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
			dense_block_triplets(off_C, off_D, C, D, DP_x_all),
			const_block_triplets(off_C, off_E, tEgamma0_loc_t),
			const_block_triplets(off_D, off_B, E10_t_T),
			dense_block_triplets(off_D, off_C, D, C, DP_y_all),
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
				P_W = P_ref*((rho0/det_J0)**gamma) + P_ambient;

				H_xy = self.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx = self.pressureHodge(psi_v, psi_u, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);

				sys, rhs = self.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx], gravity_source_x, gravity_source_y, traction_x, traction_y);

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

		print('\n');

		soln.twoForms['pi_x'] = pi_x;
		soln.twoForms['pi_y'] = pi_y;
		soln.zeroForms['phi_x'] = phi_x;
		soln.zeroForms['phi_y'] = phi_y;
		soln.oneForms['u_x'] = u_x;
		soln.oneForms['u_y'] = u_y;
		soln.zeroForms_r['pressure'] = pressure_r;
		soln.zeroForms_r['rho'] = rho_r;

		if saveSoln:
			with open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
		
		if plotOn:
			self.postPlot(soln, savePlots = savePlots);
		return soln;
	
	def postPlot(self, soln: Solution, savePlots = False, skip_frames = 1):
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
		
		# ============================================================================
		# Animation of the Flowmap
		# ============================================================================
		from matplotlib.animation import FuncAnimation

		# fig = plt.figure();
		# ax = fig.add_subplot(111, projection = '3d');

		# ax.set_xlim(x_min - 0.05, x_max + 0.05);
		# ax.set_ylim(y_min - 0.05, y_max + 0.05);
		# # ax.set_aspect('equal');
		# ax.set_xlabel(r'$x$');
		# ax.set_ylabel(r'$y$');
		# ax.set_zlabel(r'$\rho$');

		# # Time text
		# time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);

		# def update_frame(frame):
		# 	"""Update animation frame."""
		# 	t_idx = frame

		# 	# Get current and reference positions
		# 	x_curr = phi_x_r[t_idx, :, :, :, -1];
		# 	y_curr = phi_y_r[t_idx, :, :, :, -1];
		# 	u_x_curr = u_x_r[t_idx, :, :, :, -1];
		# 	u_y_curr = u_y_r[t_idx, :, :, :, -1];
		# 	u_y_curr = u_y_r[t_idx, :, :, :, -1];
		# 	pressure_r_curr = pressure_r[t_idx, :, :, :, -1];
		# 	rho_r_curr = rho_r[t_idx, :, :, :, -1];

		# 	u_mag = np.sqrt(u_x_curr**2 + u_y_curr**2);
		# 	# Clear axes for redraw
		# 	ax.clear();

		# 	ax.plot_surface(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno');
		# 	ax.scatter(x_curr, y_curr, rho_r_curr, s = 15, c = u_mag, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
		# 	ax.set_xlim(x_min - 0.05, x_max + 0.05);
		# 	ax.set_ylim(y_min - 0.05, y_max + 0.05);
		# 	ax.set_xlabel(r'$x$');
		# 	ax.set_ylabel(r'$y$');
		# 	ax.set_zlabel(r'$\rho$');

		# 	# Update time text
		# 	current_time = t_idx*self.T;
		# 	time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

		# 	return fig,

		# # Create animation
		# print("Creating flowmap animation...")
		# anim = FuncAnimation(fig, update_frame, frames = Ndt, interval = 50, repeat = True);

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
		anim.save('%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 40, dpi = 300, writer = 'ffmpeg');

		plt.show()

if __name__ == '__main__':
	# Number of elements
	N = 5;
	M = 5;
	Ndt = 700;
	# Polynomial degree
	p_xy = 3;
	p_t = 1;
	k = 4;
	case_defObj = caseSetup.osciallting_square_bubble();
	solver = barotropicFuild3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	st = time.time();
	solver.main(saveSoln = 0, plotOn = 1);
	print('Total time taken: %0.4f seconds'%(time.time() - st));

	# soln = pickle.load(open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# solver.postPlot(soln, savePlots = False);
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T001-barotropic_fluid_3d_spaceTime/barotropic_flow_profile.prof');
	