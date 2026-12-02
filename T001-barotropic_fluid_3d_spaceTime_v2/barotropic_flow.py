import time
import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime_v2.solution import Solution
from numeriX_spaceTime_v2.mimeticMachinery import CSRAssemblyCache
from numeriX_spaceTime_v2.remeshing import RemeshingMixin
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
class barotropicFuild3DSpaceTimeSolver(RemeshingMixin):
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
		self.tol = getattr(case_defObj, 'nonlinear_tol', 1e-10);	# absolute: ||det J^{k+1} - det J^k|| over all quadrature points
		self.max_iter = 30;
		self.iter_blend_factor = 0.3;
		self.anderson_depth = 4;
		self.anderson_reg = 0.;
		self._sysCache = None;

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
		# same six-way split.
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

		# Only DP_x_all/DP_y_all vary between Newton iterations -- M1inv_t and
		# every topological block (E10_t, tEgamma0_loc_t, Egamma0_loc_t,
		# Egamma0_x, Egamma0_y) are fixed for the solver's lifetime, and so is
		# the whole block layout's sparsity pattern (rows/cols below).
		# Building n_elems separate sp.bmat(...) blocks + a fresh COO->CSR
		# sort every Newton iteration (the original approach) is by far the
		# dominant cost here; instead the sparsity pattern is assembled once
		# into a CSRAssemblyCache (first call only) and every call after that
		# just recomputes this small varying data vector and permutes it
		# directly into a CSR matrix -- see CSRAssemblyCache in
		# mimeticMachinery.py.
		varying_data = np.concatenate((
			DP_x_all.reshape(n_elems, -1).ravel(),
			DP_y_all.reshape(n_elems, -1).ravel(),
		));

		if self._sysCache is None:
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

			def const_block_triplets_global(row_off, col_off, mat):
				# Same as const_block_triplets, but for operators (Egamma0_x/
				# Egamma0_y and their transposes) that are already assembled
				# over the full n_elems*L block-diagonal system rather than
				# per-element, so no elem_offsets tiling applies.
				coo = mat.tocoo();
				return row_off + coo.row, col_off + coo.col, coo.data;

			neg_E10_t = -E10_t;
			E10_t_T = E10_t.T;

			const_parts = [
				dense_block_triplets(off_A, off_A, A, A, M1inv_t),
				const_block_triplets(off_A, off_C, neg_E10_t),
				dense_block_triplets(off_B, off_B, B, B, M1inv_t),
				const_block_triplets(off_B, off_D, neg_E10_t),
				const_block_triplets(off_C, off_A, E10_t_T),
				const_block_triplets(off_C, off_E, tEgamma0_loc_t),
				const_block_triplets(off_D, off_B, E10_t_T),
				const_block_triplets(off_D, off_F, tEgamma0_loc_t),
				const_block_triplets(off_E, off_C, Egamma0_loc_t),
				const_block_triplets(off_F, off_D, Egamma0_loc_t),
			];
			varying_parts_rowcol = [
				dense_block_triplets(off_C, off_D, C, D, DP_x_all)[:2],
				dense_block_triplets(off_D, off_C, D, C, DP_y_all)[:2],
			];

			self._const_prefix_data = np.concatenate([p[2] for p in const_parts]);
			inner_shape = n_elems*L;
			rows_list = [p[0] for p in const_parts] + [p[0] for p in varying_parts_rowcol];
			cols_list = [p[1] for p in const_parts] + [p[1] for p in varying_parts_rowcol];

			if Egamma0_x.shape[0] == 0:
				self._egamma_suffix_data = np.zeros(0);
				full_shape = (inner_shape, inner_shape);
			else:
				gx, gy = Egamma0_x.shape[0], Egamma0_y.shape[0];
				full_shape = (inner_shape + gx + gy, inner_shape + gx + gy);
				egamma_parts = [
					const_block_triplets_global(0, inner_shape, Egamma0_x.T),
					const_block_triplets_global(0, inner_shape + gx, Egamma0_y.T),
					const_block_triplets_global(inner_shape, 0, Egamma0_x),
					const_block_triplets_global(inner_shape + gx, 0, Egamma0_y),
				];
				rows_list += [p[0] for p in egamma_parts];
				cols_list += [p[1] for p in egamma_parts];
				self._egamma_suffix_data = np.concatenate([p[2] for p in egamma_parts]);

			self._sysCache = CSRAssemblyCache(np.concatenate(rows_list), np.concatenate(cols_list), full_shape);

		full_data = np.concatenate((self._const_prefix_data, varying_data, self._egamma_suffix_data));
		sys = self._sysCache.assemble(full_data);

		local_rhs = np.zeros((n_elems, L));
		local_rhs[:, off_C:off_D] = pi_x.T + source_x.reshape(n_elems, -1) + traction_x.T;
		local_rhs[:, off_D:off_E] = pi_y.T + source_y.reshape(n_elems, -1) + traction_y.T;
		local_rhs[:, off_E:off_F] = phi_x.T;
		local_rhs[:, off_F:L] = phi_y.T;
		global_rhs = local_rhs.flatten();

		if Egamma0_x.shape[0] == 0:
			return sys, global_rhs;

		F = np.concatenate((global_rhs, Bc_x, Bc_y));

		return sys, F;

	def computeConservation(self, sys, F, SOLN, solution, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, E10_t, psi_u, psi_v, psi_t_GLL):
		main_block_size = (self.size_local_sys)*msh.N*msh.M;
		f = F[:main_block_size].reshape(-1, msh.N*msh.M, order = 'F');

		linear_momentum_x_error = np.sum(solution[self.idx_pi_x, :]) - np.sum(f[self.idx_phi_x, :]);
		linear_momentum_y_error = np.sum(solution[self.idx_pi_y, :]) - np.sum(f[self.idx_phi_y, :]);

		angular_momentum_error = np.sum(solution[self.idx_pi_x, :]*solution[self.idx_phi_y, :][msh.p_t*msh.nNodes_per_elem:, :] - solution[self.idx_pi_y, :]*solution[self.idx_phi_x, ...][msh.p_t*msh.nNodes_per_elem:, :]) + (-solution[self.idx_phi_y, :].flatten()@f[self.idx_phi_x, :].flatten() + solution[self.idx_phi_x, :].flatten()@f[self.idx_phi_y, :].flatten());

		# Torque of the constraint (Lagrange-multiplier) forces, i.e. the wall reactions: w.(Egamma^T lambda) with w = (-phi_y, phi_x)
		# on the phi rows. The momentum balance above contains it, so it is removed to leave the conservation error.
		# NB: the local (L x K) arrays map to the global vector in Fortran order (solution = SOLN[:main].reshape(-1, K, order = 'F')).
		test_vec = np.zeros_like(solution);
		test_vec[self.idx_phi_x, :] = -solution[self.idx_phi_y, :];
		test_vec[self.idx_phi_y, :] = solution[self.idx_phi_x, :];
		wall_torque = test_vec.flatten(order = 'F')@(sys[:main_block_size, main_block_size:]@SOLN[main_block_size:]);
		angular_momentum_error -= wall_torque;

		# TEST_VEC = np.zeros_like(SOLN);
		# TEST_VEC[:main_block_size] = test_vec.flatten(order = 'F');
		# angular_momentum_error = TEST_VEC@sys@SOLN - TEST_VEC@F;
		
		u_x = E10_t@solution[self.idx_phi_x, :];
		u_y = E10_t@solution[self.idx_phi_y, :];
		u_x_r_pointwise = sem.reconstruct(u_x, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;
		u_y_r_pointwise = sem.reconstruct(u_y, psi_t_GLL).reshape(self.N*self.M, -1, order = 'F').T;

		test_vec = np.zeros_like(solution);
		test_vec[self.idx_phi_x, :] = u_x_r_pointwise;
		test_vec[self.idx_phi_y, :] = u_y_r_pointwise;
		TEST_VEC = np.zeros_like(SOLN);
		TEST_VEC[:main_block_size] = test_vec.flatten(order = 'F');		# Fortran order: same layout as solution (see above)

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
		axs = [ax0, ax1, ax2, ax3, ax4];
		ax4.set_xlabel(r'$t$');
		ax0.plot(t, soln.conserved_qunatities['mass'], markersize = 0, color = 'C0', linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \rho \: \mathrm{d} \Omega \right| $');
		ax1.plot(t, soln.conserved_qunatities['linear_momentum_x'], markersize = 0, color = 'C1',linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \pi_x \big|_{t^{n + 1}} - \pi_x \big|_{t^n} \: \mathrm{d} \Omega \right| $');
		ax2.plot(t, soln.conserved_qunatities['linear_momentum_y'], markersize = 0, color = 'C3', linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} \pi_y \big|_{t^{n + 1}} - \pi_y \big|_{t^n} \: \mathrm{d} \Omega \right|$');
		ax3.plot(t, soln.conserved_qunatities['angular_momentum'], markersize = 0, color = 'C4',linewidth = 1., label = r'$\displaystyle  \left| \int_{\Omega} \zeta \big|_{t^{n + 1}} - \zeta \big|_{t^n} \: \mathrm{d} \Omega \right|$');
		ax4.plot(t, soln.conserved_qunatities['energy'], markersize = 0, color = 'C5',linewidth = 1., label = r'$\displaystyle \left| \int_{\Omega} (\mathcal{K} + \mathcal{W}) \big|_{t^{n + 1}} - (\mathcal{K} + \mathcal{W}) \big|_{t^{n}}  \: \mathrm{d} \Omega \right| $');
		ax1.set_yscale('log');
		ax2.set_yscale('log');
		ax3.set_yscale('log');
		ax4.set_yscale('log');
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

	def buildConstraintVectors(self, msh: mesh3dspaceTimeTransfinite, t_idx):
		# Essential-BC data (c_x, c_y) and natural-traction loads for time slab t_idx.
		left_elem_idx = np.arange(0, msh.N*msh.M, msh.N);
		left_node_idx = np.arange(0, msh.nNodes_per_elem*msh.p_t, msh.p_xy + 1);
		right_elem_idx = np.arange(msh.N - 1, msh.N*msh.M, msh.N);
		right_node_idx = np.arange(msh.p_xy, msh.nNodes_per_elem*msh.p_t, msh.p_xy + 1);
		bottom_elem_idx = np.arange(0, msh.N, 1);
		bottom_node_idx = (np.arange(msh.p_t)[:, None]*msh.nNodes_per_elem + np.arange(0, msh.p_xy + 1, 1)).ravel();
		top_elem_idx = np.arange(msh.N*(msh.M - 1), msh.N*msh.M, 1);
		top_node_idx = (np.arange(msh.p_t)[:, None]*msh.nNodes_per_elem + np.arange(msh.p_xy*(msh.p_xy + 1), msh.nNodes_per_elem, 1)).ravel();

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
		return c_x, c_y, traction_x, traction_y;

	def referencePressure(self, X, Y):
		# Pressure of the reference configuration (pre-stress) at the labels (X, Y):
		# case_defObj.P_ambientFunc(X, Y) if the case defines it (e.g. a hydrostatic
		# column), else the constant case_defObj.P_ambient.
		func = getattr(self.case_defObj, 'P_ambientFunc', None);
		return func(X, Y) if func is not None else self.case_defObj.P_ambient;

	def initialMomentum(self, msh: mesh3dspaceTimeTransfinite, E10_t, M1_t, phi_x0, phi_y0):
		# End-of-slab momentum pi_end^{-1} that starts the march with the initial velocity
		# v0 = (case.u_x0Func, case.u_y0Func)(X, Y). pi_end^{n-1} enters the bottom-level
		# momentum rows of slab n, where (with pi_st = M1_t E10_t phi from the first block
		# row) the inertia term is (E10_t^T pi_st)_bottom. For the uniform-in-time motion
		# phi = X + v0 t over the first slab this gives
		#   pi_end^{-1} = (E10_t^T M1_t E10_t (X + v0 t))_bottom,
		# i.e. exactly the momentum the scheme itself carries for that motion (to leading
		# order -M_s v0 per element, M_s the rho0-weighted spatial mass matrix).
		nN = msh.nNodes_per_elem;
		X, Y = phi_x0[:nN, :], phi_y0[:nN, :];
		vx, vy = self.case_defObj.u_x0Func(X, Y), self.case_defObj.u_y0Func(X, Y);
		t_lvl = np.repeat(msh.T*(1 + msh.tau)/2, nN)[:, np.newaxis];			# time of each (level, node) row
		pis = [];
		for P0, v in ((phi_x0, vx), (phi_y0, vy)):
			phi_lin = P0 + np.tile(v, (msh.p_t + 1, 1))*t_lvl;
			pi_st = np.einsum('Kil, lK -> iK', M1_t, E10_t@phi_lin);
			pis.append((E10_t.T@pi_st)[:nN, :]);
		return pis;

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
		X0, Y0 = sem.reconstruct(phi_x0, psi0), sem.reconstruct(phi_y0, psi0);
		rho0 = self.case_defObj.rho0Func(X0, Y0);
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
		P_ambient = self.referencePressure(X0, Y0) - P_ref*rho0**gamma;

		phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		phi_x[:, :, 0] = phi_x0;
		phi_y[:, :, 0] = phi_y0;
		pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		# pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0[:msh.nNodes_per_elem, :];
		# pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0[:msh.nNodes_per_elem, :];
		if hasattr(self.case_defObj, 'u_x0Func'):		# initial velocity field (opt-in; other cases start from rest)
			pi_x[:msh.nNodes_per_elem, :, 0], pi_y[:msh.nNodes_per_elem, :, 0] = self.initialMomentum(msh, E10_t, M1_t, phi_x0, phi_y0);
		u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, self.Ndt + 1));
		pressure_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		pressure_r[0, ...] = P_ref*(rho0/det_J0)**gamma;
		rho_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		rho_r[0, ...] = rho0/det_J0;
		mass_error, linear_momentum_x_error, linear_momentum_y_error, angular_momentum_error, energy_error = np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt);
		main_block_size = (self.size_local_sys)*msh.N*msh.M;
		SOLN = np.zeros(main_block_size + idx_gammas);
		picard_iterations, picard_residual = np.zeros(self.Ndt, dtype = int), np.full(self.Ndt, np.nan);	# per-slab convergence record


		# Start time march
		for t_idx in range(self.Ndt):
			iteration = 0;
			resd = 1;
			anderson_g = []
			anderson_f = []
			c_x, c_y, traction_x, traction_y = self.buildConstraintVectors(msh, t_idx);

			Bc_x = B_x@c_x;
			Bc_y = B_y@c_y;
			Tn = t_idx*self.T + msh.t_hiDOP;
			source_x, source_y = self.computeSourceTerms(msh, sem, self.case_defObj.pi_x_sourceFunc(X0, Y0, Tn), self.case_defObj.pi_y_sourceFunc(X0, Y0, Tn), psi0);
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;
				P_W = P_ref*((rho0/det_J0)**gamma) + P_ambient;

				# pressureHodge(basis_l, basis_k, W) is exactly
				# pressureHodge(basis_k, basis_l, W).T (same weight W, only the
				# two basis arguments swap roles -- H[K,i,j] = sum_q
				# basis_k[i,q] W[q] basis_l[j,q] is symmetric under
				# (basis_k<->basis_l, i<->j)) -- verified numerically to
				# machine precision. So H_yx never needs its own batched
				# matmul; it's just H_xy's per-element transpose, halving the
				# number of O(ni*nj*nq) Hodge contractions per Newton
				# iteration.
				H_xy = self.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx = H_xy.transpose(0, 2, 1);

				sys, rhs = self.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx], gravity_source_x - source_x, gravity_source_y - source_y, traction_x, traction_y);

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
			
			picard_iterations[t_idx], picard_residual[t_idx] = iteration, resd;
			if resd > self.tol and not np.isnan(resd):
				print(f'\nWARNING: slab {t_idx} not converged in {iteration} iterations (residual {resd:.2e} > tol {self.tol:.0e})');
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
			if hasattr(self.case_defObj, 'phi_x_exactFunc'):
				if t_idx == 0:
					soln.errors['phi_H1_st_error'] = 0;
				phi_x_r, phi_y_r = sem.reconstruct(phi_x[:, :, t_idx + 1], psi0), sem.reconstruct(phi_y[:, :, t_idx + 1], psi0);
				u_x_r, u_y_r = sem.reconstruct(u_x[:, :, t_idx + 1], psi_t), sem.reconstruct(u_y[:, :, t_idx + 1], psi_t);
				D_phi_x = E10xy@phi_x[:, :, t_idx + 1];
				D_phi_y = E10xy@phi_y[:, :, t_idx + 1];
		
				gradx_phi_x_r = sem.reconstruct(D_phi_x, psi_u);
				grady_phi_x_r = sem.reconstruct(D_phi_x, psi_v);
				gradx_phi_y_r = sem.reconstruct(D_phi_y, psi_u);
				grady_phi_y_r = sem.reconstruct(D_phi_y, psi_v);
				soln.errors['phi_H1_st_error'] += sem.l2norm2(phi_x_r - self.case_defObj.phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(phi_y_r - self.case_defObj.phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(u_x_r - self.case_defObj.u_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(u_y_r - self.case_defObj.u_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(gradx_phi_x_r - self.case_defObj.gradx_phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(grady_phi_x_r - self.case_defObj.grady_phi_x_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(gradx_phi_y_r - self.case_defObj.gradx_phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]) + \
												  sem.l2norm2(grady_phi_y_r - self.case_defObj.grady_phi_y_exactFunc(X0, Y0, Tn), msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...]);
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
		soln.aux_quantities['picard_iterations'] = picard_iterations;
		soln.aux_quantities['picard_residual'] = picard_residual;
		if hasattr(self.case_defObj, 'phi_x_exactFunc'): soln.errors['phi_H1_st_error'] = soln.errors['phi_H1_st_error']**0.5;
		

		if saveSoln:
			with open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
		
		if plotOn:
			# self.postPlot(soln, savePlots = savePlots, conservation_error = True);
			self.animateFancyFlowmap(soln, msh, sem);
		return soln;

	def main_remesh(self, remesh_every = 100, redistribute_boundary = True, momentum_transfer = 'split', saveSoln = False, plotOn = True, savePlots = False, verbose = True):
		'''
		Same space-time solver as main(), but every `remesh_every` slabs the
		state is relabelled onto a transfinite (Coons) remesh of the current
		configuration's boundary, see remeshState(). The next slab then starts
		from the remeshed positions and the L2-projected momentum instead of the
		previous slab's end state.
		'''
		msh = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi, self.case_defObj.dPhi, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem = SEM3DspaceTime(msh);
		soln = Solution(msh, sem, self.case_defObj);
		msh.transfiniteMesh();
		self._setupRemeshing(msh, sem);
		self._sysCache = None;
		nN = msh.nNodes_per_elem;

		# Local index slices for the different types of DoFs
		self.idx_pi_x_st = slice(0, msh.p_t*nN);
		self.idx_pi_y_st = slice(self.idx_pi_x_st.stop, self.idx_pi_x_st.stop + msh.p_t*nN);
		self.idx_phi_x = slice(self.idx_pi_y_st.stop, self.idx_pi_y_st.stop + (msh.p_t + 1)*nN);
		self.idx_phi_y = slice(self.idx_phi_x.stop, self.idx_phi_x.stop + (msh.p_t + 1)*nN);
		self.idx_pi_x = slice(self.idx_phi_y.stop, self.idx_phi_y.stop + nN);
		self.idx_pi_y = slice(self.idx_pi_x.stop, self.idx_pi_x.stop + nN);
		self.size_local_sys = self.idx_pi_y.stop;

		E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, B_x, B_y = self.assembleTopologicalOperators(sem);
		idx_gammas = Egamma0_x.shape[0] + Egamma0_y.shape[0];

		psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		_, _, psi_t_GLL = sem.k_formBasis(1, msh.xi, msh.eta, msh.tau);

		phi_x0, phi_y0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1)), np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
		X0, Y0 = sem.reconstruct(phi_x0, psi0), sem.reconstruct(phi_y0, psi0);	# original labels at the hiDOP points
		rho0 = self.case_defObj.rho0Func(X0, Y0);
		rho_mat = rho0.copy();		# rest density of the material occupying each label
		det_J0 = self.detJacobianCalc(E10xy, phi_x0, phi_y0, sem, psi_u, psi_v);
		Xo, Yo = phi_x0[:nN, :].copy(), phi_y0[:nN, :].copy();	# label map X_orig(X), nodal
		def labelMapGradient(Xo, Yo):
			# d(X_orig)/dX of the nodal label map, at the hiDOP points (identity until the first remesh)
			DXo, DYo = E10xy@np.tile(Xo, (msh.p_t + 1, 1)), E10xy@np.tile(Yo, (msh.p_t + 1, 1));
			return sem.reconstruct(DXo, psi_u), sem.reconstruct(DXo, psi_v), sem.reconstruct(DYo, psi_u), sem.reconstruct(DYo, psi_v);
		dXo = labelMapGradient(Xo, Yo);

		P_ref = self.case_defObj.P_ref;
		gamma = self.case_defObj.gamma;
		def metricDependent(rho0, rho_mat):
			M1_t, M1inv_t = self.assembleMetricOperators(msh, sem, rho0);
			gsx, gsy = self.computeSourceTerms(msh, sem, rho0*self.case_defObj.gravity_x, rho0*self.case_defObj.gravity_y, psi0);
			P_ambient = self.case_defObj.P_ambient - P_ref*rho_mat**gamma;
			return M1inv_t, gsx, gsy, P_ambient;
		M1inv_t, gravity_source_x, gravity_source_y, P_ambient = metricDependent(rho0, rho_mat);
		pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u, psi_v, det_J0, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, optimize = 'optimal')[0];

		phi_x, phi_y = np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M, self.Ndt + 1));
		phi_x[:, :, 0] = phi_x0;
		phi_y[:, :, 0] = phi_y0;
		pi_x, pi_y = np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M, self.Ndt + 1));
		u_x, u_y = np.zeros(((msh.p_t)*nN, msh.N*msh.M, self.Ndt + 1)), np.zeros(((msh.p_t)*nN, msh.N*msh.M, self.Ndt + 1));
		pressure_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		pressure_r[0, ...] = P_ref*(rho0/det_J0)**gamma;
		rho_r = np.zeros((self.Ndt + 1, *det_J0.shape));
		rho_r[0, ...] = rho0/det_J0;
		mass_error, linear_momentum_x_error, linear_momentum_y_error, angular_momentum_error, energy_error = np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt);
		main_block_size = (self.size_local_sys)*msh.N*msh.M;
		SOLN = np.zeros(main_block_size + idx_gammas);

		# Initial data of the current slab (element-local nodal, single time level)
		phi_x_start, phi_y_start = phi_x0[msh.p_t*nN:, :].copy(), phi_y0[msh.p_t*nN:, :].copy();
		pi_start_x, pi_start_y = np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M)), np.zeros(((msh.p_t + 1)*nN, msh.N*msh.M));
		pst_last_x, pst_last_y = np.zeros((nN, msh.N*msh.M)), np.zeros((nN, msh.N*msh.M));
		remesh_log = [];

		for t_idx in range(self.Ndt):
			if t_idx > 0 and remesh_every and t_idx % remesh_every == 0:
				phi_x_start, phi_y_start, pix, piy, Xo, Yo, rho0, rho_mat, info = self.remeshState(msh, sem, E10xy, psi0, psi_u, psi_v, rho0, rho_mat, phi_x_start, phi_y_start, pi_start_x[:nN, :], pi_start_y[:nN, :], pst_last_x, pst_last_y, Xo, Yo, redistribute_boundary = redistribute_boundary, momentum_transfer = momentum_transfer);
				pi_start_x[:nN, :], pi_start_y[:nN, :] = pix, piy;
				M1inv_t, gravity_source_x, gravity_source_y, P_ambient = metricDependent(rho0, rho_mat);
				self._sysCache = None;		# M1inv_t lives in the cached constant part of the system
				X0, Y0 = sem.reconstruct(np.tile(Xo, (msh.p_t + 1, 1)), psi0), sem.reconstruct(np.tile(Yo, (msh.p_t + 1, 1)), psi0);
				dXo = labelMapGradient(Xo, Yo);
				det_J0 = self.detJacobianCalc(E10xy, np.tile(phi_x_start, (msh.p_t + 1, 1)), np.tile(phi_y_start, (msh.p_t + 1, 1)), sem, psi_u, psi_v);
				info['t_idx'] = t_idx;
				remesh_log.append(info);
				if verbose:
					m = info['momentum_old'];
					print(f"\nremesh at t = {t_idx*self.T:0.4f}: max node shift {info['max_node_shift']:.3e}, min det J {info['min_detJ_new']:.3e}, "
						  f"mass remap error {info['mass_remap_error']:.2e} (restored: {info['mass_old']:.12e} -> {info['mass_new']:.12e}), rho range [{info['rho_current_range'][0]:.3f}, {info['rho_current_range'][1]:.3f}], "
						  f"momentum (lin x, lin y, ang) remap error projected/corrected {np.abs(info['momentum_projected'] - m).max():.2e}/{np.abs(info['momentum_new'] - m).max():.2e}, "
						  f"locate failures {info['n_locate_failures']}, "
						  f"|P_direct - P_split|/max|P| interior/boundary {info['direct_vs_split_interior_boundary'][0]:.2e}/{info['direct_vs_split_interior_boundary'][1]:.2e}");

			iteration = 0;
			resd = 1;
			anderson_g = []
			anderson_f = []
			c_x, c_y, traction_x, traction_y = self.buildConstraintVectors(msh, t_idx);
			Bc_x = B_x@c_x;
			Bc_y = B_y@c_y;
			Tn = t_idx*self.T + msh.t_hiDOP;
			# The body-force source is a density per unit *original* reference area; the solver
			# integrates over the current labels X, so it is weighted by det(dX_orig/dX)
			# (1 until the first remesh), exactly as rho0 is.
			J_label = dXo[0]*dXo[3] - dXo[1]*dXo[2];
			source_x, source_y = self.computeSourceTerms(msh, sem, self.case_defObj.pi_x_sourceFunc(X0, Y0, Tn)*J_label, self.case_defObj.pi_y_sourceFunc(X0, Y0, Tn)*J_label, psi0);
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;
				P_W = P_ref*((rho0/det_J0)**gamma) + P_ambient;
				H_xy = self.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx = H_xy.transpose(0, 2, 1);

				sys, rhs = self.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_start_x, pi_start_y, phi_x_start, phi_y_start, gravity_source_x - source_x, gravity_source_y - source_y, traction_x, traction_y);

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

				solution = SOLN[:main_block_size].reshape(-1, msh.N*msh.M, order = 'F');
				det_J_new = self.detJacobianCalc(E10xy, solution[self.idx_phi_x, :], solution[self.idx_phi_y, :], sem, psi_u, psi_v);
				resd = np.linalg.norm(det_J_new - det_J0);
				det_J0 = det_J_new.copy();
				if verbose: print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');

			if np.isnan(resd):
				print("\nNaN detected in residual. Stopping simulation.")
				break;

			pi_x[:nN, :, t_idx + 1] = solution[self.idx_pi_x, :].copy();
			pi_y[:nN, :, t_idx + 1] = solution[self.idx_pi_y, :].copy();
			phi_x[:, :, t_idx + 1] = solution[self.idx_phi_x, :].copy();
			phi_y[:, :, t_idx + 1] = solution[self.idx_phi_y, :].copy();
			u_x[:, :, t_idx + 1] = E10_t@phi_x[:, :, t_idx + 1];
			u_y[:, :, t_idx + 1] = E10_t@phi_y[:, :, t_idx + 1];
			pressure_r[t_idx + 1, ...] = P_ref*((rho0/det_J_new)**gamma);
			rho_r[t_idx + 1, ...] = rho0/det_J_new;
			mass_error[t_idx] = (np.einsum('Kxyt, x, y, t ->', rho_r[t_idx + 1, ...]*det_J0*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP));
			linear_momentum_x_error[t_idx], linear_momentum_y_error[t_idx], angular_momentum_error[t_idx], energy_error[t_idx] = self.computeConservation(sys, rhs, SOLN, solution, msh, sem, E10_t, psi_u, psi_v, psi_t_GLL);
			if hasattr(self.case_defObj, 'phi_x_exactFunc'):
				# Same space-time H1 error as main(). The solver's labels are the (fixed) reference
				# mesh coordinates X; after a remesh the exact solution is evaluated at the original
				# label X_orig(X) and its gradient is pulled back with the chain rule,
				# d(phi)/dX = d(phi_exact)/dX_orig (X_orig) . d(X_orig)/dX.
				if t_idx == 0:
					soln.errors['phi_H1_st_error'] = 0;
				c = self.case_defObj;
				metric = msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...];
				l2 = lambda F: sem.l2norm2(F, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, metric);
				D_phi_x, D_phi_y = E10xy@phi_x[:, :, t_idx + 1], E10xy@phi_y[:, :, t_idx + 1];
				Gxx, Gxy = c.gradx_phi_x_exactFunc(X0, Y0, Tn), c.grady_phi_x_exactFunc(X0, Y0, Tn);
				Gyx, Gyy = c.gradx_phi_y_exactFunc(X0, Y0, Tn), c.grady_phi_y_exactFunc(X0, Y0, Tn);
				dXo_dX, dXo_dY, dYo_dX, dYo_dY = dXo;
				e_slab = [l2(sem.reconstruct(phi_x[:, :, t_idx + 1], psi0) - c.phi_x_exactFunc(X0, Y0, Tn)) + l2(sem.reconstruct(phi_y[:, :, t_idx + 1], psi0) - c.phi_y_exactFunc(X0, Y0, Tn)),
						  l2(sem.reconstruct(u_x[:, :, t_idx + 1], psi_t) - c.u_x_exactFunc(X0, Y0, Tn)) + l2(sem.reconstruct(u_y[:, :, t_idx + 1], psi_t) - c.u_y_exactFunc(X0, Y0, Tn))];
				soln.errors.setdefault('H1_st_error2_per_slab_phi_u', []).append(e_slab);
				soln.errors['phi_H1_st_error'] += l2(sem.reconstruct(phi_x[:, :, t_idx + 1], psi0) - c.phi_x_exactFunc(X0, Y0, Tn)) + \
												  l2(sem.reconstruct(phi_y[:, :, t_idx + 1], psi0) - c.phi_y_exactFunc(X0, Y0, Tn)) + \
												  l2(sem.reconstruct(u_x[:, :, t_idx + 1], psi_t) - c.u_x_exactFunc(X0, Y0, Tn)) + \
												  l2(sem.reconstruct(u_y[:, :, t_idx + 1], psi_t) - c.u_y_exactFunc(X0, Y0, Tn)) + \
												  l2(sem.reconstruct(D_phi_x, psi_u) - (Gxx*dXo_dX + Gxy*dYo_dX)) + \
												  l2(sem.reconstruct(D_phi_x, psi_v) - (Gxx*dXo_dY + Gxy*dYo_dY)) + \
												  l2(sem.reconstruct(D_phi_y, psi_u) - (Gyx*dXo_dX + Gyy*dYo_dX)) + \
												  l2(sem.reconstruct(D_phi_y, psi_v) - (Gyx*dXo_dY + Gyy*dYo_dY));

			# end state of this slab = initial data of the next one (unless remeshed)
			phi_x_start, phi_y_start = phi_x[msh.p_t*nN:, :, t_idx + 1].copy(), phi_y[msh.p_t*nN:, :, t_idx + 1].copy();
			pi_start_x, pi_start_y = pi_x[:, :, t_idx + 1].copy(), pi_y[:, :, t_idx + 1].copy();
			pst_last_x, pst_last_y = solution[self.idx_pi_x_st, :][(msh.p_t - 1)*nN:, :].copy(), solution[self.idx_pi_y_st, :][(msh.p_t - 1)*nN:, :].copy();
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
		soln.aux_quantities['remesh_log'] = remesh_log;
		if hasattr(self.case_defObj, 'phi_x_exactFunc'): soln.errors['phi_H1_st_error'] = soln.errors['phi_H1_st_error']**0.5;

		if saveSoln:
			with open('%s/soln_fluid_remesh%i_%s_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, remesh_every, momentum_transfer, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln, solnFile, protocol = pickle.HIGHEST_PROTOCOL);

		if plotOn:
			self.postPlot(soln, savePlots = savePlots, skip_frames = 1, conservation_error = 1)
			self.animateFancyFlowmap(soln, msh, sem);
		return soln;

	def postPlot(self, soln: Solution, savePlots = False, skip_frames = 1, conservation_error = False):
		msh = soln.mesh;
		sem = SEM3DspaceTime(msh);
		psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		_, _, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

		if conservation_error:
			self.conservationError(soln, savePlots = savePlots, savename = '%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pdf'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP));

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
		# anim.save('%s/New_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 40, dpi = 300, writer = 'ffmpeg');

		plt.show()

	def animateFancyFlowmap(self, soln, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, skip_frames = 10):
		phi_x = soln.zeroForms['phi_x'][..., ::skip_frames];
		phi_y = soln.zeroForms['phi_y'][..., ::skip_frames];
		u_x = soln.oneForms['u_x'][..., ::skip_frames];
		u_y = soln.oneForms['u_y'][..., ::skip_frames];
		pressure_r = soln.zeroForms_r['pressure'][::skip_frames, ...];
		rho_r = soln.zeroForms_r['rho'][::skip_frames, ...];

		del soln;

		# E10xy = sem_fluid.E10_xy();
		# E10_t = sem_fluid.E10_t();
		psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
		psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

		phi_x_r = sem.reconstruct(phi_x, psi0);
		phi_y_r = sem.reconstruct(phi_y, psi0);
		u_x_r = sem.reconstruct(u_x, psi_t);
		u_y_r = sem.reconstruct(u_y, psi_t);

		x_max = max(np.max(phi_x_r), np.max(phi_x_r));
		x_min = min(np.min(phi_x_r), np.min(phi_x_r));
		y_max = max(np.max(phi_y_r), np.max(phi_y_r));
		y_min = min(np.min(phi_y_r), np.min(phi_y_r));

		def get_curr_frame(t_idx):
			x_curr = phi_x_r[t_idx, :, :, :, -1];
			y_curr = phi_y_r[t_idx, :, :, :, -1];
			u_x_curr = u_x_r[t_idx, :, :, :, -1];
			u_y_curr = u_y_r[t_idx, :, :, :, -1];
			rho_curr = rho_r[t_idx, :, :, :, -1];

			return x_curr, y_curr, u_x_curr, u_y_curr, rho_curr;

		# ============================================================================
		# Animation of the Flowmap
		# ============================================================================
		from matplotlib.animation import FuncAnimation

		fig = plt.figure();
		# pltStyle.mplstyle sets figure.autolayout = True, which re-runs tight_layout() on every
		# draw; with colorbars present that re-solves their spacing every frame and causes the
		# axes to jitter. Disable it here so the layout is only computed once, below.
		fig.set_layout_engine(None);
		ax = fig.add_subplot(111);

		ax.set_xlim(x_min - 0.05, x_max + 0.05);
		ax.set_ylim(y_min - 0.05, y_max + 0.05);
		ax.set_aspect('equal');
		ax.set_xlabel(r'$x$');
		ax.set_ylabel(r'$y$');

		# Time text
		time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);

		skip_mark = (msh.p_hiDOP//msh.p_xy);

		def make_mesh_lines(x, y):
			"""Create one Line2D per mesh row/column so they can be updated in place later."""
			lines = [];
			for i in range(x.shape[0]):
				for x_row, y_row in zip(x[i, ::skip_mark, :], y[i, ::skip_mark, :]):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.4, alpha = 0.9);
					lines.append(line);
				for x_row, y_row in zip(x[i, :, ::skip_mark].T, y[i, :, ::skip_mark].T):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.4, alpha = 0.9);
					lines.append(line);
			return lines;

		def update_mesh_lines(lines, x, y):
			idx = 0;
			for i in range(x.shape[0]):
				for x_row, y_row in zip(x[i, ::skip_mark, :], y[i, ::skip_mark, :]):
					lines[idx].set_data(x_row, y_row);
					idx += 1;
				for x_row, y_row in zip(x[i, :, ::skip_mark].T, y[i, :, ::skip_mark].T):
					lines[idx].set_data(x_row, y_row);
					idx += 1;

		x_curr, y_curr, u_x_curr, u_y_curr, rho_curr = get_curr_frame(0);
		lines = make_mesh_lines(x_curr, y_curr);
		cax1 = ax.scatter(x_curr[:, ::skip_mark, ::skip_mark], y_curr[:, ::skip_mark, ::skip_mark], s = 4, marker = 'd', c = rho_curr[:, ::skip_mark, ::skip_mark], cmap = 'seismic', edgecolor = None, alpha = 1.0, vmin = 1, vmax = 5);

		# Carve the colorbar axes directly out of ax's own box (via the divider) so they are
		# always exactly as tall/wide as the main axes and sit flush against it, regardless of
		# how the equal-aspect box is resized.
		from mpl_toolkits.axes_grid1 import make_axes_locatable
		divider = make_axes_locatable(ax);
		cbar_ax_right = divider.append_axes('right', size = '5%', pad = 0.08);

		cbar1 = fig.colorbar(cax1, cax = cbar_ax_right, extend = 'both', orientation = 'vertical');
		cbar1.set_label(r'$\rho$', rotation = 0);

		fig.tight_layout();


		def update_frame(frame):
			"""Update animation frame."""
			t_idx = frame

			# Get current and reference positions
			x_curr, y_curr, u_x_curr, u_y_curr, pressure_curr = get_curr_frame(t_idx);

			update_mesh_lines(lines, x_curr, y_curr);

			cax1.set_offsets(np.column_stack([x_curr[:, ::skip_mark, ::skip_mark].ravel(), y_curr[:, ::skip_mark, ::skip_mark].ravel()]));
			cax1.set_array(pressure_curr[:, ::skip_mark, ::skip_mark].ravel());

			# print(t_idx);

			# Update time text
			current_time = t_idx*self.T*skip_frames;
			time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

			return (*lines, cax1, time_text_obj);

		# Create animation
		print("Creating flowmap animation...")
		anim = FuncAnimation(fig, update_frame, frames = phi_x.shape[-1], interval = 50, repeat = True);
		# anim.save('%s/fancy_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 24, dpi = 300, writer = 'ffmpeg');

		plt.show();

if __name__ == '__main__':
	# Number of elements
	N = 4;
	M = 4;
	Ndt = 700;
	# Polynomial degree
	p_xy = 2;
	p_t = 2;
	k = 4;
	case_defObj = caseSetup.osciallting_square_bubble();
	solver = barotropicFuild3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	st = time.time();
	solver.main_remesh(saveSoln = 1, plotOn = 1, remesh_every = 10);
	print('Total time taken: %0.4f seconds'%(time.time() - st));

	# import sys

	# sys.modules["numpy._core"] = np.core
	# sys.modules["numpy._core.numeric"] = np.core.numeric

	# soln = pickle.load(open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# msh = soln.mesh;
	# sem = soln.sem;
	# solver.animateFancyFlowmap(soln, msh, sem, skip_frames = 10);

	# soln = pickle.load(open('%s/soln_fluid_remesh50_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# solver.postPlot(soln, savePlots = False, conservation_error = 1);
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T001-barotropic_fluid_3d_spaceTime/barotropic_flow_profile.prof');
	