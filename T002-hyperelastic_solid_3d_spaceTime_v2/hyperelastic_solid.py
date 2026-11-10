import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime_v2.solution import Solution
from numeriX_spaceTime_v2.mimeticMachinery import CSRAssemblyCache
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os
import time
import pickle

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
		# just the two off-diagonal ones the scalar pressure produced.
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

		# Only D_xx_all/D_xy_all/D_yx_all/D_yy_all vary between Newton
		# iterations -- M1inv_t and every topological block (E10_t,
		# tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y) are fixed for
		# the solver's lifetime, and so is the whole block layout's sparsity
		# pattern (rows/cols below). Building n_elems separate sp.bmat(...)
		# blocks + a fresh COO->CSR sort every Newton iteration (the original
		# approach) is by far the dominant cost here; instead the sparsity
		# pattern is assembled once into a CSRAssemblyCache (first call only)
		# and every call after that just recomputes this small varying data
		# vector and permutes it directly into a CSR matrix -- see
		# CSRAssemblyCache in mimeticMachinery.py.
		varying_data = np.concatenate((
			D_xx_all.reshape(n_elems, -1).ravel(),
			D_xy_all.reshape(n_elems, -1).ravel(),
			D_yx_all.reshape(n_elems, -1).ravel(),
			D_yy_all.reshape(n_elems, -1).ravel(),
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
				dense_block_triplets(off_C, off_C, C, C, D_xx_all)[:2],
				dense_block_triplets(off_C, off_D, C, D, D_xy_all)[:2],
				dense_block_triplets(off_D, off_C, D, C, D_yx_all)[:2],
				dense_block_triplets(off_D, off_D, D, D, D_yy_all)[:2],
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

		angular_momentum_error = np.sum(solution[self.idx_pi_x, :]*solution[self.idx_phi_y, :][msh.nNodes_per_elem:, :] - solution[self.idx_pi_y, :]*solution[self.idx_phi_x, ...][msh.nNodes_per_elem:, :]) + (-solution[self.idx_phi_y, :].flatten()@f[self.idx_phi_x, :].flatten() + solution[self.idx_phi_x, :].flatten()@f[self.idx_phi_y, :].flatten());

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
		ax1.set_ylim([1e-16, 1e-10]);
		ax2.set_ylim([1e-16, 1e-10]);
		ax3.set_ylim([1e-13, 1e-8]);
		ax4.set_ylim([1e-16, 1e-10]);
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

	def main(self, saveSoln = False, plotOn = True, savePlots = False):
		msh = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi, self.case_defObj.dPhi, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem = SEM3DspaceTime(msh);
		soln = Solution(msh, sem, self.case_defObj);
		msh.transfiniteMesh();
		msh.plotMesh();
		plt.show();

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
		mass_error, linear_momentum_x_error, linear_momentum_y_error, angular_momentum_error, energy_error = np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt), np.zeros(self.Ndt);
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
				traction_x[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_x_L_Func(msh.y[left_elem_idx, 0, :, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_R_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_R_Func(msh.y[right_elem_idx, -1, :-1, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_x_R_Func(msh.y[right_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_R_x == 'natural-traction':
				traction_x[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_x_R_Func(msh.y[right_elem_idx, -1, :, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_B_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_B_Func(msh.x[bottom_elem_idx, :-1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_x_B_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
			elif self.case_defObj.BC_B_x == 'natural-traction':
				traction_x[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_x_B_Func(msh.x[bottom_elem_idx, :, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_T_x == 'essential':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_T_Func(msh.x[top_elem_idx, :-1, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_x_T_Func(msh.x[top_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_T_x == 'natural-traction':
				traction_x[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_x_T_Func(msh.x[top_elem_idx, :, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

			if self.case_defObj.BC_L_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_L_Func(msh.y[left_elem_idx, 0, :-1, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_y_L_Func(msh.y[left_elem_idx[-1], 0, -1, :], t_idx*msh.T + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
			elif self.case_defObj.BC_L_y == 'natural-traction':
				traction_y[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_y_L_Func(msh.y[left_elem_idx, 0, :, :], t_idx*msh.T + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(left_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_R_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_R_Func(msh.y[right_elem_idx, -1, :-1, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_y_R_Func(msh.y[right_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_R_y == 'natural-traction':
				traction_y[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_y_R_Func(msh.y[right_elem_idx, -1, :, :], t_idx*msh.T + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_B_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_B_Func(msh.x[bottom_elem_idx, :-1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_y_B_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
			elif self.case_defObj.BC_B_y == 'natural-traction':
				traction_y[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_y_B_Func(msh.x[bottom_elem_idx, :, 0, :], t_idx*msh.T + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			if self.case_defObj.BC_T_y == 'essential':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_T_Func(msh.x[top_elem_idx, :-1, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_y_T_Func(msh.x[top_elem_idx[-1], -1, -1, :], t_idx*msh.T + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif self.case_defObj.BC_T_y == 'natural-traction':
				traction_y[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_y_T_Func(msh.x[top_elem_idx, :, -1, :], t_idx*msh.T + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)*np.einsum('Kjl, l -> Kjl', msh.J[right_elem_idx, -1, -1, :, :], msh.wt)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

			Bc_x = B_x@c_x;
			Bc_y = B_y@c_y;
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;

				# HodgeTensor(psi_v, psi_u, W) is exactly HodgeTensor(psi_u,
				# psi_v, W).T (same weight W, only the two basis arguments
				# swap roles -- H[K,i,j] = sum_q basis_k[i,q] W[q] basis_l[j,q]
				# is symmetric under (basis_k<->basis_l, i<->j)) -- verified
				# numerically to machine precision. So H_yx_* never needs its
				# own batched matmul; it's just H_xy_*'s per-element
				# transpose, halving the number of O(ni*nj*nq) Hodge
				# contractions per Newton iteration.
				H_xy_11 = -self.HodgeTensor(psi_u, psi_v, sigma11*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12 = -self.HodgeTensor(psi_u, psi_v, sigma12*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22 = -self.HodgeTensor(psi_u, psi_v, sigma22*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11 = H_xy_11.transpose(0, 2, 1);
				H_yx_12 = H_xy_12.transpose(0, 2, 1);
				H_yx_22 = H_xy_22.transpose(0, 2, 1);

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
			rho_r[t_idx + 1, ...] = rho0/det_J_new;
			sigma11_r[t_idx + 1, ...] = sigma11;
			sigma12_r[t_idx + 1, ...] = sigma12;
			sigma22_r[t_idx + 1, ...] = sigma22;
			mass_error[t_idx] = (np.einsum('Kxyt, x, y, t ->', rho_r[t_idx + 1, ...]*det_J0*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP));
			linear_momentum_x_error[t_idx], linear_momentum_y_error[t_idx], angular_momentum_error[t_idx], energy_error[t_idx] = self.computeConservation(sys, F, SOLN, solution, msh, sem, E10_t, psi_u, psi_v, psi_t_GLL);

		print('\n');

		soln.twoForms['pi_x'] = pi_x;
		soln.twoForms['pi_y'] = pi_y;
		soln.zeroForms['phi_x'] = phi_x;
		soln.zeroForms['phi_y'] = phi_y;
		soln.oneForms['u_x'] = u_x;
		soln.oneForms['u_y'] = u_y;
		soln.zeroForms_r['rho'] = rho_r;
		soln.aux_quantities['sigma11'] = sigma11_r;
		soln.aux_quantities['sigma12'] = sigma12_r;
		soln.aux_quantities['sigma22'] = sigma22_r;
		soln.conserved_qunatities['mass'] = mass_error;
		soln.conserved_qunatities['linear_momentum_x'] = linear_momentum_x_error;
		soln.conserved_qunatities['linear_momentum_y'] = linear_momentum_y_error;
		soln.conserved_qunatities['angular_momentum'] = angular_momentum_error;
		soln.conserved_qunatities['energy'] = energy_error;

		if saveSoln:
			with open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();

		if plotOn:
			self.postPlot(soln, savePlots = savePlots, conservation_error = True, skip_frames = 20);
		return soln;

	def postPlot(self, soln: Solution, savePlots = False, skip_frames = 1, conservation_error = True):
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
		sigma_v = np.sqrt(soln.aux_quantities['sigma11'][::skip_frames, ...]**2 + soln.aux_quantities['sigma22'][::skip_frames, ...]**2 - soln.aux_quantities['sigma11'][::skip_frames, ...]*soln.aux_quantities['sigma22'][::skip_frames, ...] + 3*soln.aux_quantities['sigma12'][::skip_frames, ...]**2)

		x_max = np.max(phi_x_r);
		x_min = np.min(phi_x_r);
		y_max = np.max(phi_y_r);
		y_min = np.min(phi_y_r);

		def get_curr_frame(t_idx):
			x_curr = phi_x_r[t_idx, :, :, :, -1];
			y_curr = phi_y_r[t_idx, :, :, :, -1];
			u_x_curr = u_x_r[t_idx, :, :, :, -1];
			u_y_curr = u_y_r[t_idx, :, :, :, -1];
			sigma_v_curr = sigma_v[t_idx, :, :, :, -1];

			return x_curr, y_curr, u_x_curr, u_y_curr, sigma_v_curr;

		# ============================================================================
		# Animation of the Flowmap
		# ============================================================================
		from matplotlib.animation import FuncAnimation

		fig = plt.figure(figsize = (6, 8));
		ax = fig.add_subplot(111);

		ax.set_xlim(x_min - 0.05, x_max + 0.05);
		ax.set_ylim(y_min - 0.05, y_max + 0.05);
		ax.set_aspect('equal');
		ax.set_xlabel(r'$x$');
		ax.set_ylabel(r'$y$');

		fig.tight_layout();

		# Time text
		time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);
		skip_mark = (msh.p_hiDOP//msh.p_xy);
		
		def make_mesh_lines(x, y):
			"""Create one Line2D per mesh row/column so they can be updated in place later."""
			lines = [];
			for i in range(x.shape[0]):
				for x_row, y_row in zip(x[i, ::skip_mark, :], y[i, ::skip_mark, :]):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.8, alpha = 0.9);
					lines.append(line);
				for x_row, y_row in zip(x[i, :, ::skip_mark].T, y[i, :, ::skip_mark].T):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.8, alpha = 0.9);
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

		x_curr, y_curr, u_x_curr, u_y_curr, sigma_v_curr = get_curr_frame(0);
		lines = make_mesh_lines(x_curr, y_curr);
		cax1 = ax.scatter(x_curr[:, ::skip_mark, ::skip_mark], y_curr[:, ::skip_mark, ::skip_mark], s = 18, marker = 's', c = sigma_v_curr[:, ::skip_mark, ::skip_mark], cmap = 'viridis', edgecolor = None, alpha = 1.0, vmin = 0, vmax = 50);

		# Carve the colorbar axes directly out of ax's own box (via the divider) so they are
		# always exactly as tall/wide as the main axes and sit flush against it, regardless of
		# how the equal-aspect box is resized.
		from mpl_toolkits.axes_grid1 import make_axes_locatable
		divider = make_axes_locatable(ax);
		cbar_ax_top = divider.append_axes('top', size = '5%', pad = 0.08);
		

		cbar1 = fig.colorbar(cax1, cax = cbar_ax_top, extend = 'both', orientation = 'horizontal');
		cbar_ax_top.xaxis.set_ticks_position('top');
		cbar_ax_top.xaxis.set_label_position('top');
		cbar1.set_label(r'$\sigma_v$');

		fig.tight_layout();


		def update_frame(frame):
			"""Update animation frame."""
			t_idx = frame

			# Get current and reference positions
			x_curr, y_curr, u_x_curr, u_y_curr, sigma_v_curr = get_curr_frame(t_idx);

			update_mesh_lines(lines, x_curr, y_curr);

			cax1.set_offsets(np.column_stack([x_curr[:, ::skip_mark, ::skip_mark].ravel(), y_curr[:, ::skip_mark, ::skip_mark].ravel()]));
			cax1.set_array(sigma_v_curr[:, ::skip_mark, ::skip_mark].ravel());

			# print(t_idx);

			# Update time text
			current_time = t_idx*self.T*skip_frames;
			time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

			return (*lines, cax1, time_text_obj);

		# Create animation
		print("Creating flowmap animation...")
		# anim = FuncAnimation(fig, update_frame, frames = phi_x_r.shape[0], interval = 50, repeat = True);
		# if savePlots: anim.save('%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 24, dpi = 300, writer = 'ffmpeg');

		# fig2 = plt.figure();
		# ax2 = fig2.add_subplot(111);
		# # ax.contour(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
		# ax2.scatter(phi_x_r[-1, :, :, :, -1], phi_y_r[-1, :, :, :, -1], s = 15, edgecolor = 'k', alpha = 1.0);
		# ax2.quiver(phi_x_r[-1, :, :, :, -1].flatten(), phi_y_r[-1, :, :, :, -1].flatten(), u_x_r[-1, :, :, :, -1].flatten(), u_y_r[-1, :, :, :, -1].flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 10);
		# ax2.set_xlim(x_min - 0.05, x_max + 0.05);
		# ax2.set_ylim(y_min - 0.05, y_max + 0.05);
		# ax2.set_aspect('equal');
		# ax2.set_xlabel(r'$x$');
		# ax2.set_ylabel(r'$y$');

		plt.show()

if __name__ == '__main__':
	# Number of elements
	N = 7;
	M = 7;
	Ndt = 16000;
	# Polynomial degree
	p_xy = 3;
	p_t = 1;
	k = 3;
	case_defObj = caseSetup.cooksMembrane();
	solver = hyperelasticSolid3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
	# solver.main(saveSoln = 1, plotOn = 1, savePlots = 1);
	soln = pickle.load(open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	solver.postPlot(soln, savePlots = True, skip_frames = 40);
	# import cProfile
	# cProfile.run('solver.main()', sort = 'cumulative', filename = './T002-hyperelastic_solid_3d_spaceTime/hyperelastic_flow_profile.prof');
