import numpy as np
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime_v2.solution import Solution
from numeriX_spaceTime_v2.mimeticMachinery import CSRAssemblyCache
import importlib
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os
import pickle
flow_module = importlib.import_module('T004-viscous_barotropic_fluid_3d_spaceTime_v2.viscous_flow');
solid_module = importlib.import_module('T002-hyperelastic_solid_3d_spaceTime_v2.hyperelastic_solid');

# ==========================================================================
# ========================= Solver object ==================================
# ==========================================================================
class fsi3DSpaceTimeSolver():
	def __init__(self, N, M, Ndt, p_xy, p_t, k, case_defObj: caseSetup.setUpTemplate, flow_module, solid_module) -> None:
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
		self.saveDir = './T003-fsi_barotropic_fluid_and_hyperelastic_solid_3d_spaceTime_v2/data/%s'%(self.test_name);
		self.figAnimSaveDir = '%s/figs_anim'%self.saveDir;
		if not os.path.isdir(self.saveDir): os.makedirs(self.saveDir);
		if not os.path.isdir(self.figAnimSaveDir): os.makedirs(self.figAnimSaveDir);
		self.tol = 1e-10;
		self.max_iter = 30;
		self.iter_blend_factor = 0.;
		self.anderson_depth = 4;
		self.anderson_reg = 0.;
		self.fluid_solver = flow_module.barotropicFuild3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
		self.solid_solver = solid_module.hyperelasticSolid3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj);
		self._fsiSysCache = None;

	def assembleTopologicalOperators(self, sem: SEM3DspaceTime):
		E10xy = sem.E10_xy();
		E10_t = sem.E10_t();
		tEgamma0_loc_t = sem.tEgamma0_loc_t();
		Egamma0_loc_t = sem.Egamma0_loc();
		return E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t;

	def assembleMetricOperators(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, rho0):
		M1_t = sem.massMatrix(1, weight = rho0, hiDOP = True);
		M1inv_t = sem.massMatrix(1, weight = rho0, inv = True, hiDOP = True);
		return M1_t, M1inv_t;

	def computeSourceTerms(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, fx, fy, test_func):
		source_x = sem.l2innerProduct(test_func, fx[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);
		source_y = sem.l2innerProduct(test_func, fy[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);
		return source_x, source_y;

	def computeHodge(self, basis_k, basis_l, stress_tensor_ij, wx, wy, wt, opt_path = 'greedy'):
		# This contraction is a batched matrix multiply in disguise: for each
		# element K, H[i,j] = sum_{xyt} basis_k[i,xyt] * (stress_tensor_ij*wx*wy*wt)[xyt] * basis_l[j,xyt].
		# np.einsum's generic path doesn't dispatch a repeated (non-contracted)
		# batch index like K to BLAS's batched gemm, but explicit reshape + the
		# `@` operator does (via np.matmul) - substantially faster than the
		# 6-index einsum for the sizes here. This is called 14 times per Newton
		# iteration here (2 fluid pressure + 6 fluid viscous + 6 solid viscous),
		# so the win compounds heavily.
		K, ni = basis_k.shape[0], basis_k.shape[1];
		nj = basis_l.shape[1];
		nq = basis_k.shape[2]*basis_k.shape[3]*basis_k.shape[4];
		quad = stress_tensor_ij*wx[:, np.newaxis, np.newaxis]*wy[np.newaxis, :, np.newaxis]*wt[np.newaxis, np.newaxis, :];
		A = (basis_k*quad[:, np.newaxis, ...]).reshape(K, ni, nq);
		B = basis_l.reshape(K, nj, nq);
		H = A@B.transpose(0, 2, 1);
		return H;
	
	def assembleGlobalSysF_solid(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		sys_solid, rhs_solid = self.solid_solver.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y);
		return sys_solid, rhs_solid;

	def assembleGlobalSysF_fluid(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		sys_fluid, rhs_fluid = self.fluid_solver.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y);
		return sys_fluid, rhs_fluid;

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

	def buildConstraintsVec(self, which, t, msh: mesh3dspaceTimeTransfinite, BC_L_x, BC_R_x, BC_B_x, BC_T_x, BC_L_y, BC_R_y, BC_B_y, BC_T_y):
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
		if BC_L_x == 'essential':
			if which == 'fluid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_L_f_Func(msh.y[left_elem_idx, 0, :-1, :], t + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_x_L_f_Func(msh.y[left_elem_idx[-1], 0, -1, :], t + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
			elif which == 'solid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_L_s_Func(msh.y[left_elem_idx, 0, :-1, :], t + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_x_L_s_Func(msh.y[left_elem_idx[-1], 0, -1, :], t + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
		elif BC_L_x == 'natural-traction':
			if which == 'fluid':
				traction_x[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_x_L_f_Func(msh.y[left_elem_idx, 0, :, :], t + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_x[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_x_L_s_Func(msh.y[left_elem_idx, 0, :, :], t + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
		if BC_R_x == 'essential':
			if which == 'fluid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_R_f_Func(msh.y[right_elem_idx, -1, :-1, :], t + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_x_R_f_Func(msh.y[right_elem_idx[-1], -1, -1, :], t + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif which == 'solid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_R_s_Func(msh.y[right_elem_idx, -1, :-1, :], t + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_x_R_s_Func(msh.y[right_elem_idx[-1], -1, -1, :], t + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
		elif BC_R_x == 'natural-traction':
			if which == 'fluid':
				traction_x[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_x_R_f_Func(msh.y[right_elem_idx, -1, :, :], t + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_x[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_x_R_s_Func(msh.y[right_elem_idx, -1, :, :], t + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
		if BC_B_x == 'essential':
			if which == 'fluid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_B_f_Func(msh.x[bottom_elem_idx, :-1, 0, :], t + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_x_B_f_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
			elif which == 'solid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_B_s_Func(msh.x[bottom_elem_idx, :-1, 0, :], t + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_x_B_s_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
		elif BC_B_x == 'natural-traction':
			if which == 'fluid':
				traction_x[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_x_B_f_Func(msh.x[bottom_elem_idx, :, 0, :], t + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_x[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_x_B_s_Func(msh.x[bottom_elem_idx, :, 0, :], t + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
		if BC_T_x == 'essential':
			if which == 'fluid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_T_f_Func(msh.x[top_elem_idx, :-1, -1, :], t + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_x_T_f_Func(msh.x[top_elem_idx[-1], -1, -1, :], t + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif which == 'solid':
				c_x = np.concatenate((c_x, self.case_defObj.u_x_T_s_Func(msh.x[top_elem_idx, :-1, -1, :], t + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_x_T_s_Func(msh.x[top_elem_idx[-1], -1, -1, :], t + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
		elif BC_T_x == 'natural-traction':
			if which == 'fluid':
				traction_x[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_x_T_f_Func(msh.x[top_elem_idx, :, -1, :], t + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_x[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_x_T_s_Func(msh.x[top_elem_idx, :, -1, :], t + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

		if BC_L_y == 'essential':
			if which == 'fluid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_L_f_Func(msh.y[left_elem_idx, 0, :-1, :], t + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_y_L_f_Func(msh.y[left_elem_idx[-1], 0, -1, :], t + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
			elif which == 'solid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_L_s_Func(msh.y[left_elem_idx, 0, :-1, :], t + msh.t[left_elem_idx, 0, :-1, :]).flatten(), self.case_defObj.u_y_L_s_Func(msh.y[left_elem_idx[-1], 0, -1, :], t + msh.t[left_elem_idx[-1], 0, -1, :]).flatten()));
		elif BC_L_y == 'natural-traction':
			if which == 'fluid':
				traction_y[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_y_L_f_Func(msh.y[left_elem_idx, 0, :, :], t + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(left_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_y[left_node_idx[:, np.newaxis], left_elem_idx] = self.case_defObj.traction_y_L_s_Func(msh.y[left_elem_idx, 0, :, :], t + msh.t[left_elem_idx, 0, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[left_elem_idx, 3, 0, :, :], msh.wy)).reshape(left_elem_idx.shape[0], -1, order = 'F').T;
		if BC_R_y == 'essential':
			if which == 'fluid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_R_f_Func(msh.y[right_elem_idx, -1, :-1, :], t + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_y_R_f_Func(msh.y[right_elem_idx[-1], -1, -1, :], t + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
			elif which == 'solid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_R_s_Func(msh.y[right_elem_idx, -1, :-1, :], t + msh.t[right_elem_idx, -1, :-1, :]).flatten(), self.case_defObj.u_y_R_s_Func(msh.y[right_elem_idx[-1], -1, -1, :], t + msh.t[right_elem_idx[-1], -1, -1, :]).flatten()));
		elif BC_R_y == 'natural-traction':
			if which == 'fluid':
				traction_y[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_y_R_f_Func(msh.y[right_elem_idx, -1, :, :], t + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_y[right_node_idx[:, np.newaxis], right_elem_idx] = self.case_defObj.traction_y_R_s_Func(msh.y[right_elem_idx, -1, :, :], t + msh.t[right_elem_idx, -1, :, :], length = np.einsum('Kjl, j -> Kjl', msh.J[right_elem_idx, 3, -1, :, :], msh.wy)).reshape(right_elem_idx.shape[0], -1, order = 'F').T;
		if BC_B_y == 'essential':
			if which == 'fluid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_B_f_Func(msh.x[bottom_elem_idx, :-1, 0, :], t + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_y_B_f_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
			elif which == 'solid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_B_s_Func(msh.x[bottom_elem_idx, :-1, 0, :], t + msh.t[bottom_elem_idx, :-1, 0, :]).flatten(), self.case_defObj.u_y_B_s_Func(msh.x[bottom_elem_idx[-1], -1, 0, :], t + msh.t[bottom_elem_idx[-1], -1, 0, :]).flatten()));
		elif BC_B_y == 'natural-traction':
			if which == 'fluid':
				traction_y[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_y_B_f_Func(msh.x[bottom_elem_idx, :, 0, :], t + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_y[bottom_node_idx[:, np.newaxis], bottom_elem_idx] = self.case_defObj.traction_y_B_s_Func(msh.x[bottom_elem_idx, :, 0, :], t + msh.t[bottom_elem_idx, :, 0, :], length = np.einsum('Kjl, j -> Kjl', msh.J[bottom_elem_idx, 0, :, 0, :], msh.wx)).reshape(bottom_elem_idx.shape[0], -1, order = 'F').T;
		if BC_T_y == 'essential':
			if which == 'fluid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_T_f_Func(msh.x[top_elem_idx, :-1, -1, :], t + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_y_T_f_Func(msh.x[top_elem_idx[-1], -1, -1, :], t + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
			elif which == 'solid':
				c_y = np.concatenate((c_y, self.case_defObj.u_y_T_s_Func(msh.x[top_elem_idx, :-1, -1, :], t + msh.t[top_elem_idx, :-1, -1, :]).flatten(), self.case_defObj.u_y_T_s_Func(msh.x[top_elem_idx[-1], -1, -1, :], t + msh.t[top_elem_idx[-1], -1, -1, :]).flatten()));
		elif BC_T_y == 'natural-traction':
			if which == 'fluid':
				traction_y[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_y_T_f_Func(msh.x[top_elem_idx, :, -1, :], t + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;
			elif which == 'solid':
				traction_y[top_node_idx[:, np.newaxis], top_elem_idx] = self.case_defObj.traction_y_T_s_Func(msh.x[top_elem_idx, :, -1, :], t + msh.t[top_elem_idx, :, -1, :], length = np.einsum('Kjl, j -> Kjl', msh.J[top_elem_idx, 0, :, -1, :], msh.wx)).reshape(top_elem_idx.shape[0], -1, order = 'F').T;

		return c_x, c_y, traction_x, traction_y;

	def main(self, saveSoln = False):
		msh_fluid = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi_f, self.case_defObj.dPhi_f, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem_fluid = SEM3DspaceTime(msh_fluid);
		msh_fluid.transfiniteMesh();
		msh_solid = mesh3dspaceTimeTransfinite(self.X0, self.X1, self.T, self.N, self.M, self.p_xy, self.p_t, self.case_defObj.Phi_s, self.case_defObj.dPhi_s, self.case_defObj.mapping_parms, self.p_hiDOP);
		sem_solid = SEM3DspaceTime(msh_solid);
		msh_solid.transfiniteMesh();
		soln_fluid = Solution(msh_fluid, sem_fluid, self.case_defObj);
		soln_solid = Solution(msh_solid, sem_solid, self.case_defObj);

		ax_mesh = msh_fluid.plotMesh();
		msh_solid.plotMesh(ax = ax_mesh, color = 'red');
		plt.show();

		# Local index slices for the different types of DoFs
		self.idx_pi_x_st = slice(0, msh_fluid.p_t*msh_fluid.nNodes_per_elem);
		self.idx_pi_y_st = slice(self.idx_pi_x_st.stop, self.idx_pi_x_st.stop + msh_fluid.p_t*msh_fluid.nNodes_per_elem);
		self.idx_phi_x = slice(self.idx_pi_y_st.stop, self.idx_pi_y_st.stop + (msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem);
		self.idx_phi_y = slice(self.idx_phi_x.stop, self.idx_phi_x.stop + (msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem);
		self.idx_pi_x = slice(self.idx_phi_y.stop, self.idx_phi_y.stop + msh_fluid.nNodes_per_elem);
		self.idx_pi_y = slice(self.idx_pi_x.stop, self.idx_pi_x.stop + msh_fluid.nNodes_per_elem);
		self.size_local_sys = self.idx_pi_y.stop;
		self.fluid_solver.size_local_sys = self.size_local_sys;
		self.solid_solver.size_local_sys = self.size_local_sys;

		# Get mimetic topological operators
		E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t = self.assembleTopologicalOperators(sem_fluid);
		Egamma0_x_f, B_x_f = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_x_f, BC_R = self.case_defObj.BC_R_x_f, BC_B = self.case_defObj.BC_B_x_f, BC_T = self.case_defObj.BC_T_x_f);
		Egamma0_y_f, B_y_f = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_y_f, BC_R = self.case_defObj.BC_R_y_f, BC_B = self.case_defObj.BC_B_y_f, BC_T = self.case_defObj.BC_T_y_f);
		Egamma0_x_s, B_x_s = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_x_s, BC_R = self.case_defObj.BC_R_x_s, BC_B = self.case_defObj.BC_B_x_s, BC_T = self.case_defObj.BC_T_x_s);
		Egamma0_y_s, B_y_s = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_y_s, BC_R = self.case_defObj.BC_R_y_s, BC_B = self.case_defObj.BC_B_y_s, BC_T = self.case_defObj.BC_T_y_s);
		
		idx_gammas_f = Egamma0_x_f.shape[0] + Egamma0_y_f.shape[0];
		idx_gammas_s = Egamma0_x_s.shape[0] + Egamma0_y_s.shape[0];

		Egamma0_x_fs, _ = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_B = 'essential');
		Egamma0_y_fs, _ = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_B = 'essential');
		Egamma0_x_sf, _ = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_T = 'essential');
		Egamma0_y_sf, _ = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_T = 'essential');

		Egamma0_y_fs = sp.hstack((Egamma0_y_fs[-(msh_fluid.N*(msh_fluid.p_xy) + 1):, :], np.zeros((msh_fluid.N*(msh_fluid.p_xy) + 1, idx_gammas_f))), format = 'csr');
		Egamma0_x_fs = sp.hstack((Egamma0_x_fs[-(msh_fluid.N*(msh_fluid.p_xy) + 1) + 1:-1, :], np.zeros((msh_fluid.N*(msh_fluid.p_xy) + 1 - 2, idx_gammas_f))), format = 'csr');
		Egamma0_y_sf = sp.hstack((Egamma0_y_sf[-(msh_fluid.N*(msh_fluid.p_xy) + 1):, :], np.zeros((msh_fluid.N*(msh_fluid.p_xy) + 1, idx_gammas_s))), format = 'csr');
		Egamma0_x_sf = sp.hstack((Egamma0_x_sf[-(msh_fluid.N*(msh_fluid.p_xy) + 1) + 1:-1, :], np.zeros((msh_fluid.N*(msh_fluid.p_xy) + 1 - 2, idx_gammas_s))), format = 'csr');

		idx_gammas_fsi = Egamma0_x_fs.shape[0] + Egamma0_y_fs.shape[0];

		# Get initial coniditons and mimetic metric dependent operators (fluid)
		psi0_fluid = sem_fluid.k_formBasis(0, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid, psi_v_fluid, _ = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		_, _, psi_t_GLL_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi, msh_fluid.eta, msh_fluid.tau);

		phi_x0_fluid, phi_y0_fluid = np.tile(msh_fluid.x[:, :, :, 0].reshape(msh_fluid.N*msh_fluid.M, -1, order = 'F').T, (msh_fluid.p_t + 1, 1)), np.tile(msh_fluid.y[:, :, :, 0].reshape(msh_fluid.N*msh_fluid.M, -1, order = 'F').T, (msh_fluid.p_t + 1, 1));
		rho0_fluid = self.case_defObj.rho0_f_Func(sem_fluid.reconstruct(phi_x0_fluid, psi0_fluid), sem_fluid.reconstruct(phi_y0_fluid, psi0_fluid));
		det_J0_fluid = self.fluid_solver.detJacobianCalc(E10xy, phi_x0_fluid, phi_y0_fluid, sem_fluid, psi_u_fluid, psi_v_fluid);
		P_ref = self.case_defObj.P_ref;
		gamma = self.case_defObj.gamma;
		P_ambient = self.case_defObj.P_ambient - P_ref*rho0_fluid**gamma;
		P_W = P_ref*(rho0_fluid/det_J0_fluid)**self.case_defObj.gamma + P_ambient;
		du_x_dx, du_x_dy, du_y_dx, du_y_dy = self.fluid_solver.computeVelocityGradient(E10_t, E10xy, phi_x0_fluid, phi_y0_fluid, sem_fluid, psi_t_GLL_fluid, psi_u_fluid, psi_v_fluid);
		sigma11_fluid, sigma12_fluid, sigma22_fluid = self.fluid_solver.computeCauchyStressVisc(du_x_dx, du_x_dy, du_y_dx, du_y_dy, self.case_defObj.mu_fluid, self.case_defObj.Lambda_fluid);

		_, M1inv_t_fluid = self.assembleMetricOperators(msh_fluid, sem_fluid, rho0_fluid);
		gravity_source_x_fluid, gravity_source_y_fluid = self.computeSourceTerms(msh_fluid, sem_fluid, rho0_fluid*self.case_defObj.gravity_x, rho0_fluid*self.case_defObj.gravity_y, psi0_fluid);

		# Initialise gobal solution vector
		phi_x_fluid, phi_y_fluid = np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_solid.M, self.Ndt + 1));
		phi_x_fluid[:, :, 0] = phi_x0_fluid;
		phi_y_fluid[:, :, 0] = phi_y0_fluid;
		pi_x_fluid, pi_y_fluid = np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1));
		u_x_fluid, u_y_fluid = np.zeros(((msh_fluid.p_t)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1));

		pressure_r = np.zeros((Ndt + 1, *det_J0_fluid.shape));
		pressure_r[0, ...] = P_ref*(rho0_fluid/det_J0_fluid)**gamma;
		rho_r = np.zeros((Ndt + 1, *det_J0_fluid.shape));
		rho_r[0, ...] = rho0_fluid;
		main_block_size_fluid = (self.size_local_sys)*msh_solid.N*msh_solid.M;
		SOLN_fluid = np.zeros(main_block_size_fluid + idx_gammas_f);

		# Get initial coniditons and mimetic metric dependent operators (solid)
		psi0_solid = sem_solid.k_formBasis(0, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		psi_u_solid, psi_v_solid, psi_t_solid = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);

		phi_x0_solid, phi_y0_solid = np.tile(msh_solid.x[:, :, :, 0].reshape(msh_solid.N*msh_solid.M, -1, order = 'F').T, (msh_solid.p_t + 1, 1)), np.tile(msh_solid.y[:, :, :, 0].reshape(msh_solid.N*msh_solid.M, -1, order = 'F').T, (msh_solid.p_t + 1, 1));
		rho0_solid = self.case_defObj.rho0_s_Func(sem_solid.reconstruct(phi_x0_solid, psi0_solid), sem_solid.reconstruct(phi_y0_solid, psi0_solid));
		F11_solid, F12_solid, F21_solid, F22_solid = self.solid_solver.getF(E10xy, phi_x0_solid, phi_y0_solid, sem_solid, psi_u_solid, psi_v_solid);
		det_J0_solid = self.solid_solver.detJacobian(F11_solid, F12_solid, F21_solid, F22_solid);
		sigma11_solid, sigma12_solid, sigma22_solid = self.solid_solver.cauchy_stress(F11_solid, F12_solid, F21_solid, F22_solid, self.case_defObj.mu_solid, self.case_defObj.Lambda_solid);

		_, M1inv_t_solid = self.assembleMetricOperators(msh_solid, sem_solid, rho0_solid);
		gravity_source_x_solid, gravity_source_y_solid = self.computeSourceTerms(msh_solid, sem_solid, rho0_solid*self.case_defObj.gravity_x, rho0_solid*self.case_defObj.gravity_y, psi0_solid);

		pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u_solid, psi_v_solid, det_J0_solid, msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, optimize = 'optimal')[0];

		# Initialise gobal solution vector
		phi_x_solid, phi_y_solid = np.zeros(((msh_solid.p_t + 1)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1)), np.zeros(((msh_solid.p_t + 1)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1));
		phi_x_solid[:, :, 0] = phi_x0_solid;
		phi_y_solid[:, :, 0] = phi_y0_solid;
		pi_x_solid, pi_y_solid = np.zeros(((msh_solid.p_t + 1)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1)), np.zeros(((msh_solid.p_t + 1)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1));
		# pi_x[:msh_solid.nNodes_per_elem, :, 0] = pi_x0;
		# pi_y[:msh_solid.nNodes_per_elem, :, 0] = pi_y0;
		u_x_solid, u_y_solid = np.zeros(((msh_solid.p_t)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1)), np.zeros(((msh_solid.p_t)*msh_solid.nNodes_per_elem, msh_solid.N*msh_solid.M, self.Ndt + 1));

		sigma11_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma11_r[0, ...] = sigma11_solid;
		sigma12_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma12_r[0, ...] = sigma12_solid;
		sigma22_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma22_r[0, ...] = sigma22_solid;
		main_block_size_solid = (self.size_local_sys)*msh_solid.N*msh_solid.M;
		SOLN_solid = np.zeros(main_block_size_solid + idx_gammas_s);

		SOLN = np.concatenate((SOLN_fluid, SOLN_solid, np.zeros(idx_gammas_fsi)));

		# Start time march
		for t_idx in range(self.Ndt):
			iteration = 0;
			resd = 1;
			anderson_g = []
			anderson_f = []
			c_x_fluid, c_y_fluid, traction_x_fluid, traction_y_fluid = self.buildConstraintsVec('fluid', t_idx*msh_fluid.T, msh_fluid, self.case_defObj.BC_L_x_f, self.case_defObj.BC_R_x_f, self.case_defObj.BC_B_x_f, self.case_defObj.BC_T_x_f, self.case_defObj.BC_L_y_f, self.case_defObj.BC_R_y_f, self.case_defObj.BC_B_y_f, self.case_defObj.BC_T_y_f);
			c_x_solid, c_y_solid, traction_x_solid, traction_y_solid = self.buildConstraintsVec('solid', t_idx*msh_solid.T, msh_solid, self.case_defObj.BC_L_x_s, self.case_defObj.BC_R_x_s, self.case_defObj.BC_B_x_s, self.case_defObj.BC_T_x_s, self.case_defObj.BC_L_y_s, self.case_defObj.BC_R_y_s, self.case_defObj.BC_B_y_s, self.case_defObj.BC_T_y_s);
			Bc_x_fluid = B_x_f@c_x_fluid;
			Bc_y_fluid = B_y_f@c_y_fluid;
			Bc_x_solid = B_x_s@c_x_solid;
			Bc_y_solid = B_y_s@c_y_solid;

			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;

				# computeHodge(psi_l, psi_k, W) is exactly computeHodge(psi_k,
				# psi_l, W).T (same weight W, only the two basis arguments
				# swap roles -- H[K,i,j] = sum_q basis_k[i,q] W[q] basis_l[j,q]
				# is symmetric under (basis_k<->basis_l, i<->j)) -- verified
				# numerically to machine precision. So every H_yx* never
				# needs its own batched matmul; it's just H_xy*'s per-element
				# transpose, halving the number of O(ni*nj*nq) Hodge
				# contractions per Newton iteration (14 calls -> 7).
				# fluid hodge tensors
				H_xy_fluid = self.computeHodge(psi_u_fluid, psi_v_fluid, P_W*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_fluid = H_xy_fluid.transpose(0, 2, 1);
				# Viscous stress Hodge matrices
				H_xy_11_fluid = -self.computeHodge(psi_u_fluid, psi_v_fluid, sigma11_fluid*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12_fluid = -self.computeHodge(psi_u_fluid, psi_v_fluid, sigma12_fluid*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22_fluid = -self.computeHodge(psi_u_fluid, psi_v_fluid, sigma22_fluid*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11_fluid = H_xy_11_fluid.transpose(0, 2, 1);
				H_yx_12_fluid = H_xy_12_fluid.transpose(0, 2, 1);
				H_yx_22_fluid = H_xy_22_fluid.transpose(0, 2, 1);

				# solid hodge tensors
				H_xy_11_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma11_solid*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma12_solid*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma22_solid*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11_solid = H_xy_11_solid.transpose(0, 2, 1);
				H_yx_12_solid = H_xy_12_solid.transpose(0, 2, 1);
				H_yx_22_solid = H_xy_22_solid.transpose(0, 2, 1);

				sys_solid, f_solid = self.assembleGlobalSysF_solid(msh_solid, M1inv_t_solid, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x_s, Egamma0_y_s, Bc_x_solid, Bc_y_solid, H_xy_11_solid, H_xy_12_solid, H_xy_22_solid, H_yx_11_solid, H_yx_12_solid, H_yx_22_solid, pi_x_solid[:, :, t_idx], pi_y_solid[:, :, t_idx], phi_x_solid[msh_solid.p_t*msh_solid.nNodes_per_elem:, :, t_idx], phi_y_solid[msh_solid.p_t*msh_solid.nNodes_per_elem:, :, t_idx], gravity_source_x_solid, gravity_source_y_solid, traction_x_solid, traction_y_solid);
				sys_fluid, f_fluid = self.assembleGlobalSysF_fluid(msh_fluid, M1inv_t_fluid, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x_f, Egamma0_y_f, Bc_x_fluid, Bc_y_fluid, H_xy_fluid, H_yx_fluid, H_xy_11_fluid, H_xy_12_fluid, H_xy_22_fluid, H_yx_11_fluid, H_yx_12_fluid, H_yx_22_fluid, pi_x_fluid[:, :, t_idx], pi_y_fluid[:, :, t_idx], phi_x_fluid[msh_fluid.p_t*msh_fluid.nNodes_per_elem:, :, t_idx], phi_y_fluid[msh_fluid.p_t*msh_fluid.nNodes_per_elem:, :, t_idx], gravity_source_x_fluid, gravity_source_y_fluid, traction_x_fluid, traction_y_fluid);

				# sys_fluid/sys_solid now come from each sub-solver's own
				# CSRAssemblyCache (see assembleGlobalSysF in
				# viscous_flow.py/hyperelastic_solid.py), so their
				# .indices/.indptr are identical on every Newton iteration --
				# only .data changes. The 4-block coupling layout below is
				# therefore also fixed for the solver's lifetime (Egamma0_x_fs/
				# Egamma0_y_fs/Egamma0_x_sf/Egamma0_y_sf never change either);
				# rebuilding it via sp.bmat every iteration was pure overhead,
				# so it's cached the same way via CSRAssemblyCache instead of
				# calling sp.bmat every Newton iteration.
				if self._fsiSysCache is None:
					n_fluid = sys_fluid.shape[0];
					n_solid = sys_solid.shape[0];
					g1 = Egamma0_x_fs.shape[0];
					g2 = Egamma0_y_fs.shape[0];
					off_solid = n_fluid;
					off_g1 = n_fluid + n_solid;
					off_g2 = off_g1 + g1;
					full_shape = (off_g2 + g2, off_g2 + g2);

					rows_fluid = np.repeat(np.arange(n_fluid), np.diff(sys_fluid.indptr));
					cols_fluid = sys_fluid.indices;
					rows_solid = off_solid + np.repeat(np.arange(n_solid), np.diff(sys_solid.indptr));
					cols_solid = off_solid + sys_solid.indices;

					def coupling_block(row_off, col_off, mat, sign = 1.0):
						coo = mat.tocoo();
						return row_off + coo.row, col_off + coo.col, sign*coo.data;

					coupling_parts = [
						coupling_block(0, off_g1, Egamma0_x_fs.T),
						coupling_block(0, off_g2, Egamma0_y_fs.T),
						coupling_block(off_solid, off_g1, Egamma0_x_sf.T, -1.0),
						coupling_block(off_solid, off_g2, Egamma0_y_sf.T, -1.0),
						coupling_block(off_g1, 0, Egamma0_x_fs),
						coupling_block(off_g1, off_solid, Egamma0_x_sf, -1.0),
						coupling_block(off_g2, 0, Egamma0_y_fs),
						coupling_block(off_g2, off_solid, Egamma0_y_sf, -1.0),
					];

					self._fsi_coupling_data = np.concatenate([p[2] for p in coupling_parts]);
					rows_all = np.concatenate([rows_fluid, rows_solid] + [p[0] for p in coupling_parts]);
					cols_all = np.concatenate([cols_fluid, cols_solid] + [p[1] for p in coupling_parts]);
					self._fsiSysCache = CSRAssemblyCache(rows_all, cols_all, full_shape);

				full_data = np.concatenate((sys_fluid.data, sys_solid.data, self._fsi_coupling_data));
				sys = self._fsiSysCache.assemble(full_data);
				rhs = np.concatenate((f_fluid, f_solid, np.zeros(idx_gammas_fsi)));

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
				# SOLN = la.spsolve(sys, rhs)

				solution_fluid = SOLN[:main_block_size_fluid].reshape(-1, msh_fluid.N*msh_fluid.M, order = 'F');
				solution_solid = SOLN[main_block_size_fluid + idx_gammas_f:main_block_size_fluid + main_block_size_solid + idx_gammas_f].reshape(-1, msh_solid.N*msh_solid.M, order = 'F');

				phi_x_new_fluid = solution_fluid[self.idx_phi_x, :]
				phi_y_new_fluid = solution_fluid[self.idx_phi_y, :]
				phi_x_new_solid = solution_solid[self.idx_phi_x, :]
				phi_y_new_solid = solution_solid[self.idx_phi_y, :]

				det_J_new_fluid = self.fluid_solver.detJacobianCalc(E10xy, phi_x_new_fluid, phi_y_new_fluid, sem_fluid, psi_u_fluid, psi_v_fluid);
				P_W = P_ref*(rho0_fluid/det_J_new_fluid)**gamma + P_ambient;
				du_x_dx, du_x_dy, du_y_dx, du_y_dy = self.fluid_solver.computeVelocityGradient(E10_t, E10xy, phi_x_new_fluid, phi_y_new_fluid, sem_fluid, psi_t_GLL_fluid, psi_u_fluid, psi_v_fluid);
				sigma11_fluid, sigma12_fluid, sigma22_fluid = self.fluid_solver.computeCauchyStressVisc(du_x_dx, du_x_dy, du_y_dx, du_y_dy, self.case_defObj.mu_fluid, self.case_defObj.Lambda_fluid);

				F11_new, F12_new, F21_new, F22_new = self.solid_solver.getF(E10xy, phi_x_new_solid, phi_y_new_solid, sem_solid, psi_u_solid, psi_v_solid);
				det_J_new_solid = self.solid_solver.detJacobian(F11_new, F12_new, F21_new, F22_new);
				sigma11_solid, sigma12_solid, sigma22_solid = self.solid_solver.cauchy_stress(F11_new, F12_new, F21_new, F22_new, self.case_defObj.mu_solid, self.case_defObj.Lambda_solid);

				resd = np.linalg.norm(det_J_new_fluid - det_J0_fluid);
				det_J0_fluid = det_J_new_fluid.copy();
				print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration:2},		residual: {resd:0.4e}', end = '\r');

			pi_x_fluid[:msh_fluid.nNodes_per_elem, :, t_idx + 1] = solution_fluid[self.idx_pi_x, :].copy();
			pi_y_fluid[:msh_fluid.nNodes_per_elem, :, t_idx + 1] = solution_fluid[self.idx_pi_y, :].copy();
			phi_x_fluid[:, :, t_idx + 1] = solution_fluid[self.idx_phi_x, :].copy();
			phi_y_fluid[:, :, t_idx + 1] = solution_fluid[self.idx_phi_y, :].copy();
			u_x_fluid[:, :, t_idx + 1] = E10_t@phi_x_fluid[:, :, t_idx + 1];
			u_y_fluid[:, :, t_idx + 1] = E10_t@phi_y_fluid[:, :, t_idx + 1];
			pressure_r[t_idx + 1, ...] = (self.case_defObj.P_ref*((rho0_fluid/det_J_new_fluid)**self.case_defObj.gamma));
			rho_r[t_idx + 1, ...] = rho0_fluid/det_J_new_fluid;

			pi_x_solid[:msh_solid.nNodes_per_elem, :, t_idx + 1] = solution_solid[self.idx_pi_x, :].copy();
			pi_y_solid[:msh_solid.nNodes_per_elem, :, t_idx + 1] = solution_solid[self.idx_pi_y, :].copy();
			phi_x_solid[:, :, t_idx + 1] = solution_solid[self.idx_phi_x, :].copy();
			phi_y_solid[:, :, t_idx + 1] = solution_solid[self.idx_phi_y, :].copy();
			u_x_solid[:, :, t_idx + 1] = E10_t@phi_x_solid[:, :, t_idx + 1];
			u_y_solid[:, :, t_idx + 1] = E10_t@phi_y_solid[:, :, t_idx + 1];
			sigma11_r[t_idx + 1, ...] = sigma11_solid;
			sigma12_r[t_idx + 1, ...] = sigma12_solid;
			sigma22_r[t_idx + 1, ...] = sigma22_solid;

		print('\n');

		soln_fluid.zeroForms['phi_x'] = phi_x_fluid;
		soln_fluid.zeroForms['phi_y'] = phi_y_fluid;
		soln_fluid.oneForms['u_x'] = u_x_fluid;
		soln_fluid.oneForms['u_y'] = u_y_fluid;
		soln_fluid.zeroForms_r['pressure'] = pressure_r;
		soln_fluid.zeroForms_r['rho'] = rho_r;

		soln_solid.zeroForms['phi_x'] = phi_x_solid;
		soln_solid.zeroForms['phi_y'] = phi_y_solid;
		soln_solid.oneForms['u_x'] = u_x_solid;
		soln_solid.oneForms['u_y'] = u_y_solid;
		soln_solid.oneForms_r['sigma11'] = sigma11_r;
		soln_solid.oneForms_r['sigma12'] = sigma12_r;
		soln_solid.oneForms_r['sigma22'] = sigma22_r;

		if saveSoln:
			with open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln_fluid, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
			with open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln_solid, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
		
		self.animateFlowmap(soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid);
		
		return soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid;

	def animateFlowmap(self, soln_fluid, soln_solid, msh_fluid: mesh3dspaceTimeTransfinite, msh_solid: mesh3dspaceTimeTransfinite, sem_fluid: SEM3DspaceTime, sem_solid: SEM3DspaceTime, skip_frames = 100):
		t_nan = np.where(np.isnan(soln_fluid.zeroForms['phi_x']))[-1][0] - 1;

		# phi_x_fluid = soln_fluid.zeroForms['phi_x'][..., :t_nan];
		# phi_y_fluid = soln_fluid.zeroForms['phi_y'][..., :t_nan];
		# u_x_fluid = soln_fluid.oneForms['u_x'][..., :t_nan];
		# u_y_fluid = soln_fluid.oneForms['u_y'][..., :t_nan];
		# pressure_r = soln_fluid.zeroForms_r['pressure'][:t_nan, ...];
		# rho_r = soln_fluid.zeroForms_r['rho'][:t_nan, ...];

		# phi_x_solid = soln_solid.zeroForms['phi_x'][..., :t_nan];
		# phi_y_solid = soln_solid.zeroForms['phi_y'][..., :t_nan];
		# u_x_solid = soln_solid.oneForms['u_x'][..., :t_nan];
		# u_y_solid = soln_solid.oneForms['u_y'][..., :t_nan];
		# sigma11_r = soln_solid.oneForms_r['sigma11'][:t_nan, ...];
		# sigma12_r = soln_solid.oneForms_r['sigma12'][:t_nan, ...];
		# sigma22_r = soln_solid.oneForms_r['sigma22'][:t_nan, ...];

		phi_x_fluid = soln_fluid.zeroForms['phi_x'][..., :t_nan:skip_frames];
		phi_y_fluid = soln_fluid.zeroForms['phi_y'][..., :t_nan:skip_frames];
		u_x_fluid = soln_fluid.oneForms['u_x'][..., :t_nan:skip_frames];
		u_y_fluid = soln_fluid.oneForms['u_y'][..., :t_nan:skip_frames];
		pressure_r = soln_fluid.zeroForms_r['pressure'][:t_nan:skip_frames, ...];
		rho_r = soln_fluid.zeroForms_r['rho'][:t_nan:skip_frames, ...];

		phi_x_solid = soln_solid.zeroForms['phi_x'][..., :t_nan:skip_frames];
		phi_y_solid = soln_solid.zeroForms['phi_y'][..., :t_nan:skip_frames];
		u_x_solid = soln_solid.oneForms['u_x'][..., :t_nan:skip_frames];
		u_y_solid = soln_solid.oneForms['u_y'][..., :t_nan:skip_frames];
		sigma_v = np.sqrt(soln_solid.oneForms_r['sigma11'][:t_nan:skip_frames, ...]**2 + soln_solid.oneForms_r['sigma22'][:t_nan:skip_frames, ...]**2 - soln_solid.oneForms_r['sigma11'][:t_nan:skip_frames, ...]*soln_solid.oneForms_r['sigma22'][:t_nan:skip_frames, ...] + 3*soln_solid.oneForms_r['sigma12'][:t_nan:skip_frames, ...]**2)

		del soln_fluid, soln_solid;

		# E10xy = sem_fluid.E10_xy();
		# E10_t = sem_fluid.E10_t();
		psi0_fluid = sem_fluid.k_formBasis(0, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid, psi_v_fluid, psi_t_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		# _, _, psi_t_GLL_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi, msh_fluid.eta, msh_fluid.tau);
		psi0_solid = sem_solid.k_formBasis(0, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		_, _, psi_t_solid = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);


		phi_x_fluid_r = sem_fluid.reconstruct(phi_x_fluid, psi0_fluid);
		phi_y_fluid_r = sem_fluid.reconstruct(phi_y_fluid, psi0_fluid);
		u_x_fluid_r = sem_fluid.reconstruct(u_x_fluid, psi_t_fluid);
		u_y_fluid_r = sem_fluid.reconstruct(u_y_fluid, psi_t_fluid);

		phi_x_solid_r = sem_solid.reconstruct(phi_x_solid, psi0_solid);
		phi_y_solid_r = sem_solid.reconstruct(phi_y_solid, psi0_solid);
		u_x_solid_r = sem_solid.reconstruct(u_x_solid, psi_t_solid);
		u_y_solid_r = sem_solid.reconstruct(u_y_solid, psi_t_solid);

		x_max = max(np.max(phi_x_fluid_r), np.max(phi_x_solid_r));
		x_min = min(np.min(phi_x_fluid_r), np.min(phi_x_solid_r));
		y_max = max(np.max(phi_y_fluid_r), np.max(phi_y_solid_r));
		y_min = min(np.min(phi_y_fluid_r), np.min(phi_y_solid_r));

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
		rho_levels = np.linspace(0.0, 1.0, 20);
		# pressure_levels = np.linspace(pressure_r.min(), pressure_r.max(), 10);
		pressure_levels = np.linspace(95, 105, 10);
		sigma_levels = np.linspace(1, 15, 20);
		# rho_levels = np.linspace(1, 5, 10);
		# pressure_levels = np.linspace(30, 70, 20);
		# sigma_levels = np.linspace(-50, 50, 50);

		def update_frame(frame):
			"""Update animation frame."""
			t_idx = frame

			# Get current and reference positions
			x_curr_fluid = phi_x_fluid_r[t_idx, :, :, :, -1];
			y_curr_fluid = phi_y_fluid_r[t_idx, :, :, :, -1];
			u_x_curr_fluid = u_x_fluid_r[t_idx, :, :, :, -1];
			u_y_curr_fluid = u_y_fluid_r[t_idx, :, :, :, -1];
			pressure_curr = pressure_r[t_idx, :, :, :, -1];
			rho_curr = rho_r[t_idx, :, :, :, -1];
			# _, du_x_dy, du_y_dx, _ = self.fluid_solver.computeVelocityGradient(E10_t, E10xy, phi_x_fluid[..., t_idx], phi_y_fluid[..., t_idx], sem_fluid, psi_t_GLL_fluid, psi_u_fluid, psi_v_fluid);
			# omega_curr = du_x_dy[..., -1] - du_y_dx[..., -1];

			x_curr_solid = phi_x_solid_r[t_idx, :, :, :, -1];
			y_curr_solid = phi_y_solid_r[t_idx, :, :, :, -1];
			u_x_curr_solid = u_x_solid_r[t_idx, :, :, :, -1];
			u_y_curr_solid = u_y_solid_r[t_idx, :, :, :, -1];
			sigma_v_curr = sigma_v[t_idx, :, :, :, -1];
			# rho_r_curr = rho_r[t_idx, :, :, :, -1];

			u_mag_fluid = np.sqrt(u_x_curr_fluid**2 + u_y_curr_fluid**2);
			u_mag_solid = np.sqrt(u_x_curr_solid**2 + u_y_curr_solid**2);
			# Clear axes for redraw
			ax.clear();

			# Plot 1: Current flowmap positions
			# ax.contour(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			cax0 = ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit((u_x_curr_fluid**2 + u_y_curr_fluid**2)**0.5), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit(omega_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit(rho_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit(pressure_curr), cmap = 'inferno', levels = pressure_levels, extend = 'both');
			# ax.scatter(x_curr_fluid, y_curr_fluid, s = 15, c = u_mag_fluid, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
			# ax.quiver(x_curr_fluid.flatten(), y_curr_fluid.flatten(), u_x_curr_fluid.flatten(), u_y_curr_fluid.flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 5);
			cax1 = ax.contourf(msh_solid.gridit(x_curr_solid), msh_solid.gridit(y_curr_solid), msh_solid.gridit(sigma_v_curr), cmap = 'viridis', levels = sigma_levels, extend = 'both');
			# ax.scatter(x_curr_solid, y_curr_solid, s = 5, c = u_mag_solid, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
			# ax.quiver(x_curr_solid.flatten(), y_curr_solid.flatten(), u_x_curr_solid.flatten(), u_y_curr_solid.flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 10);
			ax.set_xlim(x_min - 0.05, x_max + 0.05);
			ax.set_ylim(y_min - 0.05, y_max + 0.05);
			ax.set_aspect('equal');
			ax.set_xlabel(r'$x$');
			ax.set_ylabel(r'$y$');

			# Update time text
			current_time = t_idx*self.T*skip_frames;
			time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

			return fig,

		# Create animation
		print("Creating flowmap animation...")
		anim = FuncAnimation(fig, update_frame, frames = phi_x_solid.shape[-1], interval = 50, repeat = True);
		anim.save('%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 24, dpi = 300, writer = 'ffmpeg');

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

		plt.show();
	
	def animateFancyFlowmap(self, soln_fluid, soln_solid, msh_fluid: mesh3dspaceTimeTransfinite, msh_solid: mesh3dspaceTimeTransfinite, sem_fluid: SEM3DspaceTime, sem_solid: SEM3DspaceTime, skip_frames = 100):
		phi_x_fluid = soln_fluid.zeroForms['phi_x'][..., ::skip_frames];
		phi_y_fluid = soln_fluid.zeroForms['phi_y'][..., ::skip_frames];
		u_x_fluid = soln_fluid.oneForms['u_x'][..., ::skip_frames];
		u_y_fluid = soln_fluid.oneForms['u_y'][..., ::skip_frames];
		pressure_r = soln_fluid.zeroForms_r['pressure'][::skip_frames, ...];
		rho_r = soln_fluid.zeroForms_r['rho'][::skip_frames, ...];

		phi_x_solid = soln_solid.zeroForms['phi_x'][..., ::skip_frames];
		phi_y_solid = soln_solid.zeroForms['phi_y'][..., ::skip_frames];
		u_x_solid = soln_solid.oneForms['u_x'][..., ::skip_frames];
		u_y_solid = soln_solid.oneForms['u_y'][..., ::skip_frames];
		sigma_v = np.sqrt(soln_solid.oneForms_r['sigma11'][::skip_frames, ...]**2 + soln_solid.oneForms_r['sigma22'][::skip_frames, ...]**2 - soln_solid.oneForms_r['sigma11'][::skip_frames, ...]*soln_solid.oneForms_r['sigma22'][::skip_frames, ...] + 3*soln_solid.oneForms_r['sigma12'][::skip_frames, ...]**2)

		del soln_fluid, soln_solid;

		# E10xy = sem_fluid.E10_xy();
		# E10_t = sem_fluid.E10_t();
		psi0_fluid = sem_fluid.k_formBasis(0, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid, psi_v_fluid, psi_t_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		# _, _, psi_t_GLL_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi, msh_fluid.eta, msh_fluid.tau);
		psi0_solid = sem_solid.k_formBasis(0, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		_, _, psi_t_solid = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);


		phi_x_fluid_r = sem_fluid.reconstruct(phi_x_fluid, psi0_fluid);
		phi_y_fluid_r = sem_fluid.reconstruct(phi_y_fluid, psi0_fluid);
		u_x_fluid_r = sem_fluid.reconstruct(u_x_fluid, psi_t_fluid);
		u_y_fluid_r = sem_fluid.reconstruct(u_y_fluid, psi_t_fluid);

		phi_x_solid_r = sem_solid.reconstruct(phi_x_solid, psi0_solid);
		phi_y_solid_r = sem_solid.reconstruct(phi_y_solid, psi0_solid);
		u_x_solid_r = sem_solid.reconstruct(u_x_solid, psi_t_solid);
		u_y_solid_r = sem_solid.reconstruct(u_y_solid, psi_t_solid);

		x_max = max(np.max(phi_x_fluid_r), np.max(phi_x_solid_r));
		x_min = min(np.min(phi_x_fluid_r), np.min(phi_x_solid_r));
		y_max = max(np.max(phi_y_fluid_r), np.max(phi_y_solid_r));
		y_min = min(np.min(phi_y_fluid_r), np.min(phi_y_solid_r));

		def get_curr_frame(t_idx):
			x_curr_fluid = phi_x_fluid_r[t_idx, :, :, :, -1];
			y_curr_fluid = phi_y_fluid_r[t_idx, :, :, :, -1];
			u_x_curr_fluid = u_x_fluid_r[t_idx, :, :, :, -1];
			u_y_curr_fluid = u_y_fluid_r[t_idx, :, :, :, -1];
			pressure_curr = pressure_r[t_idx, :, :, :, -1];

			x_curr_solid = phi_x_solid_r[t_idx, :, :, :, -1];
			y_curr_solid = phi_y_solid_r[t_idx, :, :, :, -1];
			u_x_curr_solid = u_x_solid_r[t_idx, :, :, :, -1];
			u_y_curr_solid = u_y_solid_r[t_idx, :, :, :, -1];
			sigma_v_curr = sigma_v[t_idx, :, :, :, -1];
			return x_curr_fluid, y_curr_fluid, u_x_curr_fluid, u_y_curr_fluid, pressure_curr, x_curr_solid, y_curr_solid, u_x_curr_solid, u_y_curr_solid, sigma_v_curr;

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

		skip_mark = (msh_fluid.p_hiDOP//msh_fluid.p_xy);

		def make_mesh_lines(x, y):
			"""Create one Line2D per mesh row/column so they can be updated in place later."""
			lines = [];
			for i in range(x.shape[0]):
				for x_row, y_row in zip(x[i, ::skip_mark, :], y[i, ::skip_mark, :]):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.8, alpha = 0.8);
					lines.append(line);
				for x_row, y_row in zip(x[i, :, ::skip_mark].T, y[i, :, ::skip_mark].T):
					line, = ax.plot(x_row, y_row, 'k-', linewidth = 0.8, alpha = 0.8);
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

		x_curr_fluid, y_curr_fluid, u_x_curr_fluid, u_y_curr_fluid, pressure_curr, x_curr_solid, y_curr_solid, u_x_curr_solid, u_y_curr_solid, sigma_v_curr = get_curr_frame(0);
		fluid_lines = make_mesh_lines(x_curr_fluid, y_curr_fluid);
		solid_lines = make_mesh_lines(x_curr_solid, y_curr_solid);
		cax1 = ax.scatter(x_curr_fluid[:, ::skip_mark, ::skip_mark], y_curr_fluid[:, ::skip_mark, ::skip_mark], s = 20, marker = 'd', c = pressure_curr[:, ::skip_mark, ::skip_mark], cmap = 'seismic', edgecolor = None, alpha = 1.0, vmin = 5, vmax = 20);
		cax2 = ax.scatter(x_curr_solid[:, ::skip_mark, ::skip_mark], y_curr_solid[:, ::skip_mark, ::skip_mark], s = 20, marker = 's', c = sigma_v_curr[:, ::skip_mark, ::skip_mark], cmap = 'viridis', edgecolor = None, alpha = 1.0, vmin = 0, vmax = 15);

		# Carve the colorbar axes directly out of ax's own box (via the divider) so they are
		# always exactly as tall/wide as the main axes and sit flush against it, regardless of
		# how the equal-aspect box is resized.
		from mpl_toolkits.axes_grid1 import make_axes_locatable
		divider = make_axes_locatable(ax);
		cbar_ax_right = divider.append_axes('right', size = '5%', pad = 0.08);
		cbar_ax_top = divider.append_axes('top', size = '5%', pad = 0.08);

		cbar1 = fig.colorbar(cax1, cax = cbar_ax_right, extend = 'both', orientation = 'vertical');
		cbar2 = fig.colorbar(cax2, cax = cbar_ax_top, extend = 'both', orientation = 'horizontal');
		cbar_ax_top.xaxis.set_ticks_position('top');
		cbar_ax_top.xaxis.set_label_position('top');
		cbar1.set_label(r'$P$', rotation = 0);
		cbar2.set_label(r'$\sigma_v$');

		fig.tight_layout();


		def update_frame(frame):
			"""Update animation frame."""
			t_idx = frame

			# Get current and reference positions
			x_curr_fluid, y_curr_fluid, u_x_curr_fluid, u_y_curr_fluid, pressure_curr, x_curr_solid, y_curr_solid, u_x_curr_solid, u_y_curr_solid, sigma_v_curr = get_curr_frame(t_idx);

			update_mesh_lines(fluid_lines, x_curr_fluid, y_curr_fluid);
			update_mesh_lines(solid_lines, x_curr_solid, y_curr_solid);

			cax1.set_offsets(np.column_stack([x_curr_fluid[:, ::skip_mark, ::skip_mark].ravel(), y_curr_fluid[:, ::skip_mark, ::skip_mark].ravel()]));
			cax1.set_array(pressure_curr[:, ::skip_mark, ::skip_mark].ravel());
			cax2.set_offsets(np.column_stack([x_curr_solid[:, ::skip_mark, ::skip_mark].ravel(), y_curr_solid[:, ::skip_mark, ::skip_mark].ravel()]));
			cax2.set_array(sigma_v_curr[:, ::skip_mark, ::skip_mark].ravel());

			# print(t_idx);

			# Update time text
			current_time = t_idx*self.T*skip_frames;
			time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

			return (*fluid_lines, *solid_lines, cax1, cax2, time_text_obj);

		# Create animation
		print("Creating flowmap animation...")
		anim = FuncAnimation(fig, update_frame, frames = phi_x_solid.shape[-1], interval = 50, repeat = True);
		anim.save('%s/fancy_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 24, dpi = 300, writer = 'ffmpeg');

		plt.show();

if __name__ == '__main__':
	# Number of elements
	N = 6;
	M = 4;
	Ndt = 40000;
	# Polynomial degree
	p_xy = 4;
	p_t = 1;
	k = 4;
	case_defObj = caseSetup.pistonTest();
	solver = fsi3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj, flow_module, solid_module);
	# solver.main(saveSoln = 1);
	soln_fluid = pickle.load(open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	soln_solid = pickle.load(open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	msh_fluid = soln_fluid.mesh;
	msh_solid = soln_solid.mesh;
	sem_fluid = soln_fluid.sem;
	sem_solid = soln_solid.sem;
	solver.animateFancyFlowmap(soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid, skip_frames = 100);
