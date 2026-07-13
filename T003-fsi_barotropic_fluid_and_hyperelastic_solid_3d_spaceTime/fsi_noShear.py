import numpy as np
from numeriX_spaceTime._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime.solution import Solution
import importlib
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la
import caseSetup
import os
import pickle
flow_module = importlib.import_module('T001-barotropic_fluid_3d_spaceTime.barotropic_flow');
solid_module = importlib.import_module('T002-hyperelastic_solid_3d_spaceTime.hyperelastic_solid');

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
		self.saveDir = './T003-fsi_barotropic_fluid_and_hyperelastic_solid_3d_spaceTime/data_noShear/%s'%(self.test_name);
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
		H = np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', basis_k, basis_l, stress_tensor_ij, wx, wy, wt, optimize = opt_path);
		return H;
	
	def assembleGlobalSysF_solid(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y):
		sys_solid, rhs_solid = self.solid_solver.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy_11, H_xy_12, H_xy_22, H_yx_11, H_yx_12, H_yx_22, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x, traction_y);
		return sys_solid, rhs_solid;

	def assembleGlobalSysF_fluid(self, msh: mesh3dspaceTimeTransfinite, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x_fluid, traction_y_fluid):
		sys_fluid, rhs_fluid = self.fluid_solver.assembleGlobalSysF(msh, M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, Bc_x, Bc_y, H_xy, H_yx, pi_x, pi_y, phi_x, phi_y, source_x, source_y, traction_x_fluid, traction_y_fluid);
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

	def buildNormalConstraintInterface(self, E10_t_fluid, E10_t_solid, psi_t_fluid_interface, psi_t_solid_interface, F11_fluid, F12_fluid, F11_solid, F12_solid, msh_fluid: mesh3dspaceTimeTransfinite, msh_solid: mesh3dspaceTimeTransfinite, sem_fluid: SEM3DspaceTime, sem_solid: SEM3DspaceTime):
		nConstraints_per_elem = psi_t_fluid_interface.shape[1];
		nConstraints = psi_t_fluid_interface.shape[0]*nConstraints_per_elem;
		Egamma0_fluid = np.zeros((nConstraints, msh_fluid.N*msh_fluid.M*self.size_local_sys + self.idx_gammas_f));
		Egamma0_solid = np.zeros((nConstraints, msh_solid.N*msh_solid.M*self.size_local_sys + self.idx_gammas_s));
		one = np.array([1]);
	
		interface_elems_fluid = np.arange(msh_fluid.N);
		interface_elems_solid = np.arange(msh_solid.N*(msh_solid.M - 1), msh_solid.N*msh_solid.M, 1);

		for elem in range(msh_fluid.N):
			normal_x_fluid = F12_fluid[interface_elems_fluid[elem], :, [0], :]/(F12_fluid[interface_elems_fluid[elem], :, [0], :]**2 + F11_fluid[interface_elems_fluid[elem], :, [0], :]**2)**0.5;
			normal_y_fluid = -F11_fluid[interface_elems_fluid[elem], :, [0], :]/(F12_fluid[interface_elems_fluid[elem], :, [0], :]**2 + F11_fluid[interface_elems_fluid[elem], :, [0], :]**2)**0.5;
			metric_fluid = ((msh_fluid.J_hiDOP[interface_elems_fluid[elem], 2, :, [0], :]*msh_fluid.J_hiDOP[interface_elems_fluid[elem], 4, :, [0], :])**2 + (msh_fluid.J_hiDOP[interface_elems_fluid[elem], 0, :, [0], :]*msh_fluid.J_hiDOP[interface_elems_fluid[elem], 4, :, [0], :])**2)**0.5;
			
			# M1t_inv = np.linalg.inv(sem_fluid.l2innerProduct(psi_t_fluid_interface[elem, ...], psi_t_fluid_interface[elem, ...], msh_fluid.wx_hiDOP, one, msh_fluid.wt_hiDOP, metric_fluid));
			constraint_x_fluid = sem_fluid.l2innerProduct(psi_t_fluid_interface[elem, ...], psi_t_fluid_interface[elem, ...], msh_fluid.wx_hiDOP, one, msh_fluid.wt_hiDOP, normal_x_fluid*metric_fluid)@E10_t_fluid;
			Egamma0_fluid[elem*nConstraints_per_elem:(elem + 1)*nConstraints_per_elem, self.idx_phi_x.start + interface_elems_fluid[elem]*self.size_local_sys:self.idx_phi_x.start + interface_elems_fluid[elem]*self.size_local_sys + msh_fluid.nNodes_per_elem*(msh_fluid.p_t + 1)] = constraint_x_fluid;

			constraint_y_fluid = sem_fluid.l2innerProduct(psi_t_fluid_interface[elem, ...], psi_t_fluid_interface[elem, ...], msh_fluid.wx_hiDOP, one, msh_fluid.wt_hiDOP, normal_y_fluid*metric_fluid)@E10_t_fluid;
			Egamma0_fluid[elem*nConstraints_per_elem:(elem + 1)*nConstraints_per_elem, self.idx_phi_y.start + interface_elems_fluid[elem]*self.size_local_sys:self.idx_phi_y.start + interface_elems_fluid[elem]*self.size_local_sys + msh_fluid.nNodes_per_elem*(msh_fluid.p_t + 1)] = constraint_y_fluid;

			normal_x_solid = -F12_solid[interface_elems_solid[elem], :, [-1], :]/(F12_solid[interface_elems_solid[elem], :, [-1], :]**2 + F11_solid[interface_elems_solid[elem], :, [-1], :]**2)**0.5;
			normal_y_solid = F11_solid[interface_elems_solid[elem], :, [-1], :]/(F12_solid[interface_elems_solid[elem], :, [-1], :]**2 + F11_solid[interface_elems_solid[elem], :, [-1], :]**2)**0.5;
			metric_solid = ((msh_solid.J_hiDOP[interface_elems_solid[elem], 2, :, [0], :]*msh_solid.J_hiDOP[interface_elems_solid[elem], 4, :, [-1], :])**2 + (msh_solid.J_hiDOP[interface_elems_solid[elem], 0, :, [0], :]*msh_solid.J_hiDOP[interface_elems_solid[elem], 4, :, [-1], :])**2)**0.5;
			
			constraint_x_solid = sem_solid.l2innerProduct(psi_t_solid_interface[elem, ...], psi_t_solid_interface[elem, ...], msh_solid.wx_hiDOP, one, msh_solid.wt_hiDOP, normal_x_solid*metric_solid)@E10_t_solid;
			Egamma0_solid[elem*nConstraints_per_elem:(elem + 1)*nConstraints_per_elem, self.idx_phi_x.start + interface_elems_solid[elem]*self.size_local_sys:self.idx_phi_x.start + interface_elems_solid[elem]*self.size_local_sys + msh_solid.nNodes_per_elem*(msh_solid.p_t + 1)] = constraint_x_solid;
			
			constraint_y_solid = sem_solid.l2innerProduct(psi_t_solid_interface[elem, ...], psi_t_solid_interface[elem, ...], msh_solid.wx_hiDOP, one, msh_solid.wt_hiDOP, normal_y_solid*metric_solid)@E10_t_solid;
			Egamma0_solid[elem*nConstraints_per_elem:(elem + 1)*nConstraints_per_elem, self.idx_phi_y.start + interface_elems_solid[elem]*self.size_local_sys:self.idx_phi_y.start + interface_elems_solid[elem]*self.size_local_sys + msh_solid.nNodes_per_elem*(msh_solid.p_t + 1)] = constraint_y_solid;

		# Egamma0_fluid = np.delete(Egamma0_fluid, (np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy + 1, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel(), axis = 0);
		# Egamma0_solid = np.delete(Egamma0_solid, (np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy + 1, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel(), axis = 0);
		# Egamma0_fluid = np.delete(Egamma0_fluid, (np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel(), axis = 0);
		# Egamma0_solid = np.delete(Egamma0_solid, (np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel(), axis = 0);

		j = np.vstack(((np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel(), 
					  		(np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_fluid.p_xy + 1, msh_fluid.N*(msh_fluid.p_xy + 1) - 1, msh_fluid.p_xy + 1)).ravel())).T.flatten();
		i = np.repeat(np.arange(j.shape[0]//2), 2);
		v = np.vstack((-np.ones(i.shape[0]//2), np.ones(i.shape[0]//2))).T.flatten()
		corner_constraint = sp.csr_matrix((v, (i, j)), shape = (i.max() + 1, Egamma0_fluid.shape[0]));
		return Egamma0_fluid, Egamma0_solid, corner_constraint;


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
		basis_idx_fluid_interface = (np.arange(msh_fluid.p_t)[:, None]*msh_fluid.nNodes_per_elem + np.arange(0, msh_fluid.p_xy + 1, 1)).ravel();
		basis_idx_solid_interface = (np.arange(msh_solid.p_t)[:, None]*msh_solid.nNodes_per_elem + np.arange(msh_solid.p_xy*(msh_solid.p_xy + 1), msh_solid.nNodes_per_elem, 1)).ravel();

		# Get mimetic topological operators
		E10xy, E10_t, tEgamma0_loc_t, Egamma0_loc_t = self.assembleTopologicalOperators(sem_fluid);
		Egamma0_x_f, B_x_f = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_x_f, BC_R = self.case_defObj.BC_R_x_f, BC_B = self.case_defObj.BC_B_x_f, BC_T = self.case_defObj.BC_T_x_f);
		Egamma0_y_f, B_y_f = sem_fluid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_y_f, BC_R = self.case_defObj.BC_R_y_f, BC_B = self.case_defObj.BC_B_y_f, BC_T = self.case_defObj.BC_T_y_f);
		Egamma0_x_s, B_x_s = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_x_s, BC_R = self.case_defObj.BC_R_x_s, BC_B = self.case_defObj.BC_B_x_s, BC_T = self.case_defObj.BC_T_x_s);
		Egamma0_y_s, B_y_s = sem_solid.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = self.size_local_sys, BC_L = self.case_defObj.BC_L_y_s, BC_R = self.case_defObj.BC_R_y_s, BC_B = self.case_defObj.BC_B_y_s, BC_T = self.case_defObj.BC_T_y_s);
		
		self.idx_gammas_f = Egamma0_x_f.shape[0] + Egamma0_y_f.shape[0];
		self.idx_gammas_s = Egamma0_x_s.shape[0] + Egamma0_y_s.shape[0];


		# Get initial coniditons and mimetic metric dependent operators (fluid)
		psi0_fluid = sem_fluid.k_formBasis(0, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid, psi_v_fluid, psi_t_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid_fsi_interface, psi_v_fluid_fsi_interface, psi_t_fluid_fsi_interface = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP[[0]], msh_fluid.tau_hiDOP);
		psi_u_fluid_fsi_interface = psi_u_fluid_fsi_interface[:msh_fluid.N, basis_idx_fluid_interface, ...];
		psi_v_fluid_fsi_interface = psi_v_fluid_fsi_interface[:msh_fluid.N, basis_idx_fluid_interface, ...];
		psi_t_fluid_fsi_interface = psi_t_fluid_fsi_interface[:msh_fluid.N, basis_idx_fluid_interface, ...];

		phi_x0_fluid, phi_y0_fluid = np.tile(msh_fluid.x[:, :, :, 0].reshape(msh_fluid.N*msh_fluid.M, -1, order = 'F').T, (msh_fluid.p_t + 1, 1)), np.tile(msh_fluid.y[:, :, :, 0].reshape(msh_fluid.N*msh_fluid.M, -1, order = 'F').T, (msh_fluid.p_t + 1, 1));
		rho0_fluid = self.case_defObj.rho0_f_Func(sem_fluid.reconstruct(phi_x0_fluid, psi0_fluid), sem_fluid.reconstruct(phi_y0_fluid, psi0_fluid));
		det_J0_fluid = self.fluid_solver.detJacobianCalc(E10xy, phi_x0_fluid, phi_y0_fluid, sem_fluid, psi_u_fluid, psi_v_fluid);
		P_amb = self.case_defObj.P_ref*((rho0_fluid/det_J0_fluid)**self.case_defObj.gamma);
		P_W = P_amb*0;
		
		_, M1inv_t_fluid = self.assembleMetricOperators(msh_fluid, sem_fluid, rho0_fluid);
		gravity_source_x_fluid, gravity_source_y_fluid = self.computeSourceTerms(msh_fluid, sem_fluid, rho0_fluid*self.case_defObj.gravity_x, rho0_fluid*self.case_defObj.gravity_y, psi0_fluid);

		# Initialise gobal solution vector
		phi_x_fluid, phi_y_fluid = np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_solid.M, self.Ndt + 1));
		phi_x_fluid[:, :, 0] = phi_x0_fluid;
		phi_y_fluid[:, :, 0] = phi_y0_fluid;
		pi_x_fluid, pi_y_fluid = np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t + 1)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1));
		u_x_fluid, u_y_fluid = np.zeros(((msh_fluid.p_t)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1)), np.zeros(((msh_fluid.p_t)*msh_fluid.nNodes_per_elem, msh_fluid.N*msh_fluid.M, self.Ndt + 1));

		F11_fluid_interface, F12_fluid_interface, F21_fluid_interface, F22_fluid_interface = self.solid_solver.getF(E10xy, phi_x_fluid[:, :, 0], phi_y_fluid[:, :, 0], sem_fluid, psi_u_fluid, psi_v_fluid);

		pressure_r = np.zeros((Ndt + 1, *det_J0_fluid.shape));
		pressure_r[0, ...] = self.case_defObj.P_ref*((rho0_fluid/det_J0_fluid)**self.case_defObj.gamma - 1.0);
		rho_r = np.zeros((Ndt + 1, *det_J0_fluid.shape));
		rho_r[0, ...] = rho0_fluid;
		main_block_size_fluid = (self.size_local_sys)*msh_solid.N*msh_solid.M;
		SOLN_fluid = np.zeros(main_block_size_fluid + self.idx_gammas_f);

		# Get initial coniditons and mimetic metric dependent operators (solid)
		psi0_solid = sem_solid.k_formBasis(0, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		psi_u_solid, psi_v_solid, psi_t_solid = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		psi_u_solid_fsi_interface, psi_v_solid_fsi_interface, psi_t_solid_fsi_interface = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP[[-1]], msh_solid.tau_hiDOP);
		psi_u_solid_fsi_interface = psi_u_solid_fsi_interface[-msh_solid.N:, basis_idx_solid_interface, ...];
		psi_v_solid_fsi_interface = psi_v_solid_fsi_interface[-msh_solid.N:, basis_idx_solid_interface, ...];
		psi_t_solid_fsi_interface = psi_t_solid_fsi_interface[-msh_solid.N:, basis_idx_solid_interface, ...];

		phi_x0_solid, phi_y0_solid = np.tile(msh_solid.x[:, :, :, 0].reshape(msh_solid.N*msh_solid.M, -1, order = 'F').T, (msh_solid.p_t + 1, 1)), np.tile(msh_solid.y[:, :, :, 0].reshape(msh_solid.N*msh_solid.M, -1, order = 'F').T, (msh_solid.p_t + 1, 1));
		rho0_solid = self.case_defObj.rho0_s_Func(sem_solid.reconstruct(phi_x0_solid, psi0_solid), sem_solid.reconstruct(phi_y0_solid, psi0_solid));
		F11_solid, F12_solid, F21_solid, F22_solid = self.solid_solver.getF(E10xy, phi_x0_solid, phi_y0_solid, sem_solid, psi_u_solid, psi_v_solid);
		det_J0_solid = self.solid_solver.detJacobian(F11_solid, F12_solid, F21_solid, F22_solid);
		sigma11, sigma12, sigma22 = self.solid_solver.cauchy_stress(F11_solid, F12_solid, F21_solid, F22_solid);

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

		F11_solid_interface, _, F21_solid_interface, _ = self.solid_solver.getF(E10xy, phi_x_solid[:, :, 0], phi_y_solid[:, :, 0], sem_solid, psi_u_solid, psi_v_solid);

		Egamma0_fluid, Egamma0_solid, corner_constraint = self.buildNormalConstraintInterface(E10_t[basis_idx_fluid_interface, :], E10_t[basis_idx_fluid_interface, :], psi_t_fluid_fsi_interface, psi_t_solid_fsi_interface, F11_fluid_interface, F21_fluid_interface, F11_solid_interface, F21_solid_interface, msh_fluid, msh_solid, sem_fluid, sem_solid);

		sigma11_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma11_r[0, ...] = sigma11;
		sigma12_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma12_r[0, ...] = sigma12;
		sigma22_r = np.zeros((self.Ndt + 1, *det_J0_solid.shape));
		sigma22_r[0, ...] = sigma22;
		main_block_size_solid = (self.size_local_sys)*msh_solid.N*msh_solid.M;
		SOLN_solid = np.zeros(main_block_size_solid + self.idx_gammas_s);

		idx_gammas_fsi = Egamma0_fluid.shape[0] + corner_constraint.shape[0];
		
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

				# fluid hodge tensors
				H_xy_fluid = self.computeHodge(psi_u_fluid, psi_v_fluid, P_W*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_fluid = self.computeHodge(psi_v_fluid, psi_u_fluid, P_W*msh_fluid.detJ_hiDOP*msh_fluid.J_hiDOP[:, -1, ...], msh_fluid.wx_hiDOP, msh_fluid.wy_hiDOP, msh_fluid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				
				# solid hodge tensors
				H_xy_11_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma11*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_12_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma12*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_xy_22_solid = -self.computeHodge(psi_u_solid, psi_v_solid, sigma22*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_11_solid = -self.computeHodge(psi_v_solid, psi_u_solid, sigma11*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_12_solid = -self.computeHodge(psi_v_solid, psi_u_solid, sigma12*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
				H_yx_22_solid = -self.computeHodge(psi_v_solid, psi_u_solid, sigma22*msh_solid.detJ_hiDOP*msh_solid.J_hiDOP[:, -1, ...], msh_solid.wx_hiDOP, msh_solid.wy_hiDOP, msh_solid.wt_hiDOP, opt_path = pressure_hodge_optimal_path);

				sys_solid, f_solid = self.assembleGlobalSysF_solid(msh_solid, M1inv_t_solid, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x_s, Egamma0_y_s, Bc_x_solid, Bc_y_solid, H_xy_11_solid, H_xy_12_solid, H_xy_22_solid, H_yx_11_solid, H_yx_12_solid, H_yx_22_solid, pi_x_solid[:, :, t_idx], pi_y_solid[:, :, t_idx], phi_x_solid[msh_solid.p_t*msh_solid.nNodes_per_elem:, :, t_idx], phi_y_solid[msh_solid.p_t*msh_solid.nNodes_per_elem:, :, t_idx], gravity_source_x_solid, gravity_source_y_solid, traction_x_solid, traction_y_solid);
				sys_fluid, f_fluid = self.assembleGlobalSysF_fluid(msh_fluid, M1inv_t_fluid, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x_f, Egamma0_y_f, Bc_x_fluid, Bc_y_fluid, H_xy_fluid, H_yx_fluid, pi_x_fluid[:, :, t_idx], pi_y_fluid[:, :, t_idx], phi_x_fluid[msh_fluid.p_t*msh_fluid.nNodes_per_elem:, :, t_idx], phi_y_fluid[msh_fluid.p_t*msh_fluid.nNodes_per_elem:, :, t_idx], gravity_source_x_fluid, gravity_source_y_fluid, traction_x_fluid, traction_y_fluid);

				# sys = sp.bmat([[sys_fluid,       None,      Egamma0_fluid.T], \
				#    			   [   None,       sys_solid,   Egamma0_solid.T], \
				# 			   [Egamma0_fluid, Egamma0_solid,     None,  ]], format = 'csr');
				sys = sp.bmat([[sys_fluid,       None,      Egamma0_fluid.T,     None], \
				   			   [   None,       sys_solid,   Egamma0_solid.T,     None], \
							   [Egamma0_fluid, Egamma0_solid,     None,    corner_constraint.T], \
							   [   None,         None,      corner_constraint,   None  ]], format = 'csr');
				# sys = sp.bmat([[sys_fluid,       None,         None,       Egamma0_fluid.T,       None ], \
				#    			   [   None,       sys_solid,      None,            None,        Egamma0_solid.T], \
				# 			   [   None,         None,          eye,           -eye.T,          -eye.T], \
				# 			   [Egamma0_fluid,   None,         -eye,            None,            None], \
				# 			   [   None,       Egamma0_solid,  -eye,            None,            None]], format = 'csr');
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
				solution_solid = SOLN[main_block_size_fluid + self.idx_gammas_f:main_block_size_fluid + main_block_size_solid + self.idx_gammas_f].reshape(-1, msh_solid.N*msh_solid.M, order = 'F');

				phi_x_new_fluid = solution_fluid[self.idx_phi_x, :]
				phi_y_new_fluid = solution_fluid[self.idx_phi_y, :]
				phi_x_new_solid = solution_solid[self.idx_phi_x, :]
				phi_y_new_solid = solution_solid[self.idx_phi_y, :]

				det_J_new_fluid = self.fluid_solver.detJacobianCalc(E10xy, phi_x_new_fluid, phi_y_new_fluid, sem_fluid, psi_u_fluid, psi_v_fluid);
				P_W = self.case_defObj.P_ref*((rho0_fluid/det_J_new_fluid)**self.case_defObj.gamma) - P_amb;
				F11_new, F12_new, F21_new, F22_new = self.solid_solver.getF(E10xy, phi_x_new_solid, phi_y_new_solid, sem_solid, psi_u_solid, psi_v_solid);
				det_J_new_solid = self.solid_solver.detJacobian(F11_new, F12_new, F21_new, F22_new);
				sigma11, sigma12, sigma22 = self.solid_solver.cauchy_stress(F11_new, F12_new, F21_new, F22_new);

				F11_fluid_interface, _, F21_fluid_interface, _ = self.solid_solver.getF(E10xy, phi_x_new_fluid, phi_y_new_fluid, sem_fluid, psi_u_fluid, psi_v_fluid);
				F11_solid_interface, _, F21_solid_interface, _ = self.solid_solver.getF(E10xy, phi_x_new_solid, phi_y_new_solid, sem_solid, psi_u_solid, psi_v_solid);
				Egamma0_fluid, Egamma0_solid, _ = self.buildNormalConstraintInterface(E10_t[basis_idx_fluid_interface, :], E10_t[basis_idx_fluid_interface, :], psi_t_fluid_fsi_interface, psi_t_solid_fsi_interface, 1/det_J_new_fluid*F11_fluid_interface, 1/det_J_new_fluid*F21_fluid_interface, 1/det_J_new_solid*F11_solid_interface, 1/det_J_new_solid*F21_solid_interface, msh_fluid, msh_solid, sem_fluid, sem_solid);
				
				resd = np.linalg.norm(det_J_new_fluid - det_J0_fluid);
				det_J0_fluid = det_J_new_fluid.copy();
				print(f't = {(t_idx + 1)*self.T:0.4f},		Iteration: {iteration:2},		residual: {resd:0.4e}', end = '\r');

			pi_x_fluid[:msh_fluid.nNodes_per_elem, :, t_idx + 1] = solution_fluid[self.idx_pi_x, :].copy();
			pi_y_fluid[:msh_fluid.nNodes_per_elem, :, t_idx + 1] = solution_fluid[self.idx_pi_y, :].copy();
			phi_x_fluid[:, :, t_idx + 1] = solution_fluid[self.idx_phi_x, :].copy();
			phi_y_fluid[:, :, t_idx + 1] = solution_fluid[self.idx_phi_y, :].copy();
			u_x_fluid[:, :, t_idx + 1] = E10_t@phi_x_fluid[:, :, t_idx + 1];
			u_y_fluid[:, :, t_idx + 1] = E10_t@phi_y_fluid[:, :, t_idx + 1];

			pi_x_solid[:msh_solid.nNodes_per_elem, :, t_idx + 1] = solution_solid[self.idx_pi_x, :].copy();
			pi_y_solid[:msh_solid.nNodes_per_elem, :, t_idx + 1] = solution_solid[self.idx_pi_y, :].copy();
			phi_x_solid[:, :, t_idx + 1] = solution_solid[self.idx_phi_x, :].copy();
			phi_y_solid[:, :, t_idx + 1] = solution_solid[self.idx_phi_y, :].copy();
			u_x_solid[:, :, t_idx + 1] = E10_t@phi_x_solid[:, :, t_idx + 1];
			u_y_solid[:, :, t_idx + 1] = E10_t@phi_y_solid[:, :, t_idx + 1];
		
			if np.isnan(resd):
				break

		print('\n');

		soln_fluid.zeroForms['phi_x'] = phi_x_fluid;
		soln_fluid.zeroForms['phi_y'] = phi_y_fluid;
		soln_fluid.oneForms['u_x'] = u_x_fluid;
		soln_fluid.oneForms['u_y'] = u_y_fluid;
		

		soln_solid.zeroForms['phi_x'] = phi_x_solid;
		soln_solid.zeroForms['phi_y'] = phi_y_solid;
		soln_solid.oneForms['u_x'] = u_x_solid;
		soln_solid.oneForms['u_y'] = u_y_solid;
		

		if saveSoln:
			with open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i_intTest.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln_fluid, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
			with open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i_intTest.pkl'%(self.saveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), 'wb') as solnFile:
				pickle.dump(soln_solid, solnFile, protocol = pickle.HIGHEST_PROTOCOL);
				solnFile.close();
		
		self.animateFlowmap(soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid);
		
		return soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid;

	def animateFlowmap(self, soln_fluid: Solution, soln_solid: Solution, msh_fluid: mesh3dspaceTimeTransfinite, msh_solid: mesh3dspaceTimeTransfinite, sem_fluid: SEM3DspaceTime, sem_solid: SEM3DspaceTime):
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

		E10xy, E10_t, _, _ = self.assembleTopologicalOperators(sem_fluid);
		psi0_fluid = sem_fluid.k_formBasis(0, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi_u_fluid, psi_v_fluid, psi_t_fluid = sem_fluid.k_formBasis(1, msh_fluid.xi_hiDOP, msh_fluid.eta_hiDOP, msh_fluid.tau_hiDOP);
		psi0_solid = sem_solid.k_formBasis(0, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);
		psi_u_solid, psi_v_solid, psi_t_solid = sem_solid.k_formBasis(1, msh_solid.xi_hiDOP, msh_solid.eta_hiDOP, msh_solid.tau_hiDOP);

		phi_x_fluid = soln_fluid.zeroForms['phi_x'][..., :t_nan];
		phi_y_fluid = soln_fluid.zeroForms['phi_y'][..., :t_nan];
		u_x_fluid = soln_fluid.oneForms['u_x'][..., :t_nan];
		u_y_fluid = soln_fluid.oneForms['u_y'][..., :t_nan];

		phi_x_solid = soln_solid.zeroForms['phi_x'][..., :t_nan];
		phi_y_solid = soln_solid.zeroForms['phi_y'][..., :t_nan];
		u_x_solid = soln_solid.oneForms['u_x'][..., :t_nan];
		u_y_solid = soln_solid.oneForms['u_y'][..., :t_nan];

		phi_x_fluid_r = sem_fluid.reconstruct(phi_x_fluid, psi0_fluid);
		phi_y_fluid_r = sem_fluid.reconstruct(phi_y_fluid, psi0_fluid);
		u_x_fluid_r = sem_fluid.reconstruct(u_x_fluid, psi_t_fluid);
		u_y_fluid_r = sem_fluid.reconstruct(u_y_fluid, psi_t_fluid);

		phi_x_solid_r = sem_solid.reconstruct(phi_x_solid, psi0_solid);
		phi_y_solid_r = sem_solid.reconstruct(phi_y_solid, psi0_solid);
		u_x_solid_r = sem_solid.reconstruct(u_x_solid, psi_t_solid);
		u_y_solid_r = sem_solid.reconstruct(u_y_solid, psi_t_solid);


		rho0_fluid = self.case_defObj.rho0_f_Func(phi_x_fluid_r[0, ...], phi_y_fluid_r[0, ...]);
		rho_r = np.zeros_like(phi_x_fluid_r);
		pressure_r = np.zeros_like(phi_x_fluid_r);
		for t_idx in range(rho_r.shape[0]):
			det_J_fluid = self.fluid_solver.detJacobianCalc(E10xy, phi_x_fluid[..., t_idx], phi_y_fluid[..., t_idx], sem_fluid, psi_u_fluid, psi_v_fluid);
			rho_r[t_idx, ...] = rho0_fluid/det_J_fluid;
			pressure_r[t_idx, ...] = self.case_defObj.P_ref*rho_r[t_idx, ...]**self.case_defObj.gamma;

		sigma11_r, sigma12_r, sigma22_r = np.zeros_like(phi_x_solid_r), np.zeros_like(phi_x_solid_r), np.zeros_like(phi_x_solid_r);
		for t_idx in range(rho_r.shape[0]):
			F11, F12, F21, F22 = self.solid_solver.getF(E10xy, phi_x_solid[..., t_idx], phi_y_solid[..., t_idx], sem_solid, psi_u_solid, psi_v_solid);
			sigma11_r[t_idx, ...], sigma12_r[t_idx, ...], sigma22_r[t_idx, ...] = self.solid_solver.cauchy_stress(F11, F12, F21, F22);

		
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
		rho_levels = np.linspace(1.0, 5.0, 8);
		# pressure_levels = np.linspace(pressure_r.min(), pressure_r.max(), 10);
		pressure_levels = np.linspace(95, 105, 10);
		sigma_levels = np.linspace(sigma11_r.min()*1.1, sigma11_r.max()*0.9, 10);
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

			x_curr_solid = phi_x_solid_r[t_idx, :, :, :, -1];
			y_curr_solid = phi_y_solid_r[t_idx, :, :, :, -1];
			u_x_curr_solid = u_x_solid_r[t_idx, :, :, :, -1];
			u_y_curr_solid = u_y_solid_r[t_idx, :, :, :, -1];
			sigma11_curr = sigma11_r[t_idx, :, :, :, -1];
			# rho_r_curr = rho_r[t_idx, :, :, :, -1];

			u_mag_fluid = np.sqrt(u_x_curr_fluid**2 + u_y_curr_fluid**2);
			u_mag_solid = np.sqrt(u_x_curr_solid**2 + u_y_curr_solid**2);
			# Clear axes for redraw
			ax.clear();

			# Plot 1: Current flowmap positions
			# ax.contour(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(rho_r_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			# ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit(rho_curr), cmap = 'inferno', levels = rho_levels, extend = 'both');
			ax.contourf(msh_fluid.gridit(x_curr_fluid), msh_fluid.gridit(y_curr_fluid), msh_fluid.gridit(pressure_curr), cmap = 'inferno', levels = pressure_levels, extend = 'both');
			# ax.scatter(x_curr_fluid, y_curr_fluid, s = 15, c = u_mag_fluid, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
			ax.contourf(msh_solid.gridit(x_curr_solid), msh_solid.gridit(y_curr_solid), msh_solid.gridit(sigma11_curr), cmap = 'viridis', levels = sigma_levels, extend = 'both');
			ax.quiver(x_curr_fluid.flatten(), y_curr_fluid.flatten(), u_x_curr_fluid.flatten(), u_y_curr_fluid.flatten(), angles = 'xy', scale_units = 'xy', color = 'red', scale = 5);
			# ax.scatter(x_curr_solid, y_curr_solid, s = 5, c = u_mag_solid, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
			ax.quiver(x_curr_solid.flatten(), y_curr_solid.flatten(), u_x_curr_solid.flatten(), u_y_curr_solid.flatten(), angles = 'xy', scale_units = 'xy', color = 'k', scale = 5);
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
		anim = FuncAnimation(fig, update_frame, frames = t_nan, interval = self.T/1000, repeat = True);
		# anim.save('%s/%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i_intTest.mp4'%(self.figAnimSaveDir, self.case_defObj.name, self.N, self.M, self.Ndt, self.T, self.p_xy, self.p_t, self.p_hiDOP), fps = 30, dpi = 300, writer = 'ffmpeg');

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

if __name__ == '__main__':
	# Number of elements
	N = 12;
	M = 6;
	Ndt = 40000;
	# Polynomial degree
	p_xy = 4;
	p_t = 1;
	k = 4;
	case_defObj = caseSetup.pistonTest();
	solver = fsi3DSpaceTimeSolver(N, M, Ndt, p_xy, p_t, k, case_defObj, flow_module, solid_module);
	solver.main(saveSoln = 1);
	# soln_fluid = pickle.load(open('%s/soln_fluid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i_intTest.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# soln_solid = pickle.load(open('%s/soln_solid_%s_%ix%ix%i_dt%0.5f_p_xy%i_p_t%i_p_hiDOP%i_intTest.pkl'%(solver.saveDir, solver.case_defObj.name, solver.N, solver.M, solver.Ndt, solver.T, solver.p_xy, solver.p_t, solver.p_hiDOP), 'rb'));
	# msh_fluid = soln_fluid.mesh;
	# msh_solid = soln_solid.mesh;
	# sem_fluid = soln_fluid.sem;
	# sem_solid = soln_solid.sem;
	# solver.animateFlowmap(soln_fluid, soln_solid, msh_fluid, msh_solid, sem_fluid, sem_solid);
