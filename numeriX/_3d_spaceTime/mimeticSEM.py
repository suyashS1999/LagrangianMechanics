import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la
import numeriX.mimeticMachinery as miMc
import matplotlib.pyplot as plt
from numeriX._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite

class SEM3DspaceTime():
	def __init__(self, mesh: mesh3dspaceTimeTransfinite) -> None:
		self.mesh = mesh;
		self.p_xy = self.mesh.p_xy;
		self.p_t = self.mesh.p_t;
		self.N = self.mesh.N;
		self.M = self.mesh.M;
		self.T = self.mesh.T;
		self.basisFunction = miMc.mimeticBasis();
		self.incidence_matrices = {};
		self.mass_matrices = {};
		self.trace_matrices = {};
		self.projection_matrices = {};
		self.dual_bases = {};
	
	def tensorProd3D(self, psi_i, psi_j, psi_k):
		n_i, n_j, n_k = psi_i.shape[0], psi_j.shape[0], psi_k.shape[0];
		n_x, n_y, n_t = psi_i.shape[1], psi_j.shape[1], psi_k.shape[1];

		basis = np.kron(psi_k, np.kron(psi_j, psi_i));
		return basis.reshape((n_i*n_j*n_k, n_x, n_y, n_t), order = 'F');

	def basisEval(self, basis_k, xi, eta, tau):
		GLnodes_xi, GLnodes_eta, GLnodes_tau = self.mesh.xi, self.mesh.eta, self.mesh.tau;
		if basis_k == 0:
			psi_i, psi_j, psi_k = self.basisFunction.evalBasis(0, GLnodes_xi, xi), self.basisFunction.evalBasis(0, GLnodes_eta, eta), self.basisFunction.evalBasis(0, GLnodes_tau, tau);
			psi = self.tensorProd3D(psi_i, psi_j, psi_k);
			return psi;
		elif basis_k == 1:
			psi_i_u, psi_j_u, psi_k_u = self.basisFunction.evalBasis(1, GLnodes_xi, xi), self.basisFunction.evalBasis(0, GLnodes_eta, eta), self.basisFunction.evalBasis(0, GLnodes_tau, tau);
			psi_i_v, psi_j_v, psi_k_v = self.basisFunction.evalBasis(0, GLnodes_xi, xi), self.basisFunction.evalBasis(1, GLnodes_eta, eta), self.basisFunction.evalBasis(0, GLnodes_tau, tau);
			psi_i_t, psi_j_t, psi_k_t = self.basisFunction.evalBasis(0, GLnodes_xi, xi), self.basisFunction.evalBasis(0, GLnodes_eta, eta), self.basisFunction.evalBasis(1, GLnodes_tau, tau);

			psi_u = self.tensorProd3D(psi_i_u, psi_j_u, psi_k_u);
			psi_v = self.tensorProd3D(psi_i_v, psi_j_v, psi_k_v);
			psi_t = self.tensorProd3D(psi_i_t, psi_j_t, psi_k_t);
			return psi_u, psi_v, psi_t;
		elif basis_k == 2:
			psi_i_uv, psi_j_uv, psi_k_uv = self.basisFunction.evalBasis(1, GLnodes_xi, xi), self.basisFunction.evalBasis(1, GLnodes_eta, eta), self.basisFunction.evalBasis(0, GLnodes_tau, tau);
			psi_i_ut, psi_j_ut, psi_k_ut = self.basisFunction.evalBasis(1, GLnodes_xi, xi), self.basisFunction.evalBasis(0, GLnodes_eta, eta), self.basisFunction.evalBasis(1, GLnodes_tau, tau);
			psi_i_vt, psi_j_vt, psi_k_vt = self.basisFunction.evalBasis(0, GLnodes_xi, xi), self.basisFunction.evalBasis(1, GLnodes_eta, eta), self.basisFunction.evalBasis(1, GLnodes_tau, tau);

			psi_uv = self.tensorProd3D(psi_i_uv, psi_j_uv, psi_k_uv);
			psi_ut = self.tensorProd3D(psi_i_ut, psi_j_ut, psi_k_ut);
			psi_vt = self.tensorProd3D(psi_i_vt, psi_j_vt, psi_k_vt);
			return psi_uv, psi_ut, psi_vt;
		elif basis_k == 3:
			psi_i_uvt, psi_j_uvt, psi_k_uvt = self.basisFunction.evalBasis(1, GLnodes_xi, xi), self.basisFunction.evalBasis(1, GLnodes_eta, eta), self.basisFunction.evalBasis(1, GLnodes_tau, tau);
			psi_uvt = self.tensorProd3D(psi_i_uvt, psi_j_uvt, psi_k_uvt);
			return psi_uvt;
		# elif basis_k == 1.5:
		# 	p_h = xi.shape[0] - 1;
		# 	psi_0x, psi_0y, psi_0t = self.basisFunction.evalBasis(0, GLnodes_xi, xi), self.basisFunction.evalBasis(0, GLnodes_eta, eta), self.basisFunction.evalBasis(0, GLnodes_tau, tau);
		# 	psi_1x, psi_1y = self.basisFunction.evalBasis(1, GLnodes_xi, xi), self.basisFunction.evalBasis(1, GLnodes_eta, eta);

		# 	psi0_EW = np.kron(psi_0t, psi_0y).reshape(((self.p_t + 1)*(self.p_xy + 1), p_h + 1, p_h + 1), order = 'F');
		# 	psi1_EW = np.kron(psi_0t, psi_1y).reshape(((self.p_t + 1)*(self.p_xy), p_h + 1, p_h + 1), order = 'F');

		# 	psi0_NS = np.kron(psi_0t, psi_0x).reshape(((self.p_t + 1)*(self.p_xy + 1), p_h + 1, p_h + 1), order = 'F');
		# 	psi1_NS = np.kron(psi_0t, psi_1x).reshape(((self.p_t + 1)*(self.p_xy), p_h + 1, p_h + 1), order = 'F');
	
		# 	return psi0_EW, psi1_EW, psi0_NS, psi1_NS;

	def k_formBasis(self, basis_k, xi, eta, tau):
		if basis_k == 0:
			basis = self.basisEval(0, xi, eta, tau);
			psi = np.tile(np.expand_dims(basis, 0), (self.N*self.M,) + (1,)*basis.ndim);
			return psi;	
		elif basis_k == 1:
			basis_u, basis_v, basis_t = self.basisEval(1, xi, eta, tau);
			psi_u = np.zeros((self.mesh.N*self.mesh.M, 2*basis_u.shape[0], basis_u.shape[1], basis_u.shape[2], basis_u.shape[3]));
			psi_v = np.zeros((self.mesh.N*self.mesh.M, 2*basis_v.shape[0], basis_v.shape[1], basis_v.shape[2], basis_v.shape[3]));
			psi_t = np.zeros((self.mesh.N*self.mesh.M, *basis_t.shape));
			XI, ETA, TAU = np.meshgrid(xi, eta, tau, indexing = 'ij');
			J = np.zeros((5, *XI.shape));
			contraVar_metric = np.zeros((3, *XI.shape));
			for j in range(self.mesh.M):
				for i in range(self.mesh.N):
					J[:, ...] = self.mesh.get_J(XI, ETA, TAU, i, j);
					contraVar_metric[...] = self.mesh.get_contraVar_metric(J);
					psi_u[i + self.N*j, ...] = np.vstack(((J[0, ...]*contraVar_metric[0, ...] + J[1, ...]*contraVar_metric[1, ...])*basis_u, (J[0, ...]*contraVar_metric[1, ...] + J[1, ...]*contraVar_metric[2, ...])*basis_v));
					psi_v[i + self.N*j, ...] = np.vstack(((J[2, ...]*contraVar_metric[0, ...] + J[3, ...]*contraVar_metric[1, ...])*basis_u, (J[2, ...]*contraVar_metric[1, ...] + J[3, ...]*contraVar_metric[2, ...])*basis_v));
					psi_t[i + self.N*j, ...] = basis_t*1/J[4, ...];
			return psi_u, psi_v, psi_t;
		# elif basis_k == 2:
		# 	return self.basisEval(2, xi, eta, tau);
		# elif basis_k == 3:
		# 	return self.basisEval(3, xi, eta, tau);
		else:
			raise NotImplementedError("Basis functions for k > 1 not implemented yet.");

	def reconstruct(self, coeffs, basis_k):
		if coeffs.ndim == 1:
			u = np.einsum('i, Kixyt -> Kxyt', coeffs, basis_k);
		elif coeffs.ndim == 2:
			u = np.einsum('iT, Kixyt -> TKxyt', coeffs, basis_k);
		return u;

	def E10_t(self):
		rows = self.p_t*self.mesh.nNodes_per_elem;
		cols = (self.p_t + 1)*self.mesh.nNodes_per_elem;

		E10_t = np.zeros((rows, cols));

		for k in range(self.p_t):
			row_slice = slice(k*self.mesh.nNodes_per_elem, (k + 1)*self.mesh.nNodes_per_elem);
			col_start = k*self.mesh.nNodes_per_elem;
			E10_t[row_slice, col_start:col_start + self.mesh.nNodes_per_elem] = -np.eye(self.mesh.nNodes_per_elem);
			E10_t[row_slice, col_start + self.mesh.nNodes_per_elem:col_start + 2 * self.mesh.nNodes_per_elem] = np.eye(self.mesh.nNodes_per_elem);

		return sp.csr_matrix(E10_t);

	def E10_xy(self):
		SB = np.zeros((self.p_xy, self.p_xy + 1));
		LB = np.zeros((self.p_xy*(self.p_xy + 1), (self.p_xy + 1)**2));

		for i in range(self.p_xy):
			SB[i, i] = -1;
			SB[i, i + 1] = 1;

		for i in range(self.p_xy*(self.p_xy + 1)):
			LB[i, i] = -1;
			LB[i, i + self.p_xy + 1] = 1;

		E10x = sp.block_diag(([SB]*(self.p_xy + 1)*(self.p_t + 1)), format = 'csr');
		E10y = sp.block_diag(([LB]*(self.p_t + 1)), format = 'csr');

		E10_xy = sp.vstack((E10x, E10y), format = 'csr');
		return E10x, E10y, E10_xy;

	def N_p(self):
		start = np.zeros(((self.p_t + 1)*self.mesh.nNodes_per_elem, self.mesh.nNodes_per_elem), dtype = int);
		end = np.zeros(((self.p_t + 1)*self.mesh.nNodes_per_elem, self.mesh.nNodes_per_elem), dtype = int);

		start[:self.mesh.nNodes_per_elem, ...] = -np.eye(self.mesh.nNodes_per_elem);
		end[-self.mesh.nNodes_per_elem:, ...] = np.eye(self.mesh.nNodes_per_elem);

		N_p = sp.csr_matrix(np.hstack((start, end)));
		return N_p;

	def N_f(self, which = None):
		if which is None:
			return sp.hstack((sp.eye(self.mesh.nNodes_per_elem, format = 'csr'), 0*sp.eye(self.mesh.nNodes_per_elem, format = 'csr')));

		N_f = np.zeros((self.mesh.nNodes_per_elem, (self.p_t + 1)*self.mesh.nNodes_per_elem));

		if which == 'start':
			N_f[:, :self.mesh.nNodes_per_elem] = np.eye(self.mesh.nNodes_per_elem);
		elif which == 'end':
			N_f[:, -self.mesh.nNodes_per_elem:] = np.eye(self.mesh.nNodes_per_elem);
		
		return sp.csr_matrix(N_f, format = 'csr');

	def N_bou(self):
		rows = (self.p_t + 1) * self.mesh.nNodes_per_elem
		cols = 4 * (self.p_t + 1) * (self.mesh.nNodes_per_elem)

		matrix = np.zeros((rows, cols))

		node_index = lambda layer, xi, eta: layer * self.mesh.nNodes_per_elem + eta * (self.p_xy + 1) + xi;

		for t in range(self.p_t + 1):
			west_base = t*(self.p_xy + 1);
			east_base = (self.p_t + 1)*(self.p_xy + 1) + t*(self.p_xy + 1);
			south_base = 2*(self.p_t + 1)*(self.p_xy + 1) + t*(self.p_xy + 1);
			north_base = 3*(self.p_t + 1)*(self.p_xy + 1) + t*(self.p_xy + 1);

			for eta in range(self.p_xy + 1):
				matrix[node_index(t, 0, eta), west_base + eta] = -1;
				matrix[node_index(t, self.p_xy, eta), east_base + eta] = 1;

			for xi in range(self.p_xy + 1):
				matrix[node_index(t, xi, 0), south_base + xi] = -1;
				matrix[node_index(t, xi, self.p_xy), north_base + xi] = 1;

		return sp.csr_matrix(matrix);
	
	def E10_west(self):
		mat = np.zeros((self.p_xy, (self.p_xy + 1) ** 2));

		for i in range(self.p_xy):
			mat[i, i * (self.p_xy + 1)] = -1;
			mat[i, (i + 1) * (self.p_xy + 1)] = 1;

		return sp.block_diag(([mat] * (self.p_t + 1)), format = 'csr');


	def E10_east(self):
		mat = np.zeros((self.p_xy, (self.p_xy + 1) ** 2));

		for i in range(self.p_xy):
			mat[i, i * (self.p_xy + 1) + self.p_xy] = -1;
			mat[i, (i + 1) * (self.p_xy + 1) + self.p_xy] = 1;

		return sp.block_diag(([mat] * (self.p_t + 1)), format = 'csr');


	def E10_south(self):
		mat = np.zeros((self.p_xy, (self.p_xy + 1) ** 2));

		for i in range(self.p_xy):
			mat[i, i] = -1;
			mat[i, i + 1] = 1;

		return sp.block_diag(([mat] * (self.p_t + 1)), format = 'csr');


	def E10_north(self):
		mat = np.zeros((self.p_xy, (self.p_xy + 1) ** 2));

		for i in range(self.p_xy):
			mat[i, i + self.p_xy * (self.p_xy + 1)] = -1;
			mat[i, i + 1 + self.p_xy * (self.p_xy + 1)] = 1;

		return sp.block_diag(([mat] * (self.p_t + 1)), format = 'csr');

	def l2innerProduct(self, f, g, wx, wy, wt, metric):
		I = np.einsum('ixyt, jxyt, xyt, x, y, t -> ij', f, g, metric, wx, wy, wt);
		return I

	def massMatrix(self, basis_k, inv = False, hiDOP = False):
		if hiDOP:
			xi, eta, tau = self.mesh.xi_hiDOP, self.mesh.eta_hiDOP, self.mesh.tau_hiDOP;
			wx, wy, wt = self.mesh.wx_hiDOP, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP;
		else:
			xi, eta, tau = self.mesh.xi, self.mesh.eta, self.mesh.tau;
			wx, wy, wt = self.mesh.wx, self.mesh.wy, self.mesh.wt;

		if basis_k == 0:
			psi_i = self.basisEval(basis_k, xi, eta, tau);
			psi_j = self.basisEval(basis_k, xi, eta, tau);
			elemMats = np.zeros((self.N*self.M, psi_i.shape[0], psi_j.shape[0]));
			for i in range(self.N*self.M):
				elemMat = self.l2innerProduct(psi_i, psi_j, wx, wy, wt, self.mesh.metric_0_forms(i, hiDOP));
				if inv: elemMats[i, ...] = np.linalg.inv(elemMat);
				else: elemMats[i, ...] = elemMat;
			M = sp.block_diag(elemMats, format = 'csr');
		elif basis_k == 1:
			psi_i_u, psi_i_v, psi_i_t = self.basisEval(basis_k, xi, eta, tau);
			psi_j_u, psi_j_v, psi_j_t = self.basisEval(basis_k, xi, eta, tau);

			elemMats_t = np.zeros((self.N*self.M, psi_i_t.shape[0], psi_j_t.shape[0]));

			for i in range(self.N*self.M):
				elemMat_t = self.l2innerProduct(psi_i_t, psi_j_t, wx, wy, wt, self.mesh.metric_1_forms_t(i, hiDOP));

				if inv:
					elemMats_t[i, ...] = np.linalg.inv(elemMat_t);
				else:
					elemMats_t[i, ...] = elemMat_t;

			M = sp.block_diag(elemMats_t, format = 'csr');
		# elif basis_k == 1.5:
		# 	psi0_EW, psi1_EW, psi0_NS, psi1_NS = self.basisEval(basis_k, xi, eta, tau);

		# 	elemMats_EW = np.zeros((self.N*self.M, psi0_EW.shape[0], psi0_EW.shape[0]));
		# 	elemMats_NS = np.zeros((self.N*self.M, psi0_NS.shape[0], psi0_NS.shape[0]));

		# 	for i in range(self.N*self.M):
		# 		H_EW = np.einsum('ixy, jxy, x, y -> ij', psi0_EW, psi1_EW, self.mesh.wx, self.mesh.wy);
		# 		H_NS = np.einsum('ixy, jxy, x, y -> ij', psi0_NS, psi1_NS, self.mesh.wx, self.mesh.wy);

		# 	M_EW = sp.block_diag(elemMats_EW, format = 'csr');
		# 	M_NS = sp.block_diag(elemMats_NS, format = 'csr');

		# 	M = sp.block_diag((M_EW, M_NS), format = 'csr');
		else:
			raise NotImplementedError("Mass matrices for k > 0 not implemented yet.");

		return M;

	def pressureHodge(self, basis_k, basis_l, P_W, wx, wy, wt):
		H = sp.block_diag(np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', basis_k, basis_l, P_W, wx, wy, wt));
		return H;