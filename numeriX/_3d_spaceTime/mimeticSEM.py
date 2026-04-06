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
		else:
			raise NotImplementedError("Basis functions for k > 1 not implemented yet.");

	def reconstruct(self, coeffs, basis_k):
		if coeffs.ndim == 2:
			u = np.einsum('iK, Kixyt -> Kxyt', coeffs, basis_k);
		elif coeffs.ndim == 3:
			u = np.einsum('iKT, Kixyt -> TKxyt', coeffs, basis_k);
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
		return E10_xy;

	def tEgamma0_loc_t(self):
		end = np.zeros(((self.p_t + 1)*self.mesh.nNodes_per_elem, self.mesh.nNodes_per_elem), dtype = int);
		end[-self.mesh.nNodes_per_elem:, ...] = np.eye(self.mesh.nNodes_per_elem);
		tEgamma0_loc_t = sp.csr_matrix(end);
		return tEgamma0_loc_t;

	def Egamma0_loc(self):
		# Local element constraint at t = 0
		nodes_at_T0 = np.arange(self.mesh.nNodes_per_elem);
		row_idx = np.arange(self.mesh.nNodes_per_elem);
		col_idx = nodes_at_T0;
		data = np.ones(self.mesh.nNodes_per_elem);
		Egamm0_loc_t = sp.csr_matrix((data, (row_idx, col_idx)), shape = (self.mesh.nNodes_per_elem, (self.p_t + 1)*self.mesh.nNodes_per_elem));
		return Egamm0_loc_t;

	def Egamma0(self, glb_idx_offset = 0, glb_idx_offset_elem = 0, BC_L = 'natural', BC_R = 'natural', BC_T = 'natural', BC_B = 'natural'):
		N, M = self.N, self.M;
		pxy, pt = self.p_xy, self.p_t;

		nx = pxy + 1;
		ny = pxy + 1;
		nt = pt + 1;

		nloc = nx * ny * nt;
		nelem = N * M;

		# -------------------------------------------------
		# Helpers (vectorised local/global indexing)
		# -------------------------------------------------
		def lid(i, j, k):
			return i + nx*j + nx*ny*k;

		def gid(n, m, i, j, k):
			return glb_idx_offset + (n + N*m)*glb_idx_offset_elem + lid(i, j, k);

		# =================================================
		# (1) X-direction interfaces
		# =================================================
		n = np.arange(N-1);
		m = np.arange(M);
		j = np.arange(ny);
		k = np.arange(nt);

		n_, m_, j_, k_ = np.meshgrid(n, m, j, k, indexing='ij');

		g1_x_ = gid(n_,   m_, pxy, j_, k_);   # right face
		g2_x_ = gid(n_+1, m_, 0,   j_, k_);   # left face

		g1_x = g1_x_[:, :, :, 1:].ravel();
		g2_x = g2_x_[:, :, :, 1:].ravel();
		g3_x = g1_x_[:, :, :, 0:-1].ravel();
		g4_x = g2_x_[:, :, :, 0:-1].ravel();

		# =================================================
		# (2) Y-direction interfaces (skip corners)
		# =================================================
		n = np.arange(N);
		m = np.arange(M-1);
		i = np.arange(nx-1);   # skip corners
		k = np.arange(nt);  # exclude k=0

		n_, m_, i_, k_ = np.meshgrid(n, m, i, k, indexing='ij');

		g1_y_ = gid(n_, m_,   i_, pxy, k_);   # top face
		g2_y_ = gid(n_, m_+1, i_, 0,   k_);   # bottom face

		n_, m_, i_, k_ = np.meshgrid(np.array([N - 1]), m, np.array([nx - 1]), k, indexing='ij');

		g1_y_b = gid(n_, m_,   i_, pxy, k_);   # top face
		g2_y_b = gid(n_, m_+1, i_, 0,   k_);   # bottom face

		g1_y = np.concatenate((g1_y_[:, :, :, 1:].ravel(), g1_y_b[:, :, :, 1:].ravel()));
		g2_y = np.concatenate((g2_y_[:, :, :, 1:].ravel(), g2_y_b[:, :, :, 1:].ravel()));
		g3_y = np.concatenate((g1_y_[:, :, :, 0:-1].ravel(), g1_y_b[:, :, :, 0:-1].ravel()));
		g4_y = np.concatenate((g2_y_[:, :, :, 0:-1].ravel(), g2_y_b[:, :, :, 0:-1].ravel()));

		# =================================================
		# Combine all constraints
		# =================================================
		g1 = np.concatenate([g1_x, g1_y]);
		g2 = np.concatenate([g2_x, g2_y]);
		g3 = np.concatenate([g3_x, g3_y]);
		g4 = np.concatenate([g4_x, g4_y]);

		n_constraints = g1.shape[0];

		# Each constraint → 4 entries (+1, -1)
		rows = np.repeat(np.arange(n_constraints), 4);
		cols = np.empty(4 * n_constraints, dtype=int);
		cols[0::4] = g1;
		cols[1::4] = g2;
		cols[2::4] = g3;
		cols[3::4] = g4;

		vals = np.tile([-1, 1, 1, -1], n_constraints);

		Egamma0 = sp.csr_matrix((vals, (rows, cols)), shape = (n_constraints, nelem*nloc if glb_idx_offset_elem == 0 else glb_idx_offset_elem*nelem));
		B = sp.csr_matrix((np.ones(n_constraints), (np.arange(n_constraints), np.zeros(n_constraints))), shape = (n_constraints, 1));

		if BC_L == 'essential':
			n = np.array([0]);
			m = np.arange(M);
			j = np.arange(ny - 1);   # skip corners
			k = np.arange(nt);  # exclude k=0

			n_, m_, j_, k_ = np.meshgrid(n, m, j, k, indexing='ij');

			g1_L = gid(n_, m_, 0, j_, k_);
			g1_L_b = gid(n[-1], m[-1], 0, pxy, k);
			g1_L1 = np.concatenate((g1_L[:, :, :, 1:].ravel(), g1_L_b[1:].ravel()));
			g1_L2 = np.concatenate((g1_L[:, :, :, 0:-1].ravel(), g1_L_b[0:-1].ravel()));
			n_constraints = g1_L1.shape[0];
			rows_L = np.repeat(np.arange(n_constraints), 2);
			cols_L = np.empty(2*n_constraints, dtype = int);
			cols_L[0::2] = g1_L1;
			cols_L[1::2] = g1_L2;
			vals_L = np.tile([-1, 1], n_constraints);
			Egamma0_L = sp.csr_matrix((vals_L, (rows_L, cols_L)), shape = (n_constraints, Egamma0.shape[1]));
			Egamma0 = sp.vstack((Egamma0, Egamma0_L), format = 'csr');
			B = sp.block_diag((B, sp.eye(n_constraints, format = 'csr')), format = 'csr');
		if BC_R == 'essential':
			n = np.array([N - 1]);
			m = np.arange(M);
			j = np.arange(ny - 1);   # skip corners
			k = np.arange(nt);  # exclude k=0

			n_, m_, j_, k_ = np.meshgrid(n, m, j, k, indexing='ij');

			g1_R = gid(n_, m_, pxy, j_, k_);
			g1_R_b = gid(n[-1], m[-1], pxy, pxy, k);
			g1_R1 = np.concatenate((g1_R[:, :, :, 1:].ravel(), g1_R_b[1:].ravel()));
			g1_R2 = np.concatenate((g1_R[:, :, :, 0:-1].ravel(), g1_R_b[0:-1].ravel()));
			n_constraints = g1_R1.shape[0];
			rows_R = np.repeat(np.arange(n_constraints), 2);
			cols_R = np.empty(2 * n_constraints, dtype = int);
			cols_R[0::2] = g1_R1;
			cols_R[1::2] = g1_R2;
			vals_R = np.tile([-1, 1], n_constraints);
			Egamma0_R = sp.csr_matrix((vals_R, (rows_R, cols_R)), shape = (n_constraints, Egamma0.shape[1]));
			Egamma0 = sp.vstack((Egamma0, Egamma0_R), format = 'csr');
			B = sp.block_diag((B, sp.eye(n_constraints, format = 'csr')), format = 'csr');
		if BC_B == 'essential':
			n = np.arange(N);
			m = np.array([0]);
			i = np.arange(nx - 1);   # skip corners
			k = np.arange(nt);  # exclude k=0

			n_, m_, i_, k_ = np.meshgrid(n, m, i, k, indexing='ij');

			g1_B = gid(n_, m_, i_, 0, k_);
			g1_B_b = gid(n[-1], m[-1], pxy, 0, k);
			g1_B1 = np.concatenate((g1_B[:, :, :, 1:].ravel(), g1_B_b[1:].ravel()));
			g1_B2 = np.concatenate((g1_B[:, :, :, 0:-1].ravel(), g1_B_b[0:-1].ravel()));
			n_constraints = g1_B1.shape[0];
			rows_B = np.repeat(np.arange(n_constraints), 2);
			cols_B = np.empty(2 * n_constraints, dtype = int);
			cols_B[0::2] = g1_B1;
			cols_B[1::2] = g1_B2;
			vals_B = np.tile([-1, 1], n_constraints);
			Egamma0_B = sp.csr_matrix((vals_B, (rows_B, cols_B)), shape = (n_constraints, Egamma0.shape[1]));
			Egamma0 = sp.vstack((Egamma0, Egamma0_B), format = 'csr');
			B = sp.block_diag((B, sp.eye(n_constraints, format = 'csr')), format = 'csr');
		if BC_T == 'essential':
			n = np.arange(N);
			m = np.array([M - 1]);
			i = np.arange(nx - 1);   # skip corners
			k = np.arange(nt);  # exclude k=0

			n_, m_, i_, k_ = np.meshgrid(n, m, i, k, indexing='ij');

			g1_T = gid(n_, m_, i_, pxy, k_);
			g1_T_b = gid(n[-1], m[-1], pxy, pxy, k);
			g1_T1 = np.concatenate((g1_T[:, :, :, 1:].ravel(), g1_T_b[1:].ravel()));
			g1_T2 = np.concatenate((g1_T[:, :, :, 0:-1].ravel(), g1_T_b[0:-1].ravel()));
			n_constraints = g1_T1.shape[0];
			rows_T = np.repeat(np.arange(n_constraints), 2);
			cols_T = np.empty(2 * n_constraints, dtype = int);
			cols_T[0::2] = g1_T1;
			cols_T[1::2] = g1_T2;
			vals_T = np.tile([-1, 1], n_constraints);
			Egamma0_T = sp.csr_matrix((vals_T, (rows_T, cols_T)), shape = (n_constraints, Egamma0.shape[1]));
			Egamma0 = sp.vstack((Egamma0, Egamma0_T), format = 'csr');
			B = sp.block_diag((B, sp.eye(n_constraints, format = 'csr')), format = 'csr');
		return Egamma0, B;

	def l2innerProduct(self, f, g, wx, wy, wt, metric, local = True):
		if local:
			I = np.einsum('ixyt, jxyt, xyt, x, y, t -> ij', f, g, metric, wx, wy, wt);
		else:
			I = np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', f, g, metric, wx, wy, wt);
		return I

	def massMatrix(self, basis_k, weight = None, inv = False, hiDOP = False):
		if hiDOP:
			xi, eta, tau = self.mesh.xi_hiDOP, self.mesh.eta_hiDOP, self.mesh.tau_hiDOP;
			wx, wy, wt = self.mesh.wx_hiDOP, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP;
		else:
			xi, eta, tau = self.mesh.xi, self.mesh.eta, self.mesh.tau;
			wx, wy, wt = self.mesh.wx, self.mesh.wy, self.mesh.wt;
		if weight is None:
			W = np.ones(self.N*self.M);
		else:
			W = weight;
		
		if basis_k == 0:
			psi_i = self.basisEval(basis_k, xi, eta, tau);
			psi_j = self.basisEval(basis_k, xi, eta, tau);
			elemMats = np.zeros((self.N*self.M, psi_i.shape[0], psi_j.shape[0]));
			for i in range(self.N*self.M):
				elemMat = self.l2innerProduct(psi_i, psi_j, wx, wy, wt, W[i]*self.mesh.metric_0_forms(i, hiDOP));
				if inv: elemMats[i, ...] = np.linalg.inv(elemMat);
				else: elemMats[i, ...] = elemMat;
			M = elemMats;
		elif basis_k == 1:
			_, _, psi_i_t = self.basisEval(basis_k, xi, eta, tau);
			_, _, psi_j_t = self.basisEval(basis_k, xi, eta, tau);

			elemMats_t = np.zeros((self.N*self.M, psi_i_t.shape[0], psi_j_t.shape[0]));

			for i in range(self.N*self.M):
				elemMat_t = self.l2innerProduct(psi_i_t, psi_j_t, wx, wy, wt, W[i]*self.mesh.metric_1_forms_t(i, hiDOP));

				if inv:
					elemMats_t[i, ...] = np.linalg.inv(elemMat_t);
				else:
					elemMats_t[i, ...] = elemMat_t;
			M = elemMats_t;
		else:
			raise NotImplementedError("Mass matrices for k > 0 not implemented yet.");
		return M;