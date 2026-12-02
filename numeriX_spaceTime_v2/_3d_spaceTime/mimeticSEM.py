import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la
import numeriX_spaceTime_v2.mimeticMachinery as miMc
import matplotlib.pyplot as plt
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite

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

			# The Jacobian only depends on (element, xi, eta, tau); when the
			# requested nodes are exactly the mesh's precomputed (hiDOP or
			# GLL) grids, reuse mesh.J/mesh.J_hiDOP (already computed once in
			# mesh.transfiniteMesh()) instead of paying for a second redundant
			# Phi/dPhi evaluation per element here. Falls back to the general
			# per-element evaluation for arbitrary/partial node sets (e.g.
			# boundary slices), where no precomputed Jacobian exists.
			def _same_grid(a, b):
				return a.shape == b.shape and np.array_equal(a, b);

			if _same_grid(xi, self.mesh.xi_hiDOP) and _same_grid(eta, self.mesh.eta_hiDOP) and _same_grid(tau, self.mesh.tau_hiDOP):
				J_all = self.mesh.J_hiDOP;
			elif _same_grid(xi, self.mesh.xi) and _same_grid(eta, self.mesh.eta) and _same_grid(tau, self.mesh.tau):
				J_all = self.mesh.J;
			else:
				J_all = None;
				XI, ETA, TAU = np.meshgrid(xi, eta, tau, indexing = 'ij');

			J = np.zeros((5, *basis_u.shape[1:]));
			contraVar_metric = np.zeros((3, *basis_u.shape[1:]));
			for j in range(self.mesh.M):
				for i in range(self.mesh.N):
					if J_all is not None:
						J[:, ...] = J_all[i + self.N*j, ...];
					else:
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

		# Periodicity in xi (e.g. the angular direction of an O-grid): the right
		# face of element column N-1 is glued to the left face of column 0. The
		# constraints act on time increments (phi^k - phi^{k-1}), so a constant
		# offset between the glued faces (periodic channel) is also allowed.
		periodic_x = (BC_L == 'periodic') or (BC_R == 'periodic');
		if periodic_x and not (BC_L == 'periodic' and BC_R == 'periodic'):
			raise ValueError("Periodicity in xi requires BC_L = BC_R = 'periodic'.");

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
		n = np.arange(N if periodic_x else N-1);
		m = np.arange(M);
		j = np.arange(ny);
		k = np.arange(nt);

		n_, m_, j_, k_ = np.meshgrid(n, m, j, k, indexing='ij');

		g1_x_ = gid(n_,         m_, pxy, j_, k_);   # right face
		g2_x_ = gid((n_+1) % N, m_, 0,   j_, k_);   # left face (wraps to column 0 if periodic)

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

		if periodic_x:
			# The right corner of column N-1 is the left corner of column 0, which
			# is already linked through column 0's i = 0 constraint; linking it
			# again would close a cycle and make the multipliers non-unique.
			g1_y = g1_y_[:, :, :, 1:].ravel();
			g2_y = g2_y_[:, :, :, 1:].ravel();
			g3_y = g1_y_[:, :, :, 0:-1].ravel();
			g4_y = g2_y_[:, :, :, 0:-1].ravel();
		else:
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
			if periodic_x:
				# Last corner coincides with the first one; it is covered by i = 0 of column 0.
				g1_B1 = g1_B[:, :, :, 1:].ravel();
				g1_B2 = g1_B[:, :, :, 0:-1].ravel();
			elif not BC_R == 'essential' and not BC_L == 'essential':
				g1_B_b = gid(n[-1], m[-1], pxy, 0, k);
				g1_B1 = np.concatenate((g1_B[:, :, :, 1:].ravel(), g1_B_b[1:].ravel()));
				g1_B2 = np.concatenate((g1_B[:, :, :, 0:-1].ravel(), g1_B_b[0:-1].ravel()));
			else:
				g1_B1 = g1_B[:, :, 1:, 1:].ravel();
				g1_B2 = g1_B[:, :, 1:, 0:-1].ravel();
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
			if periodic_x:
				g1_T1 = g1_T[:, :, :, 1:].ravel();
				g1_T2 = g1_T[:, :, :, 0:-1].ravel();
			else:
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

	# def Egamma0_normalVelocity(self, E10_t, F11, F12, F21, F22, glb_idx_offset_x = 0, glb_idx_offset_y = 0, size_local_sys = 0, BC_L = 'natural', BC_R = 'natural', BC_T = 'natural', BC_B = 'natural'):
	# 	nConstraints_LR = (self.p_xy + 1)*(self.p_t)*((self.N - 1)*self.M);
	# 	nConstraints_BT = (self.p_xy + 1)*(self.p_t)*(self.N*(self.M - 1));
	# 	nCols = self.N*self.M*size_local_sys;
	# 	Egamma0_normal_LR = np.zeros((nConstraints_LR, nCols));
	# 	Egamma0_normal_BT = np.zeros((nConstraints_BT, nCols));

	# 	nConstraints_essential = (self.p_xy + 1)*(self.p_t)*(self.N*(BC_T == 'essential') + self.M*(BC_R == 'essential') + self.N*(BC_B == 'essential') + self.M*(BC_L == 'essential'));
	# 	Egamma0_normal_essential = np.zeros((nConstraints_essential, nCols));

	# 	basis_idx_L = np.arange(0, self.mesh.nNodes_per_elem*self.mesh.p_t, self.mesh.p_xy + 1);
	# 	basis_idx_R = np.arange(self.mesh.p_xy, self.mesh.nNodes_per_elem*self.mesh.p_t, self.mesh.p_xy + 1);
	# 	basis_idx_B = (np.arange(self.mesh.p_t)[:, None]*self.mesh.nNodes_per_elem + np.arange(0, self.mesh.p_xy + 1, 1)).ravel();
	# 	basis_idx_T = (np.arange(self.mesh.p_t)[:, None]*self.mesh.nNodes_per_elem + np.arange(self.mesh.p_xy*(self.mesh.p_xy + 1), self.mesh.nNodes_per_elem, 1)).ravel();

	# 	psi_t_L = self.basisEval(1, self.mesh.xi_hiDOP[[0]], self.mesh.eta_hiDOP, self.mesh.tau_hiDOP)[-1][basis_idx_L, ...];
	# 	psi_t_R = self.basisEval(1, self.mesh.xi_hiDOP[[-1]], self.mesh.eta_hiDOP, self.mesh.tau_hiDOP)[-1][basis_idx_R, ...];
	# 	psi_t_B = self.basisEval(1, self.mesh.xi_hiDOP, self.mesh.eta_hiDOP[[0]], self.mesh.tau_hiDOP)[-1][basis_idx_B, ...];
	# 	psi_t_T = self.basisEval(1, self.mesh.xi_hiDOP, self.mesh.eta_hiDOP[[-1]], self.mesh.tau_hiDOP)[-1][basis_idx_T, ...];

	# 	XI_L, ETA_L, TAU_L = np.meshgrid(self.mesh.xi_hiDOP[[0]], self.mesh.eta_hiDOP, self.mesh.tau_hiDOP, indexing = 'ij');
	# 	XI_R, ETA_R, TAU_R = np.meshgrid(self.mesh.xi_hiDOP[[-1]], self.mesh.eta_hiDOP, self.mesh.tau_hiDOP, indexing = 'ij');
	# 	XI_B, ETA_B, TAU_B = np.meshgrid(self.mesh.xi_hiDOP, self.mesh.eta_hiDOP[[0]], self.mesh.tau_hiDOP, indexing = 'ij');
	# 	XI_T, ETA_T, TAU_T = np.meshgrid(self.mesh.xi_hiDOP, self.mesh.eta_hiDOP[[-1]], self.mesh.tau_hiDOP, indexing = 'ij');

	# 	one = np.array([1]);

	# 	# T-B interfaces
	# 	row_counter = 0;
	# 	for j in range(self.mesh.M - 1):
	# 		for i in range(self.mesh.N):
	# 			elem_idx = i + self.mesh.N*j;
	# 			row_slice = slice((row_counter)*self.mesh.p_t*(self.mesh.p_xy + 1), (row_counter + 1)*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 			row_counter += 1;

	# 			F0_11, F0_12, F0_21, F0_22, F0_t = self.mesh.get_J(XI_T, ETA_T, TAU_T, i, j);
	# 			detJ0 = F0_11*F0_22 - F0_12*F0_21;
	# 			ref_normal_x_T = 1/detJ0*F0_21;
	# 			ref_normal_x_T[0, ...] = 1/detJ0[0, ...]*(F0_22[0, ...]*(-1/np.sqrt(2)) - F0_21[0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_x_T[-1, ...] = 1/detJ0[-1, ...]*(F0_22[-1, ...]*(1/np.sqrt(2)) - F0_21[-1, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_y_T = -1/detJ0*F0_11;
	# 			ref_normal_y_T[0, ...] = 1/detJ0[0, ...]*(-F0_12[0, ...]*(-1/np.sqrt(2)) + F0_11[0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_y_T[-1, ...] = 1/detJ0[-1, ...]*(-F0_12[-1, ...]*(1/np.sqrt(2)) + F0_11[-1, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_x_B = -1/detJ0*F0_21;
	# 			ref_normal_x_B[0, ...] = 1/detJ0[0, ...]*(F0_22[0, ...]*(-1/np.sqrt(2)) - F0_21[0, ...]*(1/np.sqrt(2)));
	# 			ref_normal_x_B[-1, ...] = 1/detJ0[-1, ...]*(F0_22[-1, ...]*(1/np.sqrt(2)) - F0_21[-1, ...]*(1/np.sqrt(2)));
	# 			ref_normal_y_B = 1/detJ0*F0_11;
	# 			ref_normal_y_B[0, ...] = 1/detJ0[0, ...]*(-F0_12[0, ...]*(-1/np.sqrt(2)) + F0_11[0, ...]*(1/np.sqrt(2)));
	# 			ref_normal_y_B[-1, ...] = 1/detJ0[-1, ...]*(-F0_12[-1, ...]*(1/np.sqrt(2)) + F0_11[-1, ...]*(1/np.sqrt(2)));

	# 			detJ_T = F11[i + self.mesh.N*j, :, -1:, :]*F22[i + self.mesh.N*j, :, -1:, :] - F12[i + self.mesh.N*j, :, -1:, :]*F21[i + self.mesh.N*j, :, -1:, :];
	# 			normal_x_T = 1/detJ_T*(F22[i + self.mesh.N*j, :, -1:, :]*ref_normal_x_T - F21[i + self.mesh.N*j, :, -1:, :]*ref_normal_y_T);
	# 			normal_y_T = 1/detJ_T*(-F12[i + self.mesh.N*j, :, -1:, :]*ref_normal_x_T + F11[i + self.mesh.N*j, :, -1:, :]*ref_normal_y_T);
	# 			norm_mag = np.sqrt(normal_x_T**2 + normal_y_T**2);
	# 			normal_x_T /= norm_mag;
	# 			normal_y_T /= norm_mag;

	# 			detJ_B = F11[i + self.mesh.N*(j + 1), :, 0:1, :]*F22[i + self.mesh.N*(j + 1), :, 0:1, :] - F12[i + self.mesh.N*(j + 1), :, 0:1, :]*F21[i + self.mesh.N*(j + 1), :, 0:1, :];
	# 			normal_x_B = 1/detJ_B*(F22[i + self.mesh.N*(j + 1), :, 0:1, :]*ref_normal_x_B - F21[i + self.mesh.N*(j + 1), :, 0:1, :]*ref_normal_y_B);
	# 			normal_y_B = 1/detJ_B*(-F12[i + self.mesh.N*(j + 1), :, 0:1, :]*ref_normal_x_B + F11[i + self.mesh.N*(j + 1), :, 0:1, :]*ref_normal_y_B);
	# 			norm_mag = np.sqrt(normal_x_B**2 + normal_y_B**2);
	# 			normal_x_B /= norm_mag;
	# 			normal_y_B /= norm_mag;

	# 			metric_TB = 1/F0_t**2*((F0_21*F0_t)**2 + (F0_11*F0_t)**2)**0.5;
		
	# 			M1t_inv = np.linalg.inv(self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, metric_TB));
	# 			constraint_x_T = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_x_T*metric_TB)@E10_t[basis_idx_T, :];
	# 			Egamma0_normal_BT[row_slice, glb_idx_offset_x + elem_idx*size_local_sys:glb_idx_offset_x + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_T;

	# 			constraint_y_T = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_y_T*metric_TB)@E10_t[basis_idx_T, :];
	# 			Egamma0_normal_BT[row_slice, glb_idx_offset_y + elem_idx*size_local_sys:glb_idx_offset_y + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_T;
				
	# 			constraint_x_B = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_x_B*metric_TB)@E10_t[basis_idx_B, :];
	# 			Egamma0_normal_BT[row_slice, glb_idx_offset_x + (elem_idx + self.mesh.N)*size_local_sys:glb_idx_offset_x + (elem_idx + self.mesh.N)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_B;

	# 			constraint_y_B = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_y_B*metric_TB)@E10_t[basis_idx_B, :];
	# 			Egamma0_normal_BT[row_slice, glb_idx_offset_y + (elem_idx + self.mesh.N)*size_local_sys:glb_idx_offset_y + (elem_idx + self.mesh.N)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_B;

	# 			if j == 0 and BC_B == 'essential':  # bottom boundary
	# 				row_slice_b = slice((i)*self.mesh.p_t*(self.mesh.p_xy + 1), (i + 1)*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 				detJ_B = F11[i + self.mesh.N*j, :, 0:1, :]*F22[i + self.mesh.N*j, :, 0:1, :] - F12[i + self.mesh.N*j, :, 0:1, :]*F21[i + self.mesh.N*j, :, 0:1, :];
	# 				normal_x_B = 1/detJ_B*(F22[i + self.mesh.N*j, :, 0:1, :]*ref_normal_x_B - F21[i + self.mesh.N*j, :, 0:1, :]*ref_normal_y_B);
	# 				normal_y_B = 1/detJ_B*(-F12[i + self.mesh.N*j, :, 0:1, :]*ref_normal_x_B + F11[i + self.mesh.N*j, :, 0:1, :]*ref_normal_y_B);
	# 				norm_mag = np.sqrt(normal_x_B**2 + normal_y_B**2);
	# 				normal_x_B /= norm_mag;
	# 				normal_y_B /= norm_mag;

	# 				metric_B = 1/F0_t**2*((F0_21*F0_t)**2 + (F0_11*F0_t)**2)**0.5;
			
	# 				constraint_x_B_b = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_x_B*metric_B)@E10_t[basis_idx_B, :];
	# 				Egamma0_normal_essential[row_slice_b, glb_idx_offset_x + elem_idx*size_local_sys:glb_idx_offset_x + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_B_b;

	# 				constraint_y_B_b = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_y_B*metric_B)@E10_t[basis_idx_B, :];
	# 				Egamma0_normal_essential[row_slice_b, glb_idx_offset_y + elem_idx*size_local_sys:glb_idx_offset_y + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_B_b;

	# 			if j == self.mesh.M - 2 and BC_T == 'essential':  # top boundary
	# 				row_slice_t = slice((i)*self.mesh.p_t*(self.mesh.p_xy + 1) + (BC_B == 'essential')*self.N*self.mesh.p_t*(self.mesh.p_xy + 1), (i + 1)*self.mesh.p_t*(self.mesh.p_xy + 1) + (BC_B == 'essential')*self.N*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 				detJ_T = F11[i + self.mesh.N*(j + 1), :, -1:, :]*F22[i + self.mesh.N*(j + 1), :, -1:, :] - F12[i + self.mesh.N*(j + 1), :, -1:, :]*F21[i + self.mesh.N*(j + 1), :, -1:, :];
	# 				normal_x_T = 1/detJ_T*(F22[i + self.mesh.N*(j + 1), :, -1:, :]*ref_normal_x_T - F21[i + self.mesh.N*(j + 1), :, -1:, :]*ref_normal_y_T);
	# 				normal_y_T = 1/detJ_T*(-F12[i + self.mesh.N*(j + 1), :, -1:, :]*ref_normal_x_T + F11[i + self.mesh.N*(j + 1), :, -1:, :]*ref_normal_y_T);
	# 				norm_mag = np.sqrt(normal_x_T**2 + normal_y_T**2);
	# 				normal_x_T /= norm_mag;
	# 				normal_y_T /= norm_mag;

	# 				metric_T = 1/F0_t**2*((F0_21*F0_t)**2 + (F0_11*F0_t)**2)**0.5;
			
	# 				constraint_x_T_b = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_x_T*metric_T)@E10_t[basis_idx_T, :];
	# 				Egamma0_normal_essential[row_slice_t, glb_idx_offset_x + (elem_idx + self.mesh.N)*size_local_sys:glb_idx_offset_x + (elem_idx + self.mesh.N)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_T_b;

	# 				constraint_y_T_b = self.l2innerProduct(psi_t_T, psi_t_T, self.mesh.wx_hiDOP, one, self.mesh.wt_hiDOP, normal_y_T*metric_T)@E10_t[basis_idx_T, :];
	# 				Egamma0_normal_essential[row_slice_t, glb_idx_offset_y + (elem_idx + self.mesh.N)*size_local_sys:glb_idx_offset_y + (elem_idx + self.mesh.N)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_T_b;
		
	# 	# L-R interfaces
	# 	row_counter = 0;
	# 	for i in range(self.mesh.N - 1):
	# 		for j in range(self.mesh.M):
	# 			elem_idx = i + self.mesh.N*j;
	# 			row_slice = slice((row_counter)*self.mesh.p_t*(self.mesh.p_xy + 1), (row_counter + 1)*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 			row_counter += 1;

	# 			F0_11, F0_12, F0_21, F0_22, F0_t = self.mesh.get_J(XI_R, ETA_R, TAU_R, i, j);
	# 			detJ0 = F0_11*F0_22 - F0_12*F0_21;
	# 			ref_normal_x_R = -1/detJ0*F0_22;
	# 			ref_normal_x_R[:, 0, ...] = 1/detJ0[:, 0, ...]*(F0_22[:, 0, ...]*(-1/np.sqrt(2)) - F0_21[:, 0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_x_R[:, -1, ...] = 1/detJ0[:, -1, ...]*(F0_22[:, -1, ...]*(-1/np.sqrt(2)) - F0_21[:, -1, ...]*(1/np.sqrt(2)));
	# 			ref_normal_y_R = 1/detJ0*F0_12;
	# 			ref_normal_y_R[:, 0, ...] = 1/detJ0[:, 0, ...]*(-F0_12[:, 0, ...]*(-1/np.sqrt(2)) + F0_11[:, 0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_y_R[:, -1, ...] = 1/detJ0[:, -1, ...]*(-F0_12[:, -1, ...]*(-1/np.sqrt(2)) + F0_11[:, -1, ...]*(1/np.sqrt(2)));
	# 			ref_normal_x_L = 1/detJ0*F0_22;
	# 			ref_normal_x_L[:, 0, ...] = 1/detJ0[:, 0, ...]*(F0_22[:, 0, ...]*(1/np.sqrt(2)) - F0_21[:, 0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_x_L[:, -1, ...] = 1/detJ0[:, -1, ...]*(F0_22[:, -1, ...]*(1/np.sqrt(2)) - F0_21[:, -1, ...]*(1/np.sqrt(2)));
	# 			ref_normal_y_L = -1/detJ0*F0_12;
	# 			ref_normal_y_L[:, 0, ...] = 1/detJ0[:, 0, ...]*(-F0_12[:, 0, ...]*(1/np.sqrt(2)) + F0_11[:, 0, ...]*(-1/np.sqrt(2)));
	# 			ref_normal_y_L[:, -1, ...] = 1/detJ0[:, -1, ...]*(-F0_12[:, -1, ...]*(1/np.sqrt(2)) + F0_11[:, -1, ...]*(1/np.sqrt(2)));

	# 			detJ_R = F11[i + self.mesh.N*j, -1:, :, :]*F22[i + self.mesh.N*j, -1:, :, :] - F12[i + self.mesh.N*j, -1:, :, :]*F21[i + self.mesh.N*j, -1:, :, :];
	# 			normal_x_R = 1/detJ_R*(F22[i + self.mesh.N*j, -1:, :, :]*ref_normal_x_R - F21[i + self.mesh.N*j, -1:, :, :]*ref_normal_y_R);
	# 			normal_y_R = 1/detJ_R*(-F12[i + self.mesh.N*j, -1:, :, :]*ref_normal_x_R + F11[i + self.mesh.N*j, -1:, :, :]*ref_normal_y_R);
	# 			norm_mag = np.sqrt(normal_x_R**2 + normal_y_R**2);
	# 			normal_x_R /= norm_mag;
	# 			normal_y_R /= norm_mag;

	# 			detJ_L = F11[i + 1 + self.mesh.N*j, 0:1, :, :]*F22[i + 1 + self.mesh.N*j, 0:1, :, :] - F12[i + 1 + self.mesh.N*j, 0:1, :, :]*F21[i + 1 + self.mesh.N*j, 0:1, :, :];
	# 			normal_x_L = 1/detJ_L*(F22[i + 1 + self.mesh.N*j, 0:1, :, :]*ref_normal_x_L - F21[i + 1 + self.mesh.N*j, 0:1, :, :]*ref_normal_y_L);
	# 			normal_y_L = 1/detJ_L*(-F12[i + 1 + self.mesh.N*j, 0:1, :, :]*ref_normal_x_L + F11[i + 1 + self.mesh.N*j, 0:1, :, :]*ref_normal_y_L);
	# 			norm_mag = np.sqrt(normal_x_L**2 + normal_y_L**2);
	# 			normal_x_L /= norm_mag;
	# 			normal_y_L /= norm_mag;

	# 			metric_LR = 1/F0_t**2*((F0_22*F0_t)**2 + (F0_12*F0_t)**2)**0.5;
		
	# 			M1t_inv = np.linalg.inv(self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, metric_LR));
	# 			constraint_x_R = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_x_R*metric_LR)@E10_t[basis_idx_R, :];
	# 			Egamma0_normal_LR[row_slice, glb_idx_offset_x + elem_idx*size_local_sys:glb_idx_offset_x + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_R;

	# 			constraint_y_R = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_y_R*metric_LR)@E10_t[basis_idx_R, :];
	# 			Egamma0_normal_LR[row_slice, glb_idx_offset_y + elem_idx*size_local_sys:glb_idx_offset_y + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_R;
				
	# 			constraint_x_L = self.l2innerProduct(psi_t_L, psi_t_L, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_x_L*metric_LR)@E10_t[basis_idx_L, :];
	# 			Egamma0_normal_LR[row_slice, glb_idx_offset_x + (elem_idx + 1)*size_local_sys:glb_idx_offset_x + (elem_idx + 1)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_L;

	# 			constraint_y_L = self.l2innerProduct(psi_t_L, psi_t_L, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_y_L*metric_LR)@E10_t[basis_idx_L, :];
	# 			Egamma0_normal_LR[row_slice, glb_idx_offset_y + (elem_idx + 1)*size_local_sys:glb_idx_offset_y + (elem_idx + 1)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_L;

	# 			if i == 0 and BC_L == 'essential':  # left boundary
	# 				row_slice_l = slice((j)*self.mesh.p_t*(self.mesh.p_xy + 1) + ((BC_T == 'essential') + (BC_B == 'essential'))*self.N*self.mesh.p_t*(self.mesh.p_xy + 1), (j + 1)*self.mesh.p_t*(self.mesh.p_xy + 1) + ((BC_T == 'essential') + (BC_B == 'essential'))*self.N*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 				detJ_L = F11[i + self.mesh.N*j, 0:1, :, :]*F22[i + self.mesh.N*j, 0:1, :, :] - F12[i + self.mesh.N*j, 0:1, :, :]*F21[i + self.mesh.N*j, 0:1, :, :];
	# 				normal_x_L = 1/detJ_L*(F22[i + self.mesh.N*j, 0:1, :, :]*ref_normal_x_L - F21[i + self.mesh.N*j, 0:1, :, :]*ref_normal_y_L);
	# 				normal_y_L = 1/detJ_L*(-F12[i + self.mesh.N*j, 0:1, :, :]*ref_normal_x_L + F11[i + self.mesh.N*j, 0:1, :, :]*ref_normal_y_L);
	# 				norm_mag = np.sqrt(normal_x_L**2 + normal_y_L**2);
	# 				normal_x_L /= norm_mag;
	# 				normal_y_L /= norm_mag;

	# 				metric_L = 1/F0_t**2*((F0_22*F0_t)**2 + (F0_12*F0_t)**2)**0.5;
			
	# 				constraint_x_L_b = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_x_L*metric_L)@E10_t[basis_idx_L, :];
	# 				Egamma0_normal_essential[row_slice_l, glb_idx_offset_x + elem_idx*size_local_sys:glb_idx_offset_x + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_L_b;

	# 				constraint_y_L_b = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_y_L*metric_L)@E10_t[basis_idx_L, :];
	# 				Egamma0_normal_essential[row_slice_l, glb_idx_offset_y + elem_idx*size_local_sys:glb_idx_offset_y + elem_idx*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_L_b;

	# 			if i == self.mesh.N - 2 and BC_R == 'essential':  # right boundary
	# 				row_slice_r = slice((j)*self.mesh.p_t*(self.mesh.p_xy + 1) + ((BC_T == 'essential')*self.N + (BC_B == 'essential')*self.N + (BC_L == 'essential')*self.M)*self.mesh.p_t*(self.mesh.p_xy + 1), (j + 1)*self.mesh.p_t*(self.mesh.p_xy + 1) + ((BC_T == 'essential')*self.N + (BC_B == 'essential')*self.N + (BC_L == 'essential')*self.M)*self.mesh.p_t*(self.mesh.p_xy + 1));
	# 				detJ_R = F11[i + self.mesh.N*j + 1, -1:, :, :]*F22[i + self.mesh.N*j + 1, -1:, :, :] - F12[i + self.mesh.N*j + 1, -1:, :, :]*F21[i + self.mesh.N*j + 1, -1:, :, :];
	# 				normal_x_R = 1/detJ_R*(F22[i + self.mesh.N*j + 1, -1:, :, :]*ref_normal_x_R - F21[i + self.mesh.N*j + 1, -1:, :, :]*ref_normal_y_R);
	# 				normal_y_R = 1/detJ_R*(-F12[i + self.mesh.N*j + 1, -1:, :, :]*ref_normal_x_R + F11[i + self.mesh.N*j + 1, -1:, :, :]*ref_normal_y_R);
	# 				norm_mag = np.sqrt(normal_x_R**2 + normal_y_R**2);
	# 				normal_x_R /= norm_mag;
	# 				normal_y_R /= norm_mag;

	# 				metric_R = 1/F0_t**2*((F0_22*F0_t)**2 + (F0_12*F0_t)**2)**0.5;
			
	# 				constraint_x_R_b = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_x_R*metric_R)@E10_t[basis_idx_R, :];
	# 				Egamma0_normal_essential[row_slice_r, glb_idx_offset_x + (elem_idx + 1)*size_local_sys:glb_idx_offset_x + (elem_idx + 1)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_x_R_b;

	# 				constraint_y_R_b = self.l2innerProduct(psi_t_R, psi_t_R, one, self.mesh.wy_hiDOP, self.mesh.wt_hiDOP, normal_y_R*metric_R)@E10_t[basis_idx_R, :];
	# 				Egamma0_normal_essential[row_slice_r, glb_idx_offset_y + (elem_idx + 1)*size_local_sys:glb_idx_offset_y + (elem_idx + 1)*size_local_sys + self.mesh.nNodes_per_elem*(self.mesh.p_t + 1)] = M1t_inv@constraint_y_R_b;

	# 	Egamma0_normal = np.vstack((Egamma0_normal_LR, Egamma0_normal_BT));

	# 	B = sp.bmat([[np.ones((Egamma0_normal.shape[0], 1)), None], [None, sp.eye(Egamma0_normal_essential.shape[0], format = 'csr')]], format = 'csr');
	# 	return Egamma0_normal, Egamma0_normal_essential, B;

	# def Ethetagamma(self,Egamma0_normal, Egamma0_normal_essential, BC_L = 'natural', BC_R = 'natural', BC_T = 'natural', BC_B = 'natural'):
	# 	j = np.vstack(((np.arange(self.p_t)[:, None]*self.mesh.nNodes_per_elem + np.arange(self.mesh.p_xy, self.mesh.N*(self.mesh.M - 1)*(self.mesh.p_xy + 1) - 1, self.mesh.p_xy + 1)).ravel(), 
	# 				  		(np.arange(self.p_t)[:, None]*self.mesh.nNodes_per_elem + np.arange(self.mesh.p_xy + 1, self.mesh.N*(self.mesh.M - 1)*(self.mesh.p_xy + 1) - 1, self.mesh.p_xy + 1)).ravel())).T.flatten();
	# 	j = np.concatenate((j, j + (self.p_xy + 1)*(self.p_t)*((self.N - 1)*self.M)));
	# 	if j.shape[0] > 0:
	# 		i = np.repeat(np.arange(j.shape[0]//4), 4);
	# 		v = np.vstack((-np.ones(i.shape[0]//4), np.ones(i.shape[0]//4), -np.ones(i.shape[0]//4), np.ones(i.shape[0]//4))).T.flatten();
	# 		corner_constraint = sp.csr_matrix((v, (i, j)), shape = (i.max() + 1, Egamma0_normal.shape[0]));
	# 	else:
	# 		corner_constraint = sp.csr_matrix((0, Egamma0_normal.shape[0]));

	# 	# j = np.zeros(0, dtype = int);
		
	# 	# if BC_B == 'essential':
	# 	# 	j = np.concatenate((j, np.vstack((np.arange(self.mesh.p_xy, self.mesh.N*(self.mesh.p_xy + 1) - 1, self.mesh.p_xy + 1), 
	# 	# 			  		np.arange(self.mesh.p_xy + 1, self.mesh.N*(self.mesh.p_xy + 1) - 1, self.mesh.p_xy + 1))).T.flatten()));
	# 	# if BC_T == 'essential':
	# 	# 	j = np.concatenate((j, (BC_B == 'essential')*self.mesh.N*(self.mesh.p_xy + 1) + np.vstack((np.arange(self.mesh.p_xy, self.mesh.N*(self.mesh.p_xy + 1)*self.mesh.p_t - 1, self.mesh.p_xy + 1), 
	# 	# 			  		np.arange(self.mesh.p_xy + 1, self.mesh.N*(self.mesh.p_xy + 1)*self.mesh.p_t, self.mesh.p_xy + 1))).T.flatten()));
	# 	# if BC_L == 'essential':
	# 	# 	j = np.concatenate((j, ((BC_B == 'essential') + (BC_T == 'essential'))*self.mesh.N*(self.mesh.p_xy + 1) + np.vstack((np.arange(self.mesh.p_xy, self.mesh.M*(self.mesh.p_xy + 1)*self.mesh.p_t - 1, self.mesh.p_xy + 1), 
	# 	# 			  		np.arange(self.mesh.p_xy + 1, self.mesh.M*(self.mesh.p_xy + 1)*self.mesh.p_t, self.mesh.p_xy + 1))).T.flatten()));
	# 	# if BC_R == 'essential':
	# 	# 	j = np.concatenate((j, ((BC_B == 'essential') + (BC_T == 'essential') + (BC_L == 'essential'))*self.mesh.N*(self.mesh.p_xy + 1) + np.vstack((np.arange(self.mesh.p_xy, self.mesh.M*(self.mesh.p_xy + 1)*self.mesh.p_t - 1, self.mesh.p_xy + 1), 
	# 	# 			  		np.arange(self.mesh.p_xy + 1, self.mesh.M*(self.mesh.p_xy + 1)*self.mesh.p_t, self.mesh.p_xy + 1))).T.flatten()));
	# 	# if j.shape[0] > 0:
	# 	# 	i = np.repeat(np.arange(j.shape[0]//2), 2);
	# 	# 	v = np.vstack((-np.ones(i.shape[0]//2), np.ones(i.shape[0]//2))).T.flatten();
	# 	# 	corner_constraint_BC = sp.csr_matrix((v, (i, j)), shape = (i.max() + 1, Egamma0_normal_essential.shape[0]));
	# 	# else:
	# 	# 	corner_constraint_BC = sp.csr_matrix((0, Egamma0_normal_essential.shape[0]));

	# 	return corner_constraint #, corner_constraint_BC;

	def l2innerProduct(self, f, g, wx, wy, wt, metric, local = True):
		if local:
			I = np.einsum('ixyt, jxyt, xyt, x, y, t -> ij', f, g, metric, wx, wy, wt);
		else:
			I = np.einsum('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', f, g, metric, wx, wy, wt);
		return I

	def l2norm2(self, f, wx, wy, wt, metric):
		N = np.einsum('Kxyt, Kxyt, x, y, t', f**2, metric, wx, wy, wt);
		return N;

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

		# psi_i/psi_j are the same reference basis for every element; only the
		# per-element metric (detJ, ...) varies, so the per-element loop over
		# l2innerProduct + np.linalg.inv collapses into one batched contraction
		# over the element axis K (np.linalg.inv natively batches over (K, n, n)).
		if basis_k == 0:
			psi_i = self.basisEval(basis_k, xi, eta, tau);
			psi_j = psi_i;
			metric = self.mesh.detJ_hiDOP if hiDOP else self.mesh.detJ;
		elif basis_k == 1:
			_, _, psi_i = self.basisEval(basis_k, xi, eta, tau);
			psi_j = psi_i;
			if hiDOP:
				metric = self.mesh.detJ_hiDOP/self.mesh.J_hiDOP[:, 4, ...];
			else:
				metric = self.mesh.detJ/self.mesh.J[:, 4, ...];
		else:
			raise NotImplementedError("Mass matrices for k > 0 not implemented yet.");

		# weight (W) is either one scalar per element (K,) or a full per-quadrature-point
		# field (K, x, y, t) - the original per-element loop handled both transparently
		# via plain "W[i] * field" broadcasting, so mirror that here explicitly.
		W = np.asarray(W);
		if W.ndim == 1:
			metric = W[:, np.newaxis, np.newaxis, np.newaxis]*metric;
		else:
			metric = W*metric;
		M = np.einsum('ixyt, jxyt, Kxyt, x, y, t -> Kij', psi_i, psi_j, metric, wx, wy, wt, optimize = 'optimal');
		if inv: M = np.linalg.inv(M);
		return M;