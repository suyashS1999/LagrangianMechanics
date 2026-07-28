import numpy as np
import numeriX_spaceTime_v2.mimeticMachinery as miMc
import scipy.sparse as sp
import scipy.sparse.linalg as la
import matplotlib.pyplot as plt
# plt.style.use('/home/suyash/Uni/postdoc/mimeticSEMlagrangian/pltStyle.mplstyle')

class mesh3dspaceTimeTransfinite():
	def __init__(self, X0, X1, T, N, M, p_xy, p_t, Phi, dPhi, mapping_parms, p_hiDOP) -> None:
		self.X0 = X0;
		self.X1 = X1;
		self.T = T;
		self.p_xy = p_xy;
		self.p_t = p_t;
		self.p_hiDOP = p_hiDOP;
		self.N = N;
		self.M = M;
		self.Phi = Phi;
		self.dPhi = dPhi;
		self.mapping_parms = mapping_parms;
		self.nNodes_per_elem = (self.p_xy + 1)**2;
		self.nEdges_per_elem = 2*(self.p_xy + 1)*self.p_xy;
		self.nSurfs_per_elem = self.p_xy**2;
		self.nNodes = N*M*self.nNodes_per_elem;
		self.nEdges = N*M*self.nEdges_per_elem;
		self.nSurfs = N*M*self.nSurfs_per_elem;
		self.nPlot_x = None;
		self.nPlot_y = None;

		self.x = None;
		self.y = None;
		self.t = None;
		self.XI = None;
		self.ETA = None;
		self.TAU = None;
		self.xi = None;
		self.eta = None;
		self.tau = None;
		self.wx = None;
		self.wy = None;
		self.wt = None;
		self.coVar_metric = None;
		self.contraVar_metric = None;

	def get_mapping(self, xi, eta, tau, i, j): return self.Phi(xi, eta, tau, self.X0, self.X1, self.T, self.N, self.M, *self.mapping_parms, i, j);
	def get_J(self, xi, eta, tau, i, j): return self.dPhi(xi, eta, tau, self.X0, self.X1, self.T, self.N, self.M, *self.mapping_parms, i, j);
	def get_detJ(self, J): return J[0, ...]*J[3, ...] - J[1, ...]*J[2, ...];
	def get_coVar_metric(self, J): return (J[0, ...]**2 + J[2, ...]**2, \
										   J[0, ...]*J[1, ...] + J[2, ...]*J[3, ...], \
										   J[1, ...]**2 + J[3, ...]**2);
	def get_contraVar_metric(self, J): 
		det_J = self.get_detJ(J);
		return (1/det_J**2*(J[1, ...]**2 + J[3, ...]**2), \
				-1/det_J**2*(J[0, ...]*J[1, ...] + J[2, ...]*J[3, ...]), \
				1/det_J**2*(J[0, ...]**2 + J[2, ...]**2));

	def metric_0_forms(self, elem_idx, hiDOP): return self.detJ_hiDOP[elem_idx, ...] if hiDOP else self.detJ[elem_idx, ...];
	def metric_1_forms_t(self, elem_idx, hiDOP): return self.detJ_hiDOP[elem_idx, ...]/self.J_hiDOP[elem_idx, 4, ...] if hiDOP else self.detJ[elem_idx, ...]/self.J[elem_idx, 4, ...];
	# def metric_1_forms_xx(self, elem_idx, hiDOP): return self.detJ_hiDOP[elem_idx, ...]*self.contraVar_metric_hiDOP[elem_idx, 2, ...] if hiDOP else \
	# 													 self.detJ[elem_idx, ...]*self.contraVar_metric[elem_idx, 2, ...];
	# def metric_1_forms_xy(self, elem_idx, hiDOP): return -self.detJ_hiDOP[elem_idx, ...]*self.contraVar_metric_hiDOP[elem_idx, 1, ...] if hiDOP else \
	# 													 -self.detJ[elem_idx, ...]*self.contraVar_metric[elem_idx, 1, ...];
	# def metric_1_forms_yy(self, elem_idx, hiDOP): return self.detJ_hiDOP[elem_idx, ...]*self.contraVar_metric_hiDOP[elem_idx, 0, ...] if hiDOP else \
	# 													 self.detJ[elem_idx, ...]*self.contraVar_metric[elem_idx, 0, ...];
	# def metric_2_forms(self, elem_idx, hiDOP): return 1/self.detJ_hiDOP[elem_idx, ...] if hiDOP else 1/self.detJ[elem_idx, ...];

	def transfiniteMesh(self):
		gll = miMc.gaussLobatto();
		self.xi = gll.gllNodes(self.p_xy + 1);
		self.eta = gll.gllNodes(self.p_xy + 1);
		self.tau = gll.gllNodes(self.p_t + 1);
		self.wx = gll.gllWeights(self.xi);
		self.wy = gll.gllWeights(self.eta);
		self.wt = gll.gllWeights(self.tau);

		self.txi = np.concatenate(([-1.0], np.cumsum(self.wx) - 1));
		self.teta = np.concatenate(([-1.0], np.cumsum(self.wy) - 1));
		self.ttau = np.concatenate(([-1.0], np.cumsum(self.wt) - 1));

		# self.xi_hiDOP = gll.gaussNodes((self.p_hiDOP + 1));
		# self.eta_hiDOP = gll.gaussNodes((self.p_hiDOP + 1));
		# self.tau_hiDOP = gll.gaussNodes((self.p_hiDOP + 1));
		# self.tau_plot = np.linspace(-1.0, 1.0, self.p_hiDOP + 1);
		# self.wx_hiDOP = gll.gaussWeights(self.xi_hiDOP);
		# self.wy_hiDOP = gll.gaussWeights(self.eta_hiDOP);
		# self.wt_hiDOP = gll.gaussWeights(self.tau_hiDOP);
		self.xi_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.eta_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.tau_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.tau_plot = np.linspace(-1.0, 1.0, self.p_hiDOP + 1);
		self.wx_hiDOP = gll.gllWeights(self.xi_hiDOP);
		self.wy_hiDOP = gll.gllWeights(self.eta_hiDOP);
		self.wt_hiDOP = gll.gllWeights(self.tau_hiDOP);

		self.XI, self.ETA, self.TAU = np.meshgrid(self.xi, self.eta, self.tau, indexing = 'ij');

		self.XI_hiDOP, self.ETA_hiDOP, self.TAU_hiDOP = np.meshgrid(self.xi_hiDOP, self.eta_hiDOP, self.tau_hiDOP, indexing = 'ij');

		self.x = np.zeros((self.N*self.M, self.p_xy + 1, self.p_xy + 1, self.p_t + 1), dtype = float);
		self.y = np.zeros_like(self.x);
		self.t = np.zeros_like(self.x);
		self.x_hiDOP = np.zeros((self.N*self.M, (self.p_hiDOP + 1), (self.p_hiDOP + 1), (self.p_hiDOP + 1)), dtype = float);
		self.y_hiDOP = np.zeros_like(self.x_hiDOP);
		self.t_hiDOP = np.zeros_like(self.x_hiDOP);
		self.J = np.zeros((self.M*self.N, 5, self.p_xy + 1, self.p_xy + 1, self.p_t + 1), dtype = float);
		self.detJ = np.zeros((self.M*self.N, self.p_xy + 1, self.p_xy + 1, self.p_t + 1), dtype = float);
		self.coVar_metric = np.zeros((self.M*self.N, 3, (self.p_xy + 1), (self.p_xy + 1), (self.p_t + 1)), dtype = float);
		self.contraVar_metric = np.zeros((self.M*self.N, 3, (self.p_xy + 1), (self.p_xy + 1), (self.p_t + 1)), dtype = float);
		self.J_hiDOP = np.zeros((self.M*self.N, 5, (self.p_hiDOP + 1), (self.p_hiDOP + 1), (self.p_hiDOP + 1)), dtype = float);
		self.detJ_hiDOP = np.zeros((self.M*self.N, (self.p_hiDOP + 1), (self.p_hiDOP + 1), (self.p_hiDOP + 1)), dtype = float);
		self.coVar_metric_hiDOP = np.zeros((self.M*self.N, 3, (self.p_hiDOP + 1), (self.p_hiDOP + 1), (self.p_hiDOP + 1)), dtype = float);
		self.contraVar_metric_hiDOP = np.zeros((self.M*self.N, 3, (self.p_hiDOP + 1), (self.p_hiDOP + 1), (self.p_hiDOP + 1)), dtype = float);

		for j in range(self.M):
			for i in range(self.N):
				self.x[i + self.N*j, ...], self.y[i + self.N*j, ...], self.t[i + self.N*j, ...] = self.get_mapping(self.XI, self.ETA, self.TAU, i, j);
				self.x_hiDOP[i + self.N*j, ...], self.y_hiDOP[i + self.N*j, ...], self.t_hiDOP[i + self.N*j, ...] = self.get_mapping(self.XI_hiDOP, self.ETA_hiDOP, self.TAU_hiDOP, i, j);
				self.J[i + self.N*j, ...] = self.get_J(self.XI, self.ETA, self.TAU, i, j);
				self.detJ[i + self.N*j, ...] = self.get_detJ(self.J[i + self.N*j, ...]);
				self.J_hiDOP[i + self.N*j, ...] = self.get_J(self.XI_hiDOP, self.ETA_hiDOP, self.TAU_hiDOP, i, j);
				self.detJ_hiDOP[i + self.N*j, ...] = self.get_detJ(self.J_hiDOP[i + self.N*j, ...]);
				self.coVar_metric[i + self.N*j, ...] = self.get_coVar_metric(self.J[i + self.N*j, ...]);
				self.coVar_metric_hiDOP[i + self.N*j, ...] = self.get_coVar_metric(self.J_hiDOP[i + self.N*j, ...]);
				self.contraVar_metric[i + self.N*j, ...] = self.get_contraVar_metric(self.J[i + self.N*j, ...]);
				self.contraVar_metric_hiDOP[i + self.N*j, ...] = self.get_contraVar_metric(self.J_hiDOP[i + self.N*j, ...]);

		# self.xPlot = self.gridit(self.x_hiDOP);
		# self.yPlot = self.gridit(self.y_hiDOP);
		# self.tPlot = self.gridit(self.t_hiDOP);

		# W = self.wx[:, np.newaxis]@self.wy[np.newaxis, :];
		# self.W = np.einsum('ikl, kl -> ikl', self.detJ, W).flatten();
		# self.w_mat = sp.diags(self.W, format = 'csr');

		# # # For high DOP integration
		# W_hiDOP = self.wx_hiDOP[:, np.newaxis]@self.wy_hiDOP[np.newaxis, :];
		# self.W_hiDOP = np.einsum('ikl, kl -> ikl', self.detJ_hiDOP, W_hiDOP).flatten();
		# self.w_mat_hiDOP = sp.diags(self.W_hiDOP, format = 'csr');
		
		return 0;
	
	def gridit(self, X):
		return np.hstack(np.hstack((X[np.arange(self.N*self.M).reshape(self.N, self.M, order = 'F'), ...])));

	def plotMesh(self, ax = None, color = 'cyan', alpha = 0.5, edgecolor = 'k', linewidth = 0.5):
		if ax is None:
			fig = plt.figure();
			ax = fig.add_subplot(111, projection = '3d');
		for i in range(self.x_hiDOP.shape[0]):
			# Plot the surfaces of the 3D elements
			# Face at xi = -1
			ax.plot_surface(self.x_hiDOP[i, 0, :, :], self.y_hiDOP[i, 0, :, :], self.t_hiDOP[i, 0, :, :], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
			# Face at xi = 1
			ax.plot_surface(self.x_hiDOP[i, -1, :, :], self.y_hiDOP[i, -1, :, :], self.t_hiDOP[i, -1, :, :], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
			# Face at eta = -1
			ax.plot_surface(self.x_hiDOP[i, :, 0, :], self.y_hiDOP[i, :, 0, :], self.t_hiDOP[i, :, 0, :], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
			# Face at eta = 1
			ax.plot_surface(self.x_hiDOP[i, :, -1, :], self.y_hiDOP[i, :, -1, :], self.t_hiDOP[i, :, -1, :], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
			# Face at tau = -1
			ax.plot_surface(self.x_hiDOP[i, :, :, 0], self.y_hiDOP[i, :, :, 0], self.t_hiDOP[i, :, :, 0], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
			# Face at tau = 1
			ax.plot_surface(self.x_hiDOP[i, :, :, -1], self.y_hiDOP[i, :, :, -1], self.t_hiDOP[i, :, :, -1], color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth)
		ax.set_xlabel(r'$x$');
		ax.set_ylabel(r'$y$');
		ax.set_zlabel(r'$t$');
		ax.set_aspect('equal');
		# ax.set_axis_off();
		return ax;

if __name__ == '__main__':
	X0 = [-1., 1.];
	X1 = [-1., 1.];
	T = 10;
	N = 4;
	M = 3;
	p_xy = 5;
	p_t = 1;
	mapping_parms = ();

	def Phi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = 22*(1 + r);
		y = 37 + 15*s + 15*r - 7*r*s;
		t = q;
		return x, y, t;

	def dPhi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(22*r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(r*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(15 - 7*s);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(15 - 7*r);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	msh = mesh3dspaceTimeTransfinite(X0, X1, T, N, M, p_xy, p_t, Phi, dPhi, mapping_parms, 4*p_xy);
	msh.transfiniteMesh();
	msh.plotMesh();
	plt.show();
