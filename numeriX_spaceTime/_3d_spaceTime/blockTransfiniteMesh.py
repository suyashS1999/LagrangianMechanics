import numpy as np
import numeriX_spaceTime.mimeticMachinery as miMc
import scipy.sparse as sp
import scipy.sparse.linalg as la
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class Interface:
	id: int
	block_I: int
	block_J: int  			# -1 if boundary
	side_I: str
	side_J: Optional[str]   # None if boundary

@dataclass
class Block:
	id: int
	ij: Tuple[int, int]
	interfaces: Dict[str, int]  # side -> interface id
	mesh: Dict
	sem: None

class mesh3dspaceTimeTransfinite:
	def __init__(self, X0, X1, T, N, M, p_xy, p_t, boundary_parms, p_hiDOP) -> None:
		self.X0 = X0;
		self.X1 = X1;
		self.T = T;
		self.p_xy = p_xy;
		self.p_t = p_t;
		self.p_hiDOP = p_hiDOP;
		self.N = N;
		self.M = M;
		self.boundary_parms = boundary_parms;
		self.nNodes_per_elem = (self.p_xy + 1)**2;
		self.nEdges_per_elem = 2*(self.p_xy + 1)*self.p_xy;
		self.nSurfs_per_elem = self.p_xy**2;
		self.nNodes = N*M*self.nNodes_per_elem;
		self.nEdges = N*M*self.nEdges_per_elem;
		self.nSurfs = N*M*self.nSurfs_per_elem;
		self.nPlot_x = None;
		self.nPlot_y = None;

		gll = miMc.gaussLobatto();
		
		self.xi = gll.gllNodes(self.p_xy + 1);
		self.eta = gll.gllNodes(self.p_xy + 1);
		self.tau = gll.gllNodes(self.p_t + 1);
		self.wx = gll.gllWeights(self.xi);
		self.wy = gll.gllWeights(self.eta);
		self.wt = gll.gllWeights(self.tau);
		self.xi_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.eta_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.tau_hiDOP = gll.gllNodes((self.p_hiDOP + 1));
		self.wx_hiDOP = gll.gllWeights(self.xi_hiDOP);
		self.wy_hiDOP = gll.gllWeights(self.eta_hiDOP);
		self.wt_hiDOP = gll.gllWeights(self.tau_hiDOP);
		self.XI, self.ETA, self.TAU = np.meshgrid(self.xi, self.eta, self.tau, indexing = 'ij');
		self.XI_hiDOP, self.ETA_hiDOP, self.TAU_hiDOP = np.meshgrid(self.xi_hiDOP, self.eta_hiDOP, self.tau_hiDOP, indexing = 'ij');

		self.x = None;
		self.y = None;
		self.t = None;
		self.coVar_metric = None;
		self.contraVar_metric = None;
		self.updateBoundaryParms();
		self.updateMetrics();
	
	def localNodeIDX(self, i, j, k):
		return i + (self.p_xy + 1)*j + (self.p_xy + 1)**2*k;

	def globalNodeIDX(self, n, m, i, j, k, globalOffsetINIT, globalOffsetELEM):
		return globalOffsetINIT + (n + self.N*m)*globalOffsetELEM + self.localNodeIDX(i, j, k);
	
	def updateBoundaryParms(self):
		self.Fx_L = self.boundary_parms['Fx_L'];
		self.Fx_R = self.boundary_parms['Fx_R'];
		self.Fx_B = self.boundary_parms['Fx_B'];
		self.Fx_T = self.boundary_parms['Fx_T'];

		self.Fy_L = self.boundary_parms['Fy_L'];
		self.Fy_R = self.boundary_parms['Fy_R'];
		self.Fy_B = self.boundary_parms['Fy_B'];
		self.Fy_T = self.boundary_parms['Fy_T'];

		self.dFx_L = self.boundary_parms['dFx_L'];
		self.dFx_R = self.boundary_parms['dFx_R'];
		self.dFx_B = self.boundary_parms['dFx_B'];
		self.dFx_T = self.boundary_parms['dFx_T'];

		self.dFy_L = self.boundary_parms['dFy_L'];
		self.dFy_R = self.boundary_parms['dFy_R'];
		self.dFy_B = self.boundary_parms['dFy_B'];
		self.dFy_T = self.boundary_parms['dFy_T'];
		return 0;
	
	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = (1 - s)*self.Fx_B(r) + s*self.Fx_T(r) + (1 - r)*self.Fx_L(s) + r*self.Fx_R(s) - (r*s*self.Fx_T(1) + r*(1 - s)*self.Fx_B(1) + s*(1 - r)*self.Fx_T(0) + (1 - r)*(1 - s)*self.Fx_B(0));
		y = (1 - s)*self.Fy_B(r) + s*self.Fy_T(r) + (1 - r)*self.Fy_L(s) + r*self.Fy_R(s) - (r*s*self.Fy_T(1) + r*(1 - s)*self.Fy_B(1) + s*(1 - r)*self.Fy_T(0) + (1 - r)*(1 - s)*self.Fy_B(0));
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFx_B(r) + s*self.dFx_T(r) + (-1)*self.Fx_L(s) + 1*self.Fx_R(s) - (1*s*self.Fx_T(1) + 1*(1 - s)*self.Fx_B(1) + s*(-1)*self.Fx_T(0) + (-1)*(1 - s)*self.Fx_B(0)));
		dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fx_B(r) + 1*self.Fx_T(r) + (1 - r)*self.dFx_L(s) + r*self.dFx_R(s) - (r*1*self.Fx_T(1) + r*(-1)*self.Fx_B(1) + 1*(1 - r)*self.Fx_T(0) + (1 - r)*(-1)*self.Fx_B(0)));
		dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFy_B(r) + s*self.dFy_T(r) + (-1)*self.Fy_L(s) + 1*self.Fy_R(s) - (1*s*self.Fy_T(1) + 1*(1 - s)*self.Fy_B(1) + s*(-1)*self.Fy_T(0) + (-1)*(1 - s)*self.Fy_B(0)));
		dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fy_B(r) + 1*self.Fy_T(r) + (1 - r)*self.dFy_L(s) + r*self.dFy_R(s) - (r*1*self.Fy_T(1) + r*(-1)*self.Fy_B(1) + 1*(1 - r)*self.Fy_T(0) + (1 - r)*(-1)*self.Fy_B(0)));
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def get_mapping(self, xi, eta, tau, i, j): return self.Phi(xi, eta, tau, self.X0, self.X1, self.T, self.N, self.M, i, j);
	def get_J(self, xi, eta, tau, i, j): return self.dPhi(xi, eta, tau, self.X0, self.X1, self.T, self.N, self.M, i, j);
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

	def updateMetrics(self):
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

class blockMesh3dspaceTime:
	def __init__(self, N, M, T, p_xy, p_t, p_hiDOP, blockTopology, blockMaps) -> None:
		self.N = N;
		self.M = M;
		self.T = T;
		self.p_xy = p_xy;
		self.p_t = p_t;
		self.p_hiDOP = p_hiDOP;
		self.blockTopology = blockTopology;
		self.blockMaps = blockMaps;
		self.parse_block_grid();

	def parse_block_grid(self):
		"""
		Parse a 2D boolean grid into:
		- numbered blocks
		- interface connectivity
		"""

		nrows, ncols = self.blockTopology.shape;

		# Step 1: assign block IDs
		block_map = {};
		blocks: List[Block] = [];

		X0 = [0., 1.];
		X1 = [0., 1.];
		T = self.T;

		bid = 0;
		for i in range(nrows):
			for j in range(ncols):
				if self.blockTopology[i, j]:
					block_map[(i, j)] = bid;
					blocks.append(Block(id = bid, ij = (i, j), interfaces = {}, mesh = mesh3dspaceTimeTransfinite(X0, X1, T, self.N, self.M, self.p_xy, self.p_t, self.blockMaps[i, j], self.p_hiDOP), sem = None));
					bid += 1;

		# Directions (row, col)
		directions = {
			"left":   (0, -1),
			"right":  (0,  1),
			"bottom": (1,  0),
			"top":    (-1, 0),
		};

		opposite = {
			"left": "right",
			"right": "left",
			"top": "bottom",
			"bottom": "top"
		};

		interfaces: List[Interface] = [];
		iface_id = 0;

		# Step 2: build interfaces
		for block in blocks:
			i, j = block.ij

			for side, (di, dj) in directions.items():
				ni, nj = i + di, j + dj;

				# Case 1: neighbor exists → internal interface
				if (ni, nj) in block_map:
					neighbor_id = block_map[(ni, nj)]

					# Avoid double creation
					if neighbor_id < block.id:
						continue

					iface = Interface(
						id = iface_id,
						block_I = block.id,
						block_J = neighbor_id,
						side_I = side,
						side_J = opposite[side]
					);

					# assign to both blocks
					block.interfaces[side] = iface_id;

					# find neighbor block and assign
					neighbor_block = blocks[neighbor_id];
					neighbor_block.interfaces[opposite[side]] = iface_id;

					interfaces.append(iface);
					iface_id += 1;

				# Case 2: boundary interface
				else:
					iface = Interface(
						id = iface_id,
						block_I = block.id,
						block_J = -1,
						side_I = side,
						side_J = None
					);

					block.interfaces[side] = iface_id;
					interfaces.append(iface);
					iface_id += 1;
		
		self.blocks, self.interfaces = blocks, interfaces;
		return 0;

	def plotMesh(self):
		fig = plt.figure();
		ax = fig.add_subplot(111, projection = '3d');
		for block in self.blocks:
			block.mesh.plotMesh(ax = ax);


if __name__ == '__main__':
	N = 3;
	M = 3;
	T = 0.1;
	p_xy = 2;
	p_t = 1;
	p_hiDOP = 3;

	blockTopology = np.array([[True, True], \
						   	  [False, True]]);

	blockMaps = np.empty(blockTopology.shape, dtype = object);
	## Block [0, 0] map
	blockMap_00 = {};
	blockMap_00['Fx_L'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_00['Fy_L'] = lambda y_hat: 1 + y_hat;
	blockMap_00['Fx_R'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_00['Fy_R'] = lambda y_hat: 1 + y_hat;
	blockMap_00['Fx_B'] = lambda x_hat: x_hat;
	blockMap_00['Fy_B'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_00['Fx_T'] = lambda x_hat: x_hat;
	blockMap_00['Fy_T'] = lambda x_hat: 2*np.ones_like(x_hat);

	blockMap_00['dFx_L'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_00['dFy_L'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_00['dFx_R'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_00['dFy_R'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_00['dFx_B'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_00['dFy_B'] = lambda x_hat: np.zeros_like(x_hat);
	blockMap_00['dFx_T'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_00['dFy_T'] = lambda x_hat: np.zeros_like(x_hat);
	blockMaps[0, 0] = blockMap_00;

	## Block [0, 1] map
	blockMap_01 = {};
	blockMap_01['Fx_L'] = lambda y_hat: 1 + np.zeros_like(y_hat);
	blockMap_01['Fy_L'] = lambda y_hat: 1 + y_hat;
	blockMap_01['Fx_R'] = lambda y_hat: 1 + np.ones_like(y_hat);
	blockMap_01['Fy_R'] = lambda y_hat: 1 + y_hat;
	blockMap_01['Fx_B'] = lambda x_hat: 1 + x_hat;
	blockMap_01['Fy_B'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_01['Fx_T'] = lambda x_hat: 1 + x_hat;
	blockMap_01['Fy_T'] = lambda x_hat: 2*np.ones_like(x_hat);

	blockMap_01['dFx_L'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_01['dFy_L'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_01['dFx_R'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_01['dFy_R'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_01['dFx_B'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_01['dFy_B'] = lambda x_hat: np.zeros_like(x_hat);
	blockMap_01['dFx_T'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_01['dFy_T'] = lambda x_hat: np.zeros_like(x_hat);
	blockMaps[0, 1] = blockMap_01;

	## Block [1, 1] map
	blockMap_11 = {};
	blockMap_11['Fx_L'] = lambda y_hat: 1 + np.zeros_like(y_hat);
	blockMap_11['Fy_L'] = lambda y_hat: y_hat;
	blockMap_11['Fx_R'] = lambda y_hat: 1 + np.ones_like(y_hat);
	blockMap_11['Fy_R'] = lambda y_hat: y_hat;
	blockMap_11['Fx_B'] = lambda x_hat: 1 + x_hat;
	blockMap_11['Fy_B'] = lambda x_hat: 0*np.ones_like(x_hat);
	blockMap_11['Fx_T'] = lambda x_hat: 1 + x_hat;
	blockMap_11['Fy_T'] = lambda x_hat: np.ones_like(x_hat);

	blockMap_11['dFx_L'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_11['dFy_L'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_11['dFx_R'] = lambda y_hat: np.zeros_like(y_hat);
	blockMap_11['dFy_R'] = lambda y_hat: np.ones_like(y_hat);
	blockMap_11['dFx_B'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_11['dFy_B'] = lambda x_hat: np.zeros_like(x_hat);
	blockMap_11['dFx_T'] = lambda x_hat: np.ones_like(x_hat);
	blockMap_11['dFy_T'] = lambda x_hat: np.zeros_like(x_hat);
	blockMaps[1, 1] = blockMap_11;

	bmesh = blockMesh3dspaceTime(N, M, T, p_xy, p_t, p_hiDOP, blockTopology, blockMaps);
	bmesh.plotMesh();
	plt.show();


	



