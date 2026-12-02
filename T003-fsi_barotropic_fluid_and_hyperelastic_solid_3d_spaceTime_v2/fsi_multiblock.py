import os
import sys
import time
import importlib
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la

here = os.path.dirname(os.path.abspath(__file__));
root = os.path.dirname(here);
sys.path[:0] = [root, here];
if not os.path.isfile('./pltStyle.mplstyle'): os.chdir(root);	# the sub-solver modules load ./pltStyle.mplstyle

from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime
from numeriX_spaceTime_v2.mimeticMachinery import CSRAssemblyCache
import caseSetup
flow_module = importlib.import_module('T004-viscous_barotropic_fluid_3d_spaceTime_v2.viscous_flow');
solid_module = importlib.import_module('T002-hyperelastic_solid_3d_spaceTime_v2.hyperelastic_solid');

# ==========================================================================
# Multi-block fluid-structure solver.
#
# The domain is a set of rectangular blocks, each with its own conforming
# N x M spectral element mesh and its own material: 'fluid' (viscous
# barotropic, T004 viscous_flow) or 'solid' (St Venant-Kirchhoff, T002
# hyperelastic_solid). Every block is assembled by its single-block
# sub-solver (assembleGlobalSysF, including the block's own inter-element
# and essential-BC constraints Egamma0) and the blocks are glued by
# Lagrange multipliers on the interfaces, exactly like the inter-element
# constraints inside a block (and like fsi.py, which does this for one
# fluid-solid pair):
#     (phi_A^k - phi_A^{k-1}) - (phi_B^k - phi_B^{k-1}) = 0,  k = 1..p_t,
# for both components at every pair of coincident interface nodes. The global
# system per Picard iteration is
#     [ S_1                C_1^T ] [ X_1 ]   [ F_1 ]
#     [       ...           ...  ] [ ... ] = [ ... ]
#     [            S_n     C_n^T ] [ X_n ]   [ F_n ]
#     [ C_1   ...   C_n      0   ] [ lam ]   [  0  ]
#
# Interfaces are given as (block A, side, block B, side) with sides
# 'L', 'R', 'B', 'T'; the nodes are paired by their reference coordinates
# (the meshes must conform). An optional fifth entry (sx, sy) makes the
# interface periodic: node X of A is paired with node X + (sx, sy) of B (the
# constraint is on the increments, so the copies stay exactly (sx, sy) apart). Redundant constraints are avoided generically,
# per component, with a union-find over (block, node) vertices and a ground
# vertex: every node that the block's own Egamma0 already constrains
# (essential BC) is joined to ground, and an interface row is only added if
# it joins two different sets. This covers nodes that are essential on both
# sides of an interface, and points shared by three or more blocks (one
# constraint less than the number of blocks meeting there, no cycles).
#
# Remeshing (remesh_every > 0). Every remesh_every slabs the fluid blocks are
# relabelled one by one with the single-block machinery (RemeshingMixin.
# remeshState: Coons patch of the block boundary, density / label map remap,
# momentum transfer with exact linear and angular momentum per block). The
# blocks stay conforming because the block boundaries are set here first:
#   - corners of every block are kept (they are block-interface points);
#   - sides glued to a solid (or to a block that is not remeshed) are kept:
#     the fluid-solid interface stays material, the solid keeps its labels;
#   - free surfaces and walls with at most one essential component slide
#     their nodes along the current boundary curve back to the reference
#     arclength distribution (a flap paddle side must be listed in the block
#     spec's 'remesh_fixed_sides', its prescribed motion is not uniform);
#   - fluid-fluid interfaces slide too; the side is redistributed in the
#     first block of the interface tuple and copied node by node to the
#     second, so the coincident nodes stay exactly coincident (the coupling
#     constrains increments only, so moving both copies is admissible).
# Block corners themselves remain Lagrangian, i.e. the block layout drifts
# with the flow (slowly, for waves: Stokes drift).
# ==========================================================================
SIDES = ('L', 'R', 'B', 'T');

class _UnionFind():
	def __init__(self): self.parent = {};
	def find(self, a):
		self.parent.setdefault(a, a);
		while self.parent[a] != a:
			self.parent[a] = self.parent[self.parent[a]];
			a = self.parent[a];
		return a;
	def union(self, a, b):
		ra, rb = self.find(a), self.find(b);
		if ra == rb: return False;
		self.parent[ra] = rb;
		return True;

class Block():
	def __init__(self, spec, p_xy, p_t, k):
		self.name, self.kind, self.case, self.N, self.M = spec['name'], spec['kind'], spec['case'], spec['N'], spec['M'];
		self.remesh = spec.get('remesh', self.kind == 'fluid');			# only fluid blocks can be relabelled
		self.fixed_sides = tuple(spec.get('remesh_fixed_sides', ()));
		c = self.case;
		self.msh = mesh3dspaceTimeTransfinite(c.X0, c.X1, c.T, self.N, self.M, p_xy, p_t, c.Phi, c.dPhi, c.mapping_parms, p_xy + k);
		self.msh.transfiniteMesh();
		self.sem = SEM3DspaceTime(self.msh);
		# sub-solver instance (no __init__: it would create a save directory per block);
		# only the attributes its assembly / constitutive methods read are set
		cls = flow_module.barotropicFuild3DSpaceTimeSolver if self.kind == 'fluid' else solid_module.hyperelasticSolid3DSpaceTimeSolver;
		s = cls.__new__(cls);
		s.case_defObj, s.p_xy, s.p_t, s.p_hiDOP, s.N, s.M, s.T = c, p_xy, p_t, p_xy + k, self.N, self.M, c.T;
		s._sysCache = None;
		self.solver = s;
		self.K = self.N*self.M;

class multiBlockFSISolver():
	def __init__(self, case_defObj, p_xy, p_t, k, Ndt, remesh_every = 0, momentum_transfer = 'hybrid', hist_every = 1):
		self.case_defObj = case_defObj;
		self.p_xy, self.p_t, self.k, self.Ndt = p_xy, p_t, k, Ndt;
		self.remesh_every, self.momentum_transfer = remesh_every, momentum_transfer;
		self.remesh_mode = getattr(case_defObj, 'remesh_mode', 'block');		# 'block' (remesh) or 'global' (remeshGlobal)
		self.hist_every = hist_every;		# the history keeps every hist_every-th slab end
		self.remesh_blocks, self.remesh_log = [], [];
		self.restore_mass = True;
		self.rigid_correction = 'transferred';		# see RemeshingMixin.remeshState
		self.T = case_defObj.T;
		self.blocks = [Block(spec, p_xy, p_t, k) for spec in case_defObj.blocks()];
		self.bidx = {b.name: i for i, b in enumerate(self.blocks)};
		ifs = case_defObj.interfaces();
		self.interfaces = [tuple(i[:4]) for i in ifs];
		self.interface_shift = {tuple(i[:4]): (tuple(i[4]) if len(i) > 4 else (0., 0.)) for i in ifs};
		self.period_x = getattr(case_defObj, 'period_x', None);		# periodic layout in x (point location across the seam in remeshGlobal)
		self.remesh_corner_rules = getattr(case_defObj, 'remesh_corner_rules', {});
		self.tol = getattr(case_defObj, 'nonlinear_tol', 1e-10);
		self.max_iter = 30;
		self.anderson_depth = 4;
		self.anderson_reg = 0.;
		self.permc_spec = getattr(case_defObj, 'permc_spec', 'COLAMD');		# SuperLU column ordering ('MMD_ATA': ~4x faster than COLAMD for the 38k-unknown flap system, 2x slower for the 10k floating plate)
		self.saveDir = os.path.join(here, 'data', case_defObj.name);
		self.figAnimSaveDir = os.path.join(self.saveDir, 'figs_anim');
		os.makedirs(self.figAnimSaveDir, exist_ok = True);
		self._sysCache = None;

		# element-local DoF layout, identical for every block (same p_xy, p_t)
		nN = (p_xy + 1)**2;
		self.nN = nN;
		self.idx_pi_x_st = slice(0, p_t*nN);
		self.idx_pi_y_st = slice(self.idx_pi_x_st.stop, self.idx_pi_x_st.stop + p_t*nN);
		self.idx_phi_x = slice(self.idx_pi_y_st.stop, self.idx_pi_y_st.stop + (p_t + 1)*nN);
		self.idx_phi_y = slice(self.idx_phi_x.stop, self.idx_phi_x.stop + (p_t + 1)*nN);
		self.idx_pi_x = slice(self.idx_phi_y.stop, self.idx_phi_y.stop + nN);
		self.idx_pi_y = slice(self.idx_pi_x.stop, self.idx_pi_x.stop + nN);
		self.size_local_sys = self.idx_pi_y.stop;
		for b in self.blocks:
			for a in ('idx_pi_x_st', 'idx_pi_y_st', 'idx_phi_x', 'idx_phi_y', 'idx_pi_x', 'idx_pi_y', 'size_local_sys'):
				setattr(b.solver, a, getattr(self, a));

	# ---------------------------------------------------------------- topology
	def setupTopology(self):
		L = self.size_local_sys;
		sem0 = self.blocks[0].sem;
		self.E10xy, self.E10_t = sem0.E10_xy(), sem0.E10_t();
		self.tEgamma0_loc_t, self.Egamma0_loc_t = sem0.tEgamma0_loc_t(), sem0.Egamma0_loc();
		off = 0;
		for b in self.blocks:
			c = b.case;
			b.Egamma0_x, b.B_x = b.sem.Egamma0(glb_idx_offset = self.idx_phi_x.start, glb_idx_offset_elem = L, BC_L = c.BC_L_x, BC_R = c.BC_R_x, BC_B = c.BC_B_x, BC_T = c.BC_T_x);
			b.Egamma0_y, b.B_y = b.sem.Egamma0(glb_idx_offset = self.idx_phi_y.start, glb_idx_offset_elem = L, BC_L = c.BC_L_y, BC_R = c.BC_R_y, BC_B = c.BC_B_y, BC_T = c.BC_T_y);
			b.n_main = L*b.K;
			b.n_sys = b.n_main + b.Egamma0_x.shape[0] + b.Egamma0_y.shape[0];
			b.offset = off;
			off += b.n_sys;
		self.n_blocks_total = off;
		self.C = self.couplingMatrix();
		self.n_total = off + self.C.shape[0];

	def _nodeCoord(self, b, e, i, j):
		return round(float(b.msh.x[e, i, j, 0]), 10), round(float(b.msh.y[e, i, j, 0]), 10);

	def sideNodes(self, b, side):
		# (element, i, j) of every node along a block side, ordered along the side
		p, N, M = self.p_xy, b.N, b.M;
		if side in ('B', 'T'):
			m = 0 if side == 'B' else M - 1; j = 0 if side == 'B' else p;
			return [(n + N*m, i, j) for n in range(N) for i in range(p)] + [(N - 1 + N*m, p, j)];
		n = 0 if side == 'L' else N - 1; i = 0 if side == 'L' else p;
		return [(n + N*m, i, j) for m in range(M) for j in range(p)] + [(n + N*(M - 1), i, p)];

	def _dof(self, b, comp, e, i, j, k):
		# column of phi_<comp>(node (i, j) of element e, time level k) in the global system
		start = self.idx_phi_x.start if comp == 'x' else self.idx_phi_y.start;
		nx = self.p_xy + 1;
		return b.offset + e*self.size_local_sys + start + i + nx*j + nx*nx*k;

	def couplingMatrix(self):
		L, nx, nN = self.size_local_sys, self.p_xy + 1, self.nN;
		rows, cols, vals = [], [], [];
		self.coupling_info = [];
		n_rows = 0;
		for comp in ('x', 'y'):
			uf = _UnionFind();
			start = self.idx_phi_x.start if comp == 'x' else self.idx_phi_y.start;
			# ground every node the blocks already constrain themselves (essential rows of Egamma0 have 2 entries)
			for bi, b in enumerate(self.blocks):
				E = (b.Egamma0_x if comp == 'x' else b.Egamma0_y).tocsr();
				ess = np.where(np.diff(E.indptr) == 2)[0];
				for r in ess:
					col = E.indices[E.indptr[r]];
					e, lid = (col - start)//L, (col - start) % L;
					s = lid % nN;
					uf.union((bi, *self._nodeCoord(b, e, s % nx, s//nx)), 'ground');
			for (nA, sA, nB, sB) in self.interfaces:
				A, B = self.blocks[self.bidx[nA]], self.blocks[self.bidx[nB]];
				sx, sy = self.interface_shift[(nA, sA, nB, sB)];
				nodesB = {self._nodeCoord(B, *nd): nd for nd in self.sideNodes(B, sB)};
				added = skipped = 0;
				for nd in self.sideNodes(A, sA):
					xy = self._nodeCoord(A, *nd);
					xyB = (round(xy[0] + sx, 10), round(xy[1] + sy, 10));
					if xyB not in nodesB:
						raise ValueError(f'interface {nA}.{sA} - {nB}.{sB}: node {xy} of {nA} has no coincident node on {nB} (non-conforming meshes)');
					if not uf.union((self.bidx[nA], *xy), (self.bidx[nB], *xyB)):
						skipped += 1; continue;
					ndB = nodesB[xyB];
					for k in range(1, self.p_t + 1):
						rows += [n_rows]*4;
						cols += [self._dof(A, comp, *nd, k), self._dof(B, comp, *ndB, k), self._dof(A, comp, *nd, k - 1), self._dof(B, comp, *ndB, k - 1)];
						vals += [-1., 1., 1., -1.];
						n_rows += 1;
					added += 1;
				if len(nodesB) != len(self.sideNodes(A, sA)):
					raise ValueError(f'interface {nA}.{sA} - {nB}.{sB}: sides have different numbers of nodes');
				self.coupling_info.append((comp, nA, sA, nB, sB, added, skipped));
		return sp.csr_matrix((vals, (rows, cols)), shape = (n_rows, self.n_blocks_total));

	# ---------------------------------------------------------------- state
	def setupState(self):
		for b in self.blocks:
			msh, sem, s, c = b.msh, b.sem, b.solver, b.case;
			b.psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
			b.psi_u, b.psi_v, _ = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
			_, _, b.psi_t_GLL = sem.k_formBasis(1, msh.xi, msh.eta, msh.tau);
			b.metric = msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...];
			phi_x0 = np.tile(msh.x[:, :, :, 0].reshape(b.K, -1, order = 'F').T, (self.p_t + 1, 1));
			phi_y0 = np.tile(msh.y[:, :, :, 0].reshape(b.K, -1, order = 'F').T, (self.p_t + 1, 1));
			X0r, Y0r = sem.reconstruct(phi_x0, b.psi0), sem.reconstruct(phi_y0, b.psi0);
			b.rho0 = c.rho0Func(X0r, Y0r);
			_, b.M1inv_t = sem.massMatrix(1, weight = b.rho0, hiDOP = True), sem.massMatrix(1, weight = b.rho0, inv = True, hiDOP = True);
			b.source_x, b.source_y = s.computeSourceTerms(msh, sem, b.rho0*c.gravity_x, b.rho0*c.gravity_y, b.psi0);
			if b.kind == 'fluid':
				b.Xo, b.Yo = phi_x0[:self.nN, :].copy(), phi_y0[:self.nN, :].copy();		# label map X_orig(X), nodal
				b.rho_mat = b.rho0.copy();												# rest density of the material at each label
				func = getattr(c, 'P_ambientFunc', None);								# reference pressure: a material field at the hiDOP points
				b.P_ref_mat = func(X0r, Y0r) if func is not None else np.full_like(b.rho0, c.P_ambient);
				b.P_amb = self.ambientPressure(b);
			b.phi_x_it, b.phi_y_it = phi_x0.copy(), phi_y0.copy();		# current space-time iterate
			b.phi_x_start, b.phi_y_start = phi_x0[self.p_t*self.nN:, :].copy(), phi_y0[self.p_t*self.nN:, :].copy();
			b.pi_x_start, b.pi_y_start = np.zeros(((self.p_t + 1)*self.nN, b.K)), np.zeros(((self.p_t + 1)*self.nN, b.K));
			b.pst_last_x, b.pst_last_y = np.zeros((self.nN, b.K)), np.zeros((self.nN, b.K));	# space-time momentum of the last time interval
			b.mon = self.updateConstitutive(b);
			# end level of every slab; u_*: slab-averaged nodal velocity (phi_end - phi_start)/dt, which
			# stays meaningful across a remesh (node positions jump there, the velocity does not)
			b.hist = {key: np.zeros((self.nN, b.K, self.Ndt//self.hist_every + 1)) for key in ('phi_x', 'phi_y', 'pi_x', 'pi_y', 'u_x', 'u_y')};
			b.hist['phi_x'][..., 0], b.hist['phi_y'][..., 0] = b.phi_x_start, b.phi_y_start;

	def ambientPressure(self, b):
		# reference pre-stress of a fluid block. The reference pressure is a material field kept at the
		# hiDOP points and remapped with them at a remesh (not re-evaluated at the nodal label map Xo:
		# its interpolation error times rho g would act as a pressure disturbance)
		return b.P_ref_mat - b.case.P_ref*b.rho_mat**b.case.gamma;

	# ---------------------------------------------------------------- remeshing
	def setupRemeshing(self):
		side_names = ('B', 'T', 'L', 'R');		# order of RemeshingMixin._sides() (non-periodic)
		partner = {};
		for nA, sA, nB, sB in self.interfaces:
			partner[(nA, sA)], partner[(nB, sB)] = (nB, sB), (nA, sA);
		self.remesh_blocks = [b for b in self.blocks if b.kind == 'fluid' and b.remesh];
		for b in self.remesh_blocks:
			s, c = b.solver, b.case;
			s._setupRemeshing(b.msh, b.sem);
			if s._periodic_x: raise NotImplementedError('multi-block remeshing: periodic blocks');
			flat = lambda F: F[:, :, :, 0].reshape(b.K, -1, order = 'F').T;
			b.gx_ref, b.gy_ref = s._elemToGlobal(flat(b.msh.x)), s._elemToGlobal(flat(b.msh.y));
			b.side_nodes = {name: G for name, (G, _) in zip(side_names, s._sides())};
			b.slide = [];
			for name in side_names:
				if name in b.fixed_sides: on = False;
				elif (b.name, name) in partner:
					o = self.blocks[self.bidx[partner[(b.name, name)][0]]];
					on = o.kind == 'fluid' and o.remesh;
				else:
					on = not (getattr(c, f'BC_{name}_x') == 'essential' and getattr(c, f'BC_{name}_y') == 'essential');
				b.slide.append(on);
		# fluid-fluid interfaces that slide: copy the side from block A to block B (interior side nodes)
		self.shared_sides = [];
		for nA, sA, nB, sB in self.interfaces:
			A, B = self.blocks[self.bidx[nA]], self.blocks[self.bidx[nB]];
			if not (A in self.remesh_blocks and B in self.remesh_blocks): continue;
			if not (A.slide[('B', 'T', 'L', 'R').index(sA)] and B.slide[('B', 'T', 'L', 'R').index(sB)]): continue;
			sx, sy = self.interface_shift[(nA, sA, nB, sB)];
			key = lambda X, g, dx = 0., dy = 0.: (round(float(X.gx_ref[g]) + dx, 10), round(float(X.gy_ref[g]) + dy, 10));
			GA, GB = A.side_nodes[sA][1:-1], B.side_nodes[sB];
			mapB = {key(B, g): g for g in GB};
			self.shared_sides.append((A, GA, B, np.array([mapB[key(A, g, sx, sy)] for g in GA]), (sx, sy)));


	def remesh(self, t_idx, verbose = True):
		bnd = {};
		for b in self.remesh_blocks:
			s = b.solver;
			gx, gy = s._elemToGlobal(b.phi_x_start), s._elemToGlobal(b.phi_y_start);
			bnd[b.name] = s._redistributeBoundary(b.msh, gx, gy, slide = b.slide);
		for A, GA, B, GB, (sx, sy) in self.shared_sides:
			bnd[B.name][0][GB], bnd[B.name][1][GB] = bnd[A.name][0][GA] + sx, bnd[A.name][1][GA] + sy;
		nN, rep = self.nN, (self.p_t + 1, 1);
		entry = {'t_idx': t_idx};
		for b in self.remesh_blocks:
			s = b.solver;
			phx, phy, pix, piy, b.Xo, b.Yo, b.rho0, b.rho_mat, info = s.remeshState(b.msh, b.sem, self.E10xy, b.psi0, b.psi_u, b.psi_v, b.rho0, b.rho_mat,
				b.phi_x_start, b.phi_y_start, b.pi_x_start[:nN, :], b.pi_y_start[:nN, :], b.pst_last_x, b.pst_last_y, b.Xo, b.Yo,
				momentum_transfer = self.momentum_transfer, boundary_nodes = bnd[b.name], material_fields = (b.P_ref_mat,), restore_mass = self.restore_mass, rigid_correction = self.rigid_correction);
			b.P_ref_mat = info['material_fields'][0];
			b.phi_x_start, b.phi_y_start = phx, phy;
			b.pi_x_start[:nN, :], b.pi_y_start[:nN, :] = pix, piy;
			# label-attached data: mass matrix, gravity, reference pressure
			_, b.M1inv_t = s.assembleMetricOperators(b.msh, b.sem, b.rho0);
			b.source_x, b.source_y = s.computeSourceTerms(b.msh, b.sem, b.rho0*b.case.gravity_x, b.rho0*b.case.gravity_y, b.psi0);
			b.P_amb = self.ambientPressure(b);
			s._sysCache = None;
			b.phi_x_it, b.phi_y_it = np.tile(phx, rep), np.tile(phy, rep);		# first iterate of the next slab
			b.mon = self.updateConstitutive(b);
			m = info['momentum_old'];
			entry[b.name] = dict(max_node_shift = info['max_node_shift'], min_detJ = info['min_detJ_new'], mass_remap_error = info['mass_remap_error'],
								 momentum_error_projected = np.abs(info['momentum_projected'] - m).max(), momentum_error = np.abs(info['momentum_new'] - m).max(),
								 n_locate_failures = info['n_locate_failures'], max_locate_outside = info['max_locate_outside'],
								 rigid_U = np.hypot(*info['rigid_correction'][:2]), rigid_omega = abs(info['rigid_correction'][2]));
		self._sysCache = None;
		self.remesh_log.append(entry);
		if verbose:
			print(f"\nremesh at t = {t_idx*self.T:.4f}: " + '; '.join(f"{b.name} shift {entry[b.name]['max_node_shift']:.2e}, mass remap {entry[b.name]['mass_remap_error']:.1e}, "
				  f"momentum projected/corrected {entry[b.name]['momentum_error_projected']:.1e}/{entry[b.name]['momentum_error']:.1e}" for b in self.remesh_blocks), flush = True);

	# ---------------------------------------------------------------- remeshing, global layout
	# remesh_mode = 'global' (case attribute). Unlike remesh(), which relabels every fluid
	# block inside its own region (block boundaries stay material lines), this resets the
	# block layout itself and transfers the state across block boundaries, so that fluid can
	# flow through fluid-fluid interfaces (e.g. past an obstacle that moves through the tank).
	# Corners (setupRemeshingGlobal):
	#   - corners of solid / non-remeshed blocks and the end points of every kept side (glued
	#     to a solid, listed in remesh_fixed_sides, or a wall with both components essential)
	#     stay where they are;
	#   - a corner on a wall with exactly one essential component (slip wall) that ends a
	#     fluid-fluid interface slides along the wall, its free coordinate keeping its
	#     reference offset from the other end of that interface (the interface through the
	#     corner of a moving obstacle stays perpendicular to the wall);
	#   - all other corners stay (Lagrangian).
	# Sides: kept sides keep their nodes; fluid-fluid interfaces (not physical) and walls with
	# a moved corner become the straight segment between the new corners with the reference
	# node fractions (walls with one essential component are straight); the remaining sliding
	# sides (free / open boundaries, walls with both corners in place) are redistributed along
	# their current curve, as in remesh(). Interfaces are always straightened, even with both
	# corners in place: as a material line an interface ending at the corner of an obstacle
	# folds over it when the fluid flows round the corner. Shared interfaces are copied from
	# block A to B; interiors are Coons patches. A corner on a natural (free / open) boundary
	# never slides.
	# Transfer: new nodes and quadrature points are located in the old configuration of all
	# remeshed fluid blocks (own block first) and the density (rho0/J), the material fields,
	# the label map and the Riesz representative of the momentum ('hybrid': without the
	# impulses on block-boundary nodes, which stay on their node) are evaluated in the owning
	# old block. The total fluid mass is restored with one factor, and one rigid-motion
	# correction for all remeshed blocks restores the total linear and angular momentum of
	# the transferred part.
	_ENDS = {'B': ('BL', 'BR'), 'T': ('TL', 'TR'), 'L': ('BL', 'TL'), 'R': ('BR', 'TR')};
	_SIDE_ORDER = ('B', 'T', 'L', 'R');		# RemeshingMixin._sides() order

	def setupRemeshingGlobal(self):
		if self.momentum_transfer != 'hybrid': raise NotImplementedError("remesh_mode 'global' supports momentum_transfer 'hybrid' only");
		self.setupRemeshing();
		R = self.remesh_blocks;
		key = lambda b, g: (round(float(b.gx_ref[g]), 10), round(float(b.gy_ref[g]), 10));
		inter = {(n, sd) for nA, sA, nB, sB in self.interfaces for n, sd in ((nA, sA), (nB, sB))};
		C = {};
		for b in R:
			NI, NJ = b.solver._NI, b.solver._NJ;
			b.corner_g = {'BL': 0, 'BR': NI - 1, 'TL': NI*(NJ - 1), 'TR': NI*NJ - 1};
			b.corner_key = {c: key(b, g) for c, g in b.corner_g.items()};
			for k in b.corner_key.values(): C.setdefault(k, dict(keep = False, wall = False, natural = False, ess = set(), partners = []));
			b.is_interface = [(b.name, sd) in inter for sd in self._SIDE_ORDER];
		for b in self.blocks:
			if b in R: continue;
			for X in b.case.X0:
				for Y in b.case.X1:
					k = (round(float(X), 10), round(float(Y), 10));
					if k in C: C[k]['keep'] = True;
		for b in R:
			for i, sd in enumerate(self._SIDE_ORDER):
				k0, k1 = (b.corner_key[e] for e in self._ENDS[sd]);
				if not b.slide[i]:
					C[k0]['keep'] = C[k1]['keep'] = True;
				elif (b.name, sd) in inter:
					C[k0]['partners'].append(k1); C[k1]['partners'].append(k0);
				else:
					ess = {comp for comp in (0, 1) if getattr(b.case, f'BC_{sd}_{"xy"[comp]}') == 'essential'};
					for k in (k0, k1): C[k]['wall'] = True; C[k]['ess'] |= ess; C[k]['natural'] |= not ess;
		for k, v in C.items():
			v['mode'] = 'keep';
			if not v['keep'] and v['wall'] and not v['natural'] and len(v['ess']) == 1 and v['partners']:
				v['mode'], v['free'], v['partner'] = 'slide', 1 - next(iter(v['ess'])), v['partners'][0];
		# explicit rules from the case (e.g. corners on a periodic seam, which touch no wall):
		# {corner: {component: partner corner}}, reference coordinates
		for k, rule in self.remesh_corner_rules.items():
			k = (round(float(k[0]), 10), round(float(k[1]), 10));
			if k not in C: raise ValueError(f'remesh_corner_rules: {k} is not a corner of a remeshed block');
			C[k]['mode'], C[k]['rule'] = 'rule', {int(c): (round(float(p[0]), 10), round(float(p[1]), 10)) for c, p in rule.items()};
		self.gcorners = C;

	def _globalBoundaries(self):
		R, C = self.remesh_blocks, self.gcorners;
		old, cur = {}, {};
		for b in R:
			gx, gy = b.solver._elemToGlobal(b.phi_x_start), b.solver._elemToGlobal(b.phi_y_start);
			old[b.name] = (gx, gy);
			for c, g in b.corner_g.items(): cur[b.corner_key[c]] = np.array([gx[g], gy[g]]);
		new = {k: v.copy() for k, v in cur.items()};
		for _ in range(4):		# (chains of sliding corners)
			for k, v in C.items():
				if v['mode'] == 'slide':
					i, pk = v['free'], v['partner'];
					new[k][i] = new[pk][i] + (k[i] - pk[i]);
				elif v['mode'] == 'rule':
					for i, pk in v['rule'].items(): new[k][i] = new[pk][i] + (k[i] - pk[i]);
		scale = max(max(np.ptp(gx), np.ptp(gy)) for gx, gy in old.values());
		moved = {k: np.hypot(*(new[k] - cur[k])) > 1e-12*scale for k in cur};
		bnd = {};
		for b in R:
			s = b.solver;
			gx, gy = old[b.name];
			ends = [tuple(b.corner_key[e] for e in self._ENDS[sd]) for sd in self._SIDE_ORDER];
			mv = [moved[k0] or moved[k1] for k0, k1 in ends];
			straight = [b.slide[i] and (mv[i] or b.is_interface[i]) for i in range(4)];
			for i, sd in enumerate(self._SIDE_ORDER):
				if mv[i] and not b.slide[i]: raise RuntimeError(f'remeshGlobal: kept side {b.name}.{sd} has a moved corner');
			gxb, gyb = s._redistributeBoundary(b.msh, gx, gy, slide = [b.slide[i] and not straight[i] for i in range(4)]);
			for c, g in b.corner_g.items(): gxb[g], gyb[g] = new[b.corner_key[c]];
			for i, sd in enumerate(self._SIDE_ORDER):
				if not straight[i]: continue;
				G, frac = b.side_nodes[sd], s._side_targets[i];
				A, B_ = new[ends[i][0]], new[ends[i][1]];
				gxb[G], gyb[G] = A[0] + frac*(B_[0] - A[0]), A[1] + frac*(B_[1] - A[1]);
			bnd[b.name] = [gxb, gyb];
		for A, GA, B, GB, (sx, sy) in self.shared_sides:
			bnd[B.name][0][GB], bnd[B.name][1][GB] = bnd[A.name][0][GA] + sx, bnd[A.name][1][GA] + sy;
		return old, bnd;

	def _hiBasis(self, b):
		msh, nx = b.msh, self.p_xy + 1;
		Lq = b.solver._basisFunction.evalBasis(0, msh.xi, msh.xi_hiDOP);
		Bsp = np.einsum('ia, jb -> jiab', Lq, Lq).reshape(nx*nx, Lq.shape[1], Lq.shape[1]);
		W = msh.wx_hiDOP[None, :, None]*msh.wy_hiDOP[None, None, :]*msh.detJ_hiDOP[..., 0];
		return Lq, Bsp, W;

	def _globalMass(self, b, rho, Bsp, W):
		gmap, nx, nG = b.solver._gmap, self.p_xy + 1, b.solver._mult.shape[0];
		Mk = np.einsum('iab, jab, Kab -> Kij', Bsp, Bsp, rho[..., 0]*W, optimize = True);
		rows = np.repeat(gmap[:, :, None], nx*nx, axis = 2).ravel();
		cols = np.repeat(gmap[:, None, :], nx*nx, axis = 1).ravel();
		return sp.csr_matrix((Mk.ravel(), (rows, cols)), shape = (nG, nG));

	def _locateGlobal(self, b, px, py, old, tol = 1e-8):
		# owner (index into remesh_blocks), element, (xi, eta) and outside distance of each point
		R, nodes = self.remesh_blocks, b.msh.xi;
		Q = px.shape[0];
		owner, E, XI, ETA, best = np.full(Q, -1), np.zeros(Q, dtype = int), np.zeros(Q), np.zeros(Q), np.full(Q, np.inf);
		SH = np.zeros(Q);		# x shift of the image in which the point was found (periodic layouts)
		order = [R.index(b)] + [i for i in range(len(R)) if R[i] is not b];
		shifts = (0.,) if self.period_x is None else (0., self.period_x, -self.period_x);
		for brute in (False, True):		# candidate elements from a k-d tree first, all elements for what is left
			for sh in shifts:
				for i in order:
					idx = np.where(best > tol)[0];
					if idx.size == 0: break;
					o = old[R[i].name];
					e, xi, eta, _, sc = R[i].solver._locatePoints(o.XE, o.YE, px[idx] + sh, py[idx], nodes, brute_force = brute, return_score = True, allow_unlocated = True);
					bt = sc < best[idx]; j = idx[bt];
					owner[j], E[j], XI[j], ETA[j], best[j], SH[j] = i, e[bt], xi[bt], eta[bt], sc[bt], sh;
		if np.isinf(best).any(): raise RuntimeError('remeshGlobal: %i points could not be located'%np.isinf(best).sum());
		return owner, E, XI, ETA, best, SH;

	def remeshGlobal(self, t_idx, verbose = True):
		R, nN, nx = self.remesh_blocks, self.nN, self.p_xy + 1;
		rep = (self.p_t + 1, 1);
		oldg, bnd = self._globalBoundaries();
		# ---- old state per block
		old = {};
		for b in R:
			s = b.solver;
			o = SimpleNamespace();
			o.XE, o.YE = b.phi_x_start, b.phi_y_start;
			o.gx, o.gy = oldg[b.name];
			_, Bsp, W = self._hiBasis(b);
			boundary = np.zeros(s._mult.shape[0], dtype = bool);
			for side, _ in s._sides(): boundary[side] = True;
			Px, Py = s._elemToGlobal(b.pi_x_start[:nN, :], average = False), s._elemToGlobal(b.pi_y_start[:nN, :], average = False);
			Sx, Sy = s._elemToGlobal(b.pst_last_x, average = False), s._elemToGlobal(b.pst_last_y, average = False);
			o.fbx, o.fby = np.where(boundary, -Px - Sx, 0.), np.where(boundary, -Py - Sy, 0.);		# end-level impulses on the block boundary
			o.Qx, o.Qy = Px + o.fbx, Py + o.fby;													# transferred part of the momentum
			Minv = la.factorized(self._globalMass(b, b.rho0, Bsp, W).tocsc());
			o.wx, o.wy = Minv(o.Qx)[s._gmap].T, Minv(o.Qy)[s._gmap].T;							# Riesz representative, element-local nodal
			o.massArea = b.rho0[..., 0]*b.msh.detJ_hiDOP[..., 0];
			o.rho_mat, o.P_ref_mat = b.rho_mat[..., 0], b.P_ref_mat[..., 0];
			o.Xo, o.Yo = b.Xo, b.Yo;
			o.mass = np.sum(b.rho0[..., 0]*W);
			old[b.name] = o;
		nodes, nodes_q = R[0].msh.xi, R[0].msh.xi_hiDOP;
		def byOwner(loc, fn):
			owner = loc[0]; out = np.empty(owner.shape[0]);
			for i, ob in enumerate(R):
				m = owner == i;
				if m.any(): out[m] = fn(ob, old[ob.name], loc[1][m], loc[2][m], loc[3][m]);
			return out;
		def evalHi(name, loc):
			def fn(ob, o, e, xi, eta):
				F = getattr(o, name); Kb = F.shape[0];
				Lx, _ = ob.solver._lagrange1D(nodes_q, xi); Ly, _ = ob.solver._lagrange1D(nodes_q, eta);
				v = np.einsum('Qab, aQ, bQ -> Q', F[e], Lx, Ly);
				return np.clip(v, F.reshape(Kb, -1).min(axis = 1)[e], F.reshape(Kb, -1).max(axis = 1)[e]);
			return byOwner(loc, fn);
		def evalNodal(name, loc):
			return byOwner(loc, lambda ob, o, e, xi, eta: ob.solver._evalNodal(getattr(o, name), e, xi, eta, nodes));
		def jacobian(loc):
			def fn(ob, o, e, xi, eta):
				Lx, dLx = ob.solver._lagrange1D(nodes, xi); Ly, dLy = ob.solver._lagrange1D(nodes, eta);
				Xe, Ye = o.XE[:, e].T.reshape(-1, nx, nx), o.YE[:, e].T.reshape(-1, nx, nx);
				f = lambda F, A, B: np.einsum('qji, iq, jq -> q', F, A, B);
				return f(Xe, dLx, Ly)*f(Ye, Lx, dLy) - f(Xe, Lx, dLy)*f(Ye, dLx, Ly);
			return byOwner(loc, fn);
		# ---- pass 1: new geometry, point location, density and material fields
		new = {};
		for bi, b in enumerate(R):
			s, K = b.solver, b.K;
			n = SimpleNamespace();
			gxb, gyb = bnd[b.name];
			n.gx, n.gy = s._coonsPatch(b.msh, gxb), s._coonsPatch(b.msh, gyb);
			n.phx, n.phy = n.gx[s._gmap].T, n.gy[s._gmap].T;
			Lq, n.Bsp, n.W = self._hiBasis(b);
			q = Lq.shape[1];
			xq = np.einsum('Kji, ia, jb -> Kab', n.phx.T.reshape(K, nx, nx), Lq, Lq);
			yq = np.einsum('Kji, ia, jb -> Kab', n.phy.T.reshape(K, nx, nx), Lq, Lq);
			n.locq = self._locateGlobal(b, xq.ravel(), yq.ravel(), old);
			locn = self._locateGlobal(b, n.gx, n.gy, old);
			rho_cur = evalHi('massArea', n.locq)/jacobian(n.locq);
			n.J_new = s.detJacobianCalc(self.E10xy, np.tile(n.phx, rep), np.tile(n.phy, rep), b.sem, b.psi_u, b.psi_v);
			n.rho0 = rho_cur.reshape(K, q, q)[..., None]*n.J_new;
			iJ = np.unravel_index(np.argmin(n.J_new[..., 0]), (K, q, q));
			n.minJ_xy = (float(xq[iJ]), float(yq[iJ]));
			material = lambda name, like: np.broadcast_to(evalHi(name, n.locq).reshape(K, q, q)[..., None], like.shape).copy();
			n.rho_mat, n.P_ref_mat = material('rho_mat', b.rho_mat), material('P_ref_mat', b.P_ref_mat);
			gXo, gYo = evalNodal('Xo', locn) - locn[5], evalNodal('Yo', locn);		# labels of a periodic image: shifted back
			n.Xo, n.Yo = gXo[s._gmap].T, gYo[s._gmap].T;
			n.shift = np.max(np.hypot(n.gx - old[b.name].gx, n.gy - old[b.name].gy));
			n.foreign = np.mean(n.locq[0] != bi);
			n.n_fail = int(np.sum(n.locq[4] > 1e-6) + np.sum(locn[4] > 1e-6));
			new[b.name] = n;
		mass_old = sum(o.mass for o in old.values());
		mass_new = sum(np.sum(n.rho0[..., 0]*n.W) for n in new.values());
		for n in new.values(): n.rho0 *= mass_old/mass_new;		# restore the total fluid mass
		# ---- pass 2: momentum (L2 projection of the Riesz representative), global rigid correction
		totals = lambda Px, Py, gx, gy: np.array([Px.sum(), Py.sum(), (gx*Py - gy*Px).sum()]);
		target = sum(totals(o.Qx, o.Qy, o.gx, o.gy) for o in old.values());
		for b in R:
			s, n, K = b.solver, new[b.name], b.K;
			q = n.W.shape[1]; nG = s._mult.shape[0];
			wq = n.rho0[..., 0]*n.W;
			proj = lambda name: np.bincount(s._gmap.ravel(), weights = np.einsum('iab, Kab -> Ki', n.Bsp, wq*evalNodal(name, n.locq).reshape(K, q, q)).ravel(), minlength = nG);
			n.Qx, n.Qy = proj('wx'), proj('wy');
			n.M = self._globalMass(b, n.rho0, n.Bsp, n.W);
		current = sum(totals(n.Qx, n.Qy, n.gx, n.gy) for n in new.values());
		xc = np.mean(np.concatenate([n.gx for n in new.values()])); yc = np.mean(np.concatenate([n.gy for n in new.values()]));
		nc = 3 if self.period_x is None else 2;		# periodic: angular momentum is not defined, correct the linear momentum only
		A = np.zeros((nc, nc));
		for n in new.values():
			nG = n.gx.shape[0];
			n.dP = [(n.M@bx, n.M@by) for bx, by in ((np.ones(nG), np.zeros(nG)), (np.zeros(nG), np.ones(nG)), (-(n.gy - yc), n.gx - xc))][:nc];
			A += np.column_stack([totals(dPx, dPy, n.gx, n.gy)[:nc] for dPx, dPy in n.dP]);
		coef = np.linalg.solve(A, (target - current)[:nc]);
		coef = np.append(coef, np.zeros(3 - nc));
		for n in new.values():
			for c, (dPx, dPy) in zip(coef[:nc], n.dP): n.Qx += c*dPx; n.Qy += c*dPy;
		momentum_error = np.abs(sum(totals(n.Qx, n.Qy, n.gx, n.gy) for n in new.values()) - target)[:nc].max();
		# ---- install the new state
		entry = {'t_idx': t_idx};
		for b in R:
			s, n, o = b.solver, new[b.name], old[b.name];
			Px, Py = n.Qx - o.fbx, n.Qy - o.fby;
			b.phi_x_start, b.phi_y_start = n.phx, n.phy;
			b.pi_x_start[:nN, :], b.pi_y_start[:nN, :] = (Px/s._mult)[s._gmap].T, (Py/s._mult)[s._gmap].T;
			b.Xo, b.Yo, b.rho0, b.rho_mat, b.P_ref_mat = n.Xo, n.Yo, n.rho0, n.rho_mat, n.P_ref_mat;
			_, b.M1inv_t = s.assembleMetricOperators(b.msh, b.sem, b.rho0);
			b.source_x, b.source_y = s.computeSourceTerms(b.msh, b.sem, b.rho0*b.case.gravity_x, b.rho0*b.case.gravity_y, b.psi0);
			b.P_amb = self.ambientPressure(b);
			s._sysCache = None;
			b.phi_x_it, b.phi_y_it = np.tile(n.phx, rep), np.tile(n.phy, rep);
			b.mon = self.updateConstitutive(b);
			entry[b.name] = dict(max_node_shift = n.shift, min_detJ = n.J_new.min(), n_locate_failures = n.n_fail, foreign_fraction = n.foreign,
								 min_detJ_x = n.minJ_xy[0], min_detJ_y = n.minJ_xy[1]);
		entry['global'] = dict(mass_remap_error = mass_new/mass_old - 1., momentum_error = momentum_error, rigid_U = np.hypot(*coef[:2]), rigid_omega = abs(coef[2]));
		self._sysCache = None;
		self.remesh_log.append(entry);
		if verbose:
			g = entry['global'];
			print(f"\nremesh at t = {t_idx*self.T:.4f}: mass remap {g['mass_remap_error']:.1e}, rigid U {g['rigid_U']:.1e} omega {g['rigid_omega']:.1e}; " +
				  ', '.join(f"{b.name} shift {entry[b.name]['max_node_shift']:.2e} foreign {entry[b.name]['foreign_fraction']:.2f} minJ {entry[b.name]['min_detJ']:.2f} at ({entry[b.name]['min_detJ_x']:.3f}, {entry[b.name]['min_detJ_y']:.3f})" for b in R), flush = True);

	def updateConstitutive(self, b):
		# stresses of the current iterate; returns the quantity monitored for convergence
		s, c = b.solver, b.case;
		if b.kind == 'fluid':
			b.det_J = s.detJacobianCalc(self.E10xy, b.phi_x_it, b.phi_y_it, b.sem, b.psi_u, b.psi_v);
			b.P_W = c.P_ref*(b.rho0/b.det_J)**c.gamma + b.P_amb;
			grads = s.computeVelocityGradient(self.E10_t, self.E10xy, b.phi_x_it, b.phi_y_it, b.sem, b.psi_t_GLL, b.psi_u, b.psi_v);
			b.sigma = s.computeCauchyStressVisc(*grads, c.mu, c.Lambda);
			return b.det_J;
		F = s.getF(self.E10xy, b.phi_x_it, b.phi_y_it, b.sem, b.psi_u, b.psi_v);
		b.det_J = s.detJacobian(*F);
		b.sigma = s.cauchy_stress(*F, c.mu, c.Lambda);
		return np.stack(F);

	def assembleBlock(self, b, t_idx):
		msh, s = b.msh, b.solver;
		w = (msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);
		H11, H12, H22 = (-s.HodgeTensor(b.psi_u, b.psi_v, sig*b.metric, *w) for sig in b.sigma);
		args_H = (H11, H12, H22, H11.transpose(0, 2, 1), H12.transpose(0, 2, 1), H22.transpose(0, 2, 1));
		common = (msh, b.M1inv_t, self.E10_t, self.E10xy, self.tEgamma0_loc_t, self.Egamma0_loc_t, b.Egamma0_x, b.Egamma0_y, b.B_x@b.c_x, b.B_y@b.c_y);
		tail = (b.pi_x_start, b.pi_y_start, b.phi_x_start, b.phi_y_start, b.source_x, b.source_y, b.traction_x, b.traction_y);
		if b.kind == 'fluid':
			Hp = s.HodgeTensor(b.psi_u, b.psi_v, b.P_W*b.metric, *w);
			return s.assembleGlobalSysF(*common, Hp, Hp.transpose(0, 2, 1), *args_H, *tail);
		return s.assembleGlobalSysF(*common, *args_H, *tail);

	def assembleGlobal(self, t_idx):
		parts = [self.assembleBlock(b, t_idx) for b in self.blocks];
		if self._sysCache is None:
			rows, cols = [], [];
			for b, (S, _) in zip(self.blocks, parts):
				rows.append(b.offset + np.repeat(np.arange(S.shape[0]), np.diff(S.indptr)));
				cols.append(b.offset + S.indices);
			Cc = self.C.tocoo();
			rows += [self.n_blocks_total + Cc.row, Cc.col];
			cols += [Cc.col, self.n_blocks_total + Cc.row];
			self._coupling_data = np.concatenate((Cc.data, Cc.data));
			self._sysCache = CSRAssemblyCache(np.concatenate(rows), np.concatenate(cols), (self.n_total, self.n_total));
		data = np.concatenate([S.data for S, _ in parts] + [self._coupling_data]);
		rhs = np.concatenate([F for _, F in parts] + [np.zeros(self.C.shape[0])]);
		return self._sysCache.assemble(data), rhs;

	def _anderson(self, g_hist, f_hist):
		F = np.column_stack(f_hist);
		q = F.shape[1];
		K = np.zeros((q + 1, q + 1));
		K[:q, :q] = F.T@F + self.anderson_reg*np.eye(q);
		K[:q, q] = K[q, :q] = 1.;
		alpha = np.linalg.solve(K, np.r_[np.zeros(q), 1.])[:q];
		return np.column_stack(g_hist)@alpha;

	# ---------------------------------------------------------------- time march
	def main(self, verbose = True):
		self.setupTopology();
		self.setupState();
		if self.remesh_every: self.setupRemeshing() if self.remesh_mode == 'block' else self.setupRemeshingGlobal();
		if verbose:
			print('blocks:', ', '.join(f'{b.name} ({b.kind}, {b.N}x{b.M}, [{b.case.X0[0]:g},{b.case.X0[1]:g}]x[{b.case.X1[0]:g},{b.case.X1[1]:g}])' for b in self.blocks));
			for comp, nA, sA, nB, sB, added, skipped in self.coupling_info:
				print(f'  coupling {comp}: {nA}.{sA} - {nB}.{sB}: {added} nodes coupled, {skipped} already tied (essential / via another block)');
			print(f'  global system: {self.n_total} unknowns, {self.C.shape[0]} interface multipliers');
		SOLN = np.zeros(self.n_total);
		self.iterations = np.zeros(self.Ndt, dtype = int);
		st = time.time();
		for t_idx in range(self.Ndt):
			if self.remesh_every and t_idx > 0 and t_idx % self.remesh_every == 0:
				self.remesh(t_idx, verbose = verbose) if self.remesh_mode == 'block' else self.remeshGlobal(t_idx, verbose = verbose);
			for b in self.blocks:
				b.c_x, b.c_y, b.traction_x, b.traction_y = flow_module.barotropicFuild3DSpaceTimeSolver.buildConstraintVectors(b.solver, b.msh, t_idx);
				bf = getattr(b.case, 'body_force', None);		# optional time-dependent body force (per unit mass, gravity sign convention)
				if bf is not None:
					gx, gy = bf((t_idx + 0.5)*self.T);
					stamp = (gx, gy, id(b.rho0));		# recompute only when the force or the label density changed
					if getattr(b, '_bf_stamp', None) != stamp:
						b.source_x, b.source_y = b.solver.computeSourceTerms(b.msh, b.sem, b.rho0*(b.case.gravity_x + gx), b.rho0*(b.case.gravity_y + gy), b.psi0);
						b._bf_stamp = stamp;
			g_hist, f_hist = [], [];
			iteration, resd = 0, 1.;
			while iteration < self.max_iter and resd > self.tol:
				iteration += 1;
				sys_, rhs = self.assembleGlobal(t_idx);
				cand = la.splu(sys_.tocsc(), permc_spec = self.permc_spec).solve(rhs);
				g_hist.append(cand); f_hist.append(cand - SOLN);
				if len(g_hist) > self.anderson_depth: g_hist.pop(0); f_hist.pop(0);
				SOLN = cand if len(g_hist) == 1 else self._anderson(g_hist, f_hist);
				resd2 = 0.;
				for b in self.blocks:
					sol = SOLN[b.offset:b.offset + b.n_main].reshape(-1, b.K, order = 'F');
					b.sol = sol;
					b.phi_x_it, b.phi_y_it = sol[self.idx_phi_x, :], sol[self.idx_phi_y, :];
					new = self.updateConstitutive(b);		# det J (fluid) / F (solid) of the new iterate
					resd2 += np.sum((new - b.mon)**2);
					b.mon = new;
				resd = np.sqrt(resd2) if iteration > 1 else 1.;
				if np.isnan(resd): break;
			self.iterations[t_idx] = iteration;
			if np.isnan(resd) or resd > 1e3:
				print(f'\nNo convergence at t = {(t_idx + 1)*self.T:0.4f} (residual {resd:.3e}). Stopping.');
				self.Ndt_done = t_idx;
				break;
			for b in self.blocks:
				sol, nN = b.sol, self.nN;
				b.pi_x_start[:nN, :], b.pi_y_start[:nN, :] = sol[self.idx_pi_x, :], sol[self.idx_pi_y, :];
				b.pst_last_x, b.pst_last_y = sol[self.idx_pi_x_st, :][(self.p_t - 1)*nN:, :].copy(), sol[self.idx_pi_y_st, :][(self.p_t - 1)*nN:, :].copy();
				b.phi_x_start, b.phi_y_start = b.phi_x_it[self.p_t*nN:, :].copy(), b.phi_y_it[self.p_t*nN:, :].copy();
				if (t_idx + 1) % self.hist_every == 0:
					h = (t_idx + 1)//self.hist_every;
					b.hist['u_x'][..., h] = (b.phi_x_it[self.p_t*nN:, :] - b.phi_x_it[:nN, :])/self.T;
					b.hist['u_y'][..., h] = (b.phi_y_it[self.p_t*nN:, :] - b.phi_y_it[:nN, :])/self.T;
					b.hist['phi_x'][..., h], b.hist['phi_y'][..., h] = b.phi_x_start, b.phi_y_start;
					b.hist['pi_x'][..., h], b.hist['pi_y'][..., h] = sol[self.idx_pi_x, :], sol[self.idx_pi_y, :];
			self.Ndt_done = t_idx + 1;
			if verbose and (t_idx % 10 == 0 or t_idx == self.Ndt - 1):
				el = time.time() - st;
				print(f't = {(t_idx + 1)*self.T:8.4f}  slab {t_idx + 1}/{self.Ndt}  iterations {iteration:2d}  residual {resd:.2e}  ({el/(t_idx + 1):.2f} s/slab, ETA {el/(t_idx + 1)*(self.Ndt - t_idx - 1)/60:.1f} min)', end = '\r', flush = True);
		if verbose: print();
		return self;

	def momentumTotals(self):
		# total end-of-slab linear momentum of all blocks (interface/essential reactions included)
		n = self.Ndt_done + 1;
		px = sum(b.hist['pi_x'][..., :n].sum(axis = (0, 1)) for b in self.blocks);
		py = sum(b.hist['pi_y'][..., :n].sum(axis = (0, 1)) for b in self.blocks);
		return px, py;

	def save(self, filename = None):
		c = self.case_defObj;
		n = self.Ndt_done//self.hist_every + 1;
		data = dict(dt = self.T, p_xy = self.p_xy, p_t = self.p_t, nN = self.nN, Ndt = self.Ndt_done, iterations = self.iterations[:self.Ndt_done],
					block_names = np.array([b.name for b in self.blocks]), block_kinds = np.array([b.kind for b in self.blocks]),
					remesh_every = self.remesh_every, momentum_transfer = self.momentum_transfer, hist_every = self.hist_every, remesh_mode = self.remesh_mode);
		log = self.remesh_log;
		data['remesh_t_idx'] = np.array([e['t_idx'] for e in log], dtype = int);
		for b in self.remesh_blocks:
			for key in ('max_node_shift', 'min_detJ', 'mass_remap_error', 'momentum_error_projected', 'momentum_error', 'n_locate_failures', 'foreign_fraction', 'min_detJ_x', 'min_detJ_y'):
				if log and key in log[0][b.name]: data[f'{b.name}_remesh_{key}'] = np.array([e[b.name][key] for e in log]);
		for key in ('mass_remap_error', 'momentum_error', 'rigid_U', 'rigid_omega'):
			if log and key in log[0].get('global', {}): data[f'remesh_global_{key}'] = np.array([e['global'][key] for e in log]);
		for b in self.blocks:
			data[f'{b.name}_N'], data[f'{b.name}_M'] = b.N, b.M;
			data[f'{b.name}_X0'], data[f'{b.name}_X1'] = np.array(b.case.X0), np.array(b.case.X1);
			data[f'{b.name}_x_breaks'], data[f'{b.name}_y_breaks'] = b.case._breaks('x_breaks', *b.case.X0, b.N), b.case._breaks('y_breaks', *b.case.X1, b.M);
			for key, v in b.hist.items(): data[f'{b.name}_{key}'] = v[..., :n];
		for key in ('a', 'b', 't_s', 'rho_s', 'mu_s', 'Lambda_s', 'solid_weight', 'h', 'L', 'g', 'period',
					'U', 't_ramp', 'H', 'H_f', 'w', 'x_L', 'x_R', 'rho_f', 'nu_f', 'Lambda_f', 'c0', 'E_s', 'nu_s', 'c_p_solid', 'G', 'period_x', 'top_moving'):
			if hasattr(c, key): data['case_' + key] = getattr(c, key);
		for key in ('paddle', 'wavelength', 'steepness', 'a', 'k', 'omega', 't_ramp', 'rho_w', 'c0', 'c0_factor', 'mu', 'Lambda'):
			if hasattr(c, 'wave'): data['wave_' + key] = getattr(c.wave, key);
		if filename is None:
			w = getattr(c, 'wave', c);
			c0f, Lam = getattr(w, 'c0_factor', 10.0), getattr(w, 'Lambda', 0.05);
			filename = 'soln_%s_%s_%dslabs_p%d%s%s%s.npz'%(c.name, '_'.join(f'{b.name}{b.N}x{b.M}' for b in self.blocks), self.Ndt_done, self.p_xy,
													'' if c0f == 10.0 else '_c0f%g'%c0f, '' if Lam == 0.05 else '_Lam%g'%Lam,
													'_remesh%d'%self.remesh_every if self.remesh_every else '');
		out = os.path.join(self.saveDir, filename);
		np.savez(out, **data);
		return out;

if __name__ == '__main__':
	# python3 T003-fsi_barotropic_fluid_and_hyperelastic_solid_3d_spaceTime_v2/fsi_multiblock.py [n_periods] [p_xy] [c0_factor] [n_dt_per_period] [remesh_every] [Lambda]
	#   Lambda: fluid second (bulk) viscosity; it damps the acoustic modes of the weakly compressible
	#   fluid (gravity waves are nearly divergence free and barely feel it). Default: waveTank's 0.05.
	n_periods = float(sys.argv[1]) if len(sys.argv) > 1 else 6.;
	p_xy = int(sys.argv[2]) if len(sys.argv) > 2 else 3;
	c0_factor = float(sys.argv[3]) if len(sys.argv) > 3 else 10.;
	n_dt = int(sys.argv[4]) if len(sys.argv) > 4 else 500;
	remesh_every = int(sys.argv[5]) if len(sys.argv) > 5 else 0;
	case = caseSetup.floatingPlate(c0_factor = c0_factor, n_dt_per_period = n_dt);
	if len(sys.argv) > 6: case.wave.Lambda = float(sys.argv[6]);
	Ndt = int(round(n_periods*case.period/case.T));
	solver = multiBlockFSISolver(case, p_xy, 1, 4, Ndt, remesh_every = remesh_every).main();
	print('saved', solver.save());
