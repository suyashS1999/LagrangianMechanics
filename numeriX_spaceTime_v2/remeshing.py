import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la
from numeriX_spaceTime_v2._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX_spaceTime_v2._3d_spaceTime.mimeticSEM import SEM3DspaceTime

class RemeshingMixin():
	'''
	Remeshing (relabelling) machinery shared by the space-time Lagrangian
	solvers. The host class must provide `case_defObj` and
	`detJacobianCalc(E10xy, phi_x, phi_y, sem, psi_u, psi_v)`, and call
	`_setupRemeshing(msh, sem)` once before the first remesh.
	'''
	# ==========================================================================
	# ======================= Remeshing (relabelling) ==========================
	# ==========================================================================
	# The barotropic Lagrangian is invariant under particle relabelling, so the
	# reference mesh can be swapped for a better one between two time slabs
	# without changing the physics. The fixed reference mesh `msh` keeps serving
	# as the label space X; what changes at a remesh is (i) the configuration
	# phi(X) at the start of the next slab, (ii) the momentum pi(X) and (iii) the
	# label-attached material data: the reference density, remapped such that
	#     rho0_new(X) / det J_new(X) = rho_current(phi_new(X)),
	# and the rest density rho_mat of the material at each label (it sets the
	# per-material EOS offset). Only the current state is remapped, never the
	# accumulated deformation since t = 0, which becomes as tangled as the
	# Lagrangian mesh itself. A label map X_orig(X) (values only) is also carried
	# along for label-dependent forcing terms (e.g. manufactured solutions).

	def _setupRemeshing(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime):
		# Topology and reference-mesh data needed by remeshState. Periodicity in
		# xi (O-grids) is taken from the case's BC_L_x, as in SEM3DspaceTime.Egamma0.
		self._basisFunction = sem.basisFunction;
		self._periodic_x = getattr(self.case_defObj, 'BC_L_x', None) == 'periodic';
		self._gmap, self._mult, self._NI, self._NJ = self._globalNodeMap(msh, self._periodic_x);
		K = msh.N*msh.M;
		gx_ref = self._elemToGlobal(msh.x[:, :, :, 0].reshape(K, -1, order = 'F').T);
		gy_ref = self._elemToGlobal(msh.y[:, :, :, 0].reshape(K, -1, order = 'F').T);
		self._r_blend, self._s_blend = self._blendingParams(gx_ref, gy_ref);
		self._side_targets = [self._sideArclength(msh, gx_ref, gy_ref, side, closed)[2] for side, closed in self._sides()];

	def _globalNodeMap(self, msh: mesh3dspaceTimeTransfinite, periodic_x = False):
		# Local (element, i + nx*j) -> global node g = I + NI*J of the structured
		# grid of GLL nodes: (N*p + 1) x (M*p + 1), or N*p x (M*p + 1) when xi is
		# periodic (the last column of nodes is the first one).
		p, N, M, nx = msh.p_xy, msh.N, msh.M, msh.p_xy + 1;
		NI, NJ = (N*p if periodic_x else N*p + 1), M*p + 1;
		n, m, i, j = np.meshgrid(np.arange(N), np.arange(M), np.arange(nx), np.arange(nx), indexing = 'ij');
		gmap = np.zeros((N*M, nx*nx), dtype = int);
		gmap[n + N*m, i + nx*j] = (n*p + i) % NI + NI*(m*p + j);
		mult = np.bincount(gmap.ravel(), minlength = NI*NJ);
		return gmap, mult, NI, NJ;

	def _elemToGlobal(self, F_elem, average = True):
		# F_elem: (nN, K) element-local nodal values -> (nG,) global nodal values
		# (averaged over the copies of shared nodes, or summed for dual quantities).
		s = np.bincount(self._gmap.ravel(), weights = F_elem.T.ravel(), minlength = self._mult.shape[0]);
		return s/self._mult if average else s;

	def _blendingParams(self, gx_ref, gy_ref):
		# Transfinite blending parameters r (along xi) and s (along eta) at every
		# global node: normalised chord length along the grid lines of the
		# *reference* mesh. A remesh therefore reproduces the reference node
		# grading (e.g. the geometric radial grading of an O-grid); for an
		# affine reference mesh this is just the reference coordinate.
		Gx, Gy = gx_ref.reshape(self._NJ, self._NI), gy_ref.reshape(self._NJ, self._NI);
		def cumulative(axis):
			ds = np.hypot(np.diff(Gx, axis = axis), np.diff(Gy, axis = axis));
			c = np.concatenate((np.zeros_like(np.take(ds, [0], axis = axis)), np.cumsum(ds, axis = axis)), axis = axis);
			return c/np.take(c, [-1], axis = axis);
		s = cumulative(0);
		r = None if self._periodic_x else cumulative(1);
		return r, s;

	def _sides(self):
		# Global node indices of the boundary sides, and whether each is a closed curve.
		G = np.arange(self._NI*self._NJ).reshape(self._NJ, self._NI);
		if self._periodic_x:
			return [(G[0, :], True), (G[-1, :], True)];
		return [(G[0, :], False), (G[-1, :], False), (G[:, 0], False), (G[:, -1], False)];

	def _sideArclength(self, msh: mesh3dspaceTimeTransfinite, gx, gy, side, closed, n_samples = 64):
		# Sampled arclength along one boundary side, using the degree-p polynomial
		# curve of each boundary element edge. The GLL nodes are among the samples,
		# so the normalised arclength of each node is exact within the table.
		p, nodes = msh.p_xy, msh.xi;
		n_el = (side.shape[0] if closed else side.shape[0] - 1)//p;
		idx = (np.arange(n_el)[:, None]*p + np.arange(p + 1)[None, :]) % side.shape[0];
		X, Y = gx[side][idx], gy[side][idx];					# (n_el, p+1)
		t = np.unique(np.concatenate((np.linspace(-1., 1., n_samples), nodes)));
		Ls, _ = self._lagrange1D(nodes, t);
		xs, ys = X@Ls, Y@Ls;
		ds = np.hypot(np.diff(xs, axis = 1), np.diff(ys, axis = 1));
		arc = np.concatenate(([0.], np.cumsum(ds.ravel())));
		arc /= arc[-1];
		node_pos = np.searchsorted(t, nodes);			# sample index of the GLL nodes in each element
		node_frac = arc[(np.arange(n_el)[:, None]*(t.shape[0] - 1) + node_pos[None, :-1]).ravel()];
		if not closed: node_frac = np.append(node_frac, 1.0);
		return (X, Y, t, arc), n_el, node_frac;

	def _redistributeBoundary(self, msh: mesh3dspaceTimeTransfinite, gx, gy, slide = None):
		'''
		Slide the nodes of each side of the boundary along the (degree p, per
		element) boundary curve they currently define, so that their normalised
		arclength matches that of the reference mesh. The curve geometry is kept
		(new nodes are evaluated on the old polynomial curve); corners are fixed,
		and on closed sides (periodic xi) the first node is kept as the anchor.
		Without this, Lagrangian drift of nodes along slip walls is copied into
		the interior by the transfinite interpolation. Note: this relabels
		boundary points tangentially, which is consistent as long as any
		prescribed boundary motion is uniform along each side.
		slide: optional list of bools, one per side in the order of _sides()
		(bottom, top, left, right); sides with False keep their nodes (e.g.
		sides glued to a solid in a multi-block setting).
		'''
		nodes = msh.xi;
		gx_b, gy_b = gx.copy(), gy.copy();
		sides = self._sides();
		if slide is None: slide = [True]*len(sides);
		for (side, closed), target, on in zip(sides, self._side_targets, slide):
			if not on: continue;
			(X, Y, t, arc), n_el, _ = self._sideArclength(msh, gx, gy, side, closed);
			nt = t.shape[0];
			pos = np.interp(target[1:] if closed else target[1:-1], arc, np.arange(arc.shape[0]));	# fractional sample index
			seg = np.minimum((pos//(nt - 1)).astype(int), n_el - 1);
			loc = pos - seg*(nt - 1);
			i0 = np.minimum(np.floor(loc).astype(int), nt - 2);
			tq = t[i0] + (loc - i0)*(t[i0 + 1] - t[i0]);
			Lq, _ = self._lagrange1D(nodes, tq);
			moved = side[1:] if closed else side[1:-1];
			gx_b[moved] = np.einsum('qi, iq -> q', X[seg], Lq);
			gy_b[moved] = np.einsum('qi, iq -> q', Y[seg], Lq);
		return gx_b, gy_b;

	def _coonsPatch(self, msh: mesh3dspaceTimeTransfinite, g):
		# Transfinite interpolation of the boundary nodes of the global nodal
		# grid g (nG,) into its interior, with the reference blending parameters
		# (_blendingParams). Non-periodic: Coons patch of the four sides;
		# periodic xi (O-grid): blend between the inner (eta = -1) and outer
		# (eta = 1) closed curves. Boundary nodes are returned unchanged.
		r, s = self._r_blend, self._s_blend;
		G = g.reshape(self._NJ, self._NI);
		Bt, Tp = G[0, :][None, :], G[-1, :][None, :];
		if self._periodic_x:
			return ((1 - s)*Bt + s*Tp).ravel();
		Lf, Rt = G[:, 0][:, None], G[:, -1][:, None];
		Gn = (1 - s)*Bt + s*Tp + (1 - r)*Lf + r*Rt \
			- ((1 - r)*(1 - s)*G[0, 0] + r*(1 - s)*G[0, -1] + (1 - r)*s*G[-1, 0] + r*s*G[-1, -1]);
		return Gn.ravel();

	def _lagrange1D(self, nodes, s):
		bf = self._basisFunction;
		L = bf.evalBasis(0, nodes, s);
		dL = np.stack([bf.ddx_lagrangeBasis(i, nodes, s) for i in range(nodes.shape[0])]);
		return L, dL;

	def _evalNodal(self, F_elem, elem, xi, eta, nodes):
		# Evaluate element-local nodal fields F_elem (nN, K) at points (elem, xi, eta).
		nx = nodes.shape[0];
		Lx, _ = self._lagrange1D(nodes, xi);
		Ly, _ = self._lagrange1D(nodes, eta);
		Fe = F_elem[:, elem].T.reshape(-1, nx, nx);	# [q, j, i]
		return np.einsum('qji, iq, jq -> q', Fe, Lx, Ly);

	def _newtonInverseMap(self, XE, YE, elem, px, py, nodes, n_iter = 30):
		# Solve phi^e(xi, eta) = (px, py) for the given candidate elements.
		nx = nodes.shape[0];
		Xe, Ye = XE[:, elem].T.reshape(-1, nx, nx), YE[:, elem].T.reshape(-1, nx, nx);
		xi, eta = np.zeros(px.shape[0]), np.zeros(px.shape[0]);
		for _ in range(n_iter):
			Lx, dLx = self._lagrange1D(nodes, xi);
			Ly, dLy = self._lagrange1D(nodes, eta);
			x = np.einsum('qji, iq, jq -> q', Xe, Lx, Ly);
			y = np.einsum('qji, iq, jq -> q', Ye, Lx, Ly);
			x_xi, x_eta = np.einsum('qji, iq, jq -> q', Xe, dLx, Ly), np.einsum('qji, iq, jq -> q', Xe, Lx, dLy);
			y_xi, y_eta = np.einsum('qji, iq, jq -> q', Ye, dLx, Ly), np.einsum('qji, iq, jq -> q', Ye, Lx, dLy);
			rx, ry = x - px, y - py;
			det = x_xi*y_eta - x_eta*y_xi;
			det = np.where(np.abs(det) < 1e-300, 1e-300, det);
			xi = np.clip(xi - (y_eta*rx - x_eta*ry)/det, -2., 2.);
			eta = np.clip(eta - (-y_xi*rx + x_xi*ry)/det, -2., 2.);
		Lx, _ = self._lagrange1D(nodes, xi);
		Ly, _ = self._lagrange1D(nodes, eta);
		res = np.hypot(np.einsum('qji, iq, jq -> q', Xe, Lx, Ly) - px, np.einsum('qji, iq, jq -> q', Ye, Lx, Ly) - py);
		return xi, eta, res;

	def _locatePoints(self, XE, YE, px, py, nodes, tol = 1e-10, n_cand = 12, outside_tol = 1e-8, brute_force = True, return_score = False, allow_unlocated = False):
		# Point location of (px, py) in the (old) mesh with element-local nodal
		# coordinates XE, YE (nN, K): returns element index and (xi, eta), and
		# the number of points that lie outside the mesh by more than
		# outside_tol in reference coordinates. Such points (e.g. on a curved
		# boundary that the new and old boundary polynomials represent slightly
		# differently) get the closest element, i.e. the candidate whose
		# converged (xi, eta) is least outside [-1, 1]^2, clipped onto it. Note
		# that Newton converges (residual ~ 0) in *any* nearby element by
		# extrapolation, so the residual alone cannot rank the candidates.
		# Multi-block use (points that may lie in another block's mesh):
		# brute_force = False skips the all-element fallback, return_score
		# additionally returns the per-point outside distance (inf: no element
		# converged), allow_unlocated returns such points instead of raising.
		from scipy.spatial import cKDTree
		nN, K = XE.shape;
		scale = max(np.ptp(XE), np.ptp(YE));
		tree = cKDTree(np.column_stack((XE.T.ravel(), YE.T.ravel())));
		node_elem = np.repeat(np.arange(K), nN);
		_, nn = tree.query(np.column_stack((px, py)), k = min(n_cand, K*nN));
		cand = node_elem[nn];
		Q = px.shape[0];
		elem, XI, ETA = np.full(Q, -1), np.zeros(Q), np.zeros(Q);
		best = np.full(Q, np.inf);		# how far outside the element the best candidate is
		def try_elems(idx, e):
			xi, eta, res = self._newtonInverseMap(XE, YE, e, px[idx], py[idx], nodes);
			outside = np.maximum(np.maximum(np.abs(xi), np.abs(eta)) - 1., 0.);
			score = np.where(res < tol*scale, outside, np.inf);		# unconverged candidates never win
			better = score < best[idx];
			XI[idx[better]], ETA[idx[better]], elem[idx[better]], best[idx[better]] = np.clip(xi[better], -1, 1), np.clip(eta[better], -1, 1), e[better], score[better];
		for c in range(cand.shape[1]):
			idx = np.where(best > outside_tol)[0];
			if idx.size == 0: break;
			try_elems(idx, cand[idx, c]);
		idx = np.where(best > outside_tol)[0];
		for e in range(K if brute_force else 0):		# brute-force fallback for whatever is left
			if idx.size == 0: break;
			try_elems(idx, np.full(idx.size, e));
			idx = np.where(best > outside_tol)[0];
		if np.isinf(best).any() and not allow_unlocated:
			raise RuntimeError('remeshing: %i points could not be located in the old configuration'%np.isinf(best).sum());
		self._last_locate_outside = best[idx] if idx.size else np.zeros(0);
		if return_score: return elem, XI, ETA, idx.size, best;
		return elem, XI, ETA, idx.size;

	def remeshState(self, msh: mesh3dspaceTimeTransfinite, sem: SEM3DspaceTime, E10xy, psi0, psi_u, psi_v, rho0, rho_mat, phi_x_end, phi_y_end, pi_x_sh, pi_y_sh, pst_x_sh, pst_y_sh, Xo, Yo, redistribute_boundary = True, momentum_transfer = 'split', boundary_nodes = None, material_fields = (), restore_mass = True, rigid_correction = 'total'):
		'''
		Relabel the state at the end of a slab onto a Coons-patch remesh of the
		current configuration. All arrays are element-local nodal (nN, K) at a
		single time level: positions phi_*_end, momentum shares pi_*_sh (the
		end momenta of the slab, dual volume forms; only their sum over the
		copies of a node is meaningful), the space-time momentum of the slab's
		last time interval pst_*_sh and the label map Xo, Yo. rho0 / rho_mat
		are the reference / material rest density at the hiDOP points. Returns
		the new (phi, pi, X_orig, rho0, rho_mat) and diagnostics.

		Momentum. A dual quantity cannot be transferred consistently between
		non-matching meshes on its own: the conservative transfer
		pi_new_g = sum_h psi_g^new(y_h) pi_old_h (transpose of interpolation)
		has nodal errors of O(node shift / h) (~25% at a shift of 0.3 h on the
		RT test). The consistent route goes through a primal field, v = M^-1 pi,
		followed by an L2 projection. The end momentum is, however, the discrete
		Legendre transform of the slab,
		    -pi_end = pst_last + f,
		where pst_last = M u is the mass-weighted velocity of the last time
		interval and f is the impulse of the forces acting at the end time
		level (pressure, gravity and, at constrained boundary nodes, the
		constraint reactions). M^-1 pi_end would smear f into spurious
		velocities, so only pst_last is projected and f is carried over node
		by node (boundary nodes keep their global index). A rigid-motion
		correction then restores linear and angular momentum exactly.

		boundary_nodes: optional (gx_b, gy_b), global nodal positions whose
		boundary entries define the new boundary (interior entries are
		ignored). Used by the multi-block solver, which redistributes shared
		interface sides consistently across blocks; overrides
		redistribute_boundary.

		rigid_correction: 'total' corrects the totals of the full end momentum
		P (exact linear and angular momentum of P). 'transferred' corrects
		only the part that is actually projected: the impulses f carried node
		by node ('split': all of f, 'hybrid': the boundary part) are excluded
		from the angular momentum balance. When boundary nodes slide along a
		wall, the moment of the wall reaction impulse they carry changes by
		sum(shift x f), which 'total' would turn into a spurious rigid rotation
		of the whole block. Linear momentum is exact in both cases; with
		walls angular momentum is not a conserved quantity anyway, and at
		free (natural) boundaries f_b = 0, so both options coincide there.

		material_fields: optional further label-attached fields at the hiDOP
		points (same layout as rho_mat), remapped like rho_mat; returned in
		info['material_fields']. Prefer this over evaluating a material
		function at the nodal label map Xo, Yo: the label map is only a
		degree-p nodal interpolant, e.g. a hydrostatic reference pressure
		rho g (h - Yo) then carries its interpolation error times rho g, which
		in a weakly compressible fluid is radiated as pressure waves.
		'''
		nodes = msh.xi;
		nx, K = msh.p_xy + 1, msh.N*msh.M;
		nG = self._mult.shape[0];
		gmap = self._gmap;
		rng = lambda a: np.tile(a, (msh.p_t + 1, 1));	# spatial nodal -> space-time nodal (constant in time)

		# ---- (1) new configuration: Coons patch of the current boundary -------
		gx_old, gy_old = self._elemToGlobal(phi_x_end), self._elemToGlobal(phi_y_end);
		if boundary_nodes is not None: gx_b, gy_b = boundary_nodes;
		else: gx_b, gy_b = self._redistributeBoundary(msh, gx_old, gy_old) if redistribute_boundary else (gx_old, gy_old);
		gx_new, gy_new = self._coonsPatch(msh, gx_b), self._coonsPatch(msh, gy_b);
		phi_x_new, phi_y_new = gx_new[gmap].T, gy_new[gmap].T;
		boundary = np.zeros(nG, dtype = bool);
		for side, _ in self._sides(): boundary[side] = True;

		# ---- (2) label map X_orig at the new nodes (values only) --------------
		gXo, gYo = self._elemToGlobal(Xo), self._elemToGlobal(Yo);
		scale = max(np.ptp(gx_old), np.ptp(gy_old));
		moved = np.hypot(gx_new - gx_old, gy_new - gy_old) > 1e-13*scale;
		inner = np.where(~boundary | moved)[0];		# boundary nodes that did not move keep their labels
		e, xi, eta, n_fail_nodes = self._locatePoints(phi_x_end, phi_y_end, gx_new[inner], gy_new[inner], nodes);
		gXo[inner], gYo[inner] = self._evalNodal(Xo, e, xi, eta, nodes), self._evalNodal(Yo, e, xi, eta, nodes);
		Xo_new, Yo_new = gXo[gmap].T, gYo[gmap].T;

		# ---- (3) locate the new quadrature points in the old configuration ----
		Lq = self._basisFunction.evalBasis(0, nodes, msh.xi_hiDOP);			# (nx, q)
		Bsp = np.einsum('ia, jb -> jiab', Lq, Lq).reshape(nx*nx, Lq.shape[1], Lq.shape[1]);	# local id i + nx*j
		W = msh.wx_hiDOP[None, :, None]*msh.wy_hiDOP[None, None, :]*msh.detJ_hiDOP[..., 0];
		xq = np.einsum('Kji, ia, jb -> Kab', phi_x_new.T.reshape(K, nx, nx), Lq, Lq);
		yq = np.einsum('Kji, ia, jb -> Kab', phi_y_new.T.reshape(K, nx, nx), Lq, Lq);
		e, xi, eta, n_fail_quad = self._locatePoints(phi_x_end, phi_y_end, xq.ravel(), yq.ravel(), nodes);
		max_outside_quad = self._last_locate_outside.max() if self._last_locate_outside.size else 0.;

		# ---- (4) density remap: rho0_new = rho_current(phi_new) det J_new -----
		# The current density rho0/det(dphi/dX) is evaluated inside the old
		# element: rho0 (and rho_mat) by interpolation through their hiDOP
		# values, clipped to the old element's range (bounds preserving, keeps
		# rho > 0 next to sharp interfaces), det(dphi/dX) exactly from the old
		# element map and the reference map (both from nodal coordinates).
		nodes_q = msh.xi_hiDOP;
		Lqx, _ = self._lagrange1D(nodes_q, xi);
		Lqy, _ = self._lagrange1D(nodes_q, eta);
		def interpQuad(F):		# F: (K, q, q) values at the hiDOP points
			v = np.einsum('Qab, aQ, bQ -> Q', F[e], Lqx, Lqy);
			return np.clip(v, F.reshape(K, -1).min(axis = 1)[e], F.reshape(K, -1).max(axis = 1)[e]);
		def jacobianAt(XN, YN):	# det of the element map with nodal coords XN, YN (nN, K) at (e, xi, eta)
			Lx, dLx = self._lagrange1D(nodes, xi);
			Ly, dLy = self._lagrange1D(nodes, eta);
			Xe, Ye = XN[:, e].T.reshape(-1, nx, nx), YN[:, e].T.reshape(-1, nx, nx);
			f = lambda F, A, B: np.einsum('qji, iq, jq -> q', F, A, B);
			return f(Xe, dLx, Ly)*f(Ye, Lx, dLy) - f(Xe, Lx, dLy)*f(Ye, dLx, Ly);
		# The solver's density is rho0/det(dphi/dX) with det(dphi/dX) =
		# det(dphi/dxi)/detJ_ref, detJ_ref being the Jacobian of the *analytic*
		# reference map (msh.detJ_hiDOP), not of its polynomial interpolant.
		# The mass per unit element area rho0*detJ_ref is therefore what is
		# interpolated; using the interpolant's Jacobian instead is exact only
		# for affine reference maps and gives O(1%) density jumps on graded
		# curved meshes (O-grid).
		rho_cur = interpQuad(rho0[..., 0]*msh.detJ_hiDOP[..., 0])/jacobianAt(phi_x_end, phi_y_end);
		J_new = self.detJacobianCalc(E10xy, rng(phi_x_new), rng(phi_y_new), sem, psi_u, psi_v);
		rho0_new = rho_cur.reshape(K, Lq.shape[1], Lq.shape[1])[..., None]*J_new;
		remapMaterial = lambda F: np.broadcast_to(interpQuad(F[..., 0]).reshape(K, Lq.shape[1], Lq.shape[1])[..., None], F.shape).copy();
		rho_mat_new = remapMaterial(rho_mat);
		material_new = [remapMaterial(F) for F in material_fields];
		mass = lambda rho: np.sum(rho[..., 0]*W);
		mass_remap_error = mass(rho0_new)/mass(rho0) - 1.;
		if restore_mass: rho0_new *= mass(rho0)/mass(rho0_new);		# restore the total mass exactly

		# ---- (5) old velocity field --------------------------------------------
		def globalMass(rho):
			Mk = np.einsum('iab, jab, Kab -> Kij', Bsp, Bsp, rho[..., 0]*W, optimize = True);
			rows = np.repeat(gmap[:, :, None], nx*nx, axis = 2).ravel();
			cols = np.repeat(gmap[:, None, :], nx*nx, axis = 1).ravel();
			return sp.csr_matrix((Mk.ravel(), (rows, cols)), shape = (nG, nG));
		M_old, M_new = globalMass(rho0), globalMass(rho0_new);
		Px_old, Py_old = self._elemToGlobal(pi_x_sh, average = False), self._elemToGlobal(pi_y_sh, average = False);
		Sx_old, Sy_old = self._elemToGlobal(pst_x_sh, average = False), self._elemToGlobal(pst_y_sh, average = False);
		fx, fy = -Px_old - Sx_old, -Py_old - Sy_old;		# end-level force impulse (boundary-concentrated)
		Minv_old = la.factorized(M_old.tocsc());

		# ---- (6) L2 projection onto the new mesh --------------------------------
		# project(g): the dual vector g (moments against the old basis) is turned
		# into its Riesz representative w = M_old^-1 g, evaluated at the located
		# new quadrature points and tested against the new basis with the new
		# mass weight: returns int rho (w o chi) psi_new.
		wq = rho0_new[..., 0]*W;
		def project(g):
			w = Minv_old(g);
			wq_ = self._evalNodal(w[gmap].T, e, xi, eta, nodes).reshape(xq.shape);
			return np.bincount(gmap.ravel(), weights = np.einsum('iab, Kab -> Ki', Bsp, wq*wq_).ravel(), minlength = nG);
		# 'split' : project only the velocity part S = M v, carry f node by node,
		#           P_new = -project(S) - f
		# 'direct': project the full end momentum, P_new = project(P)
		# 'hybrid': project everything except the impulse on the domain-boundary
		#           nodes (wall reactions, boundary tractions: a surface functional),
		#           which stays on its node, P_new = project(P + f_bnd) - f_bnd.
		#           On boundary nodes P + f_bnd = -S. Inter-element nodes carry no
		#           reaction in the assembled P (the continuity multipliers cancel),
		#           so they are projected with the interior.
		Px_split, Py_split = -project(Sx_old) - fx, -project(Sy_old) - fy;
		Px_direct, Py_direct = project(Px_old), project(Py_old);
		if momentum_transfer == 'split': Px_new, Py_new = Px_split, Py_split;
		elif momentum_transfer == 'direct': Px_new, Py_new = Px_direct, Py_direct;
		elif momentum_transfer == 'hybrid':
			fx_b, fy_b = np.where(boundary, fx, 0.), np.where(boundary, fy, 0.);
			Px_new, Py_new = project(Px_old + fx_b) - fx_b, project(Py_old + fy_b) - fy_b;
		else: raise ValueError(f"momentum_transfer must be 'split', 'direct' or 'hybrid', got {momentum_transfer!r}");
		scaleP = max(np.abs(Px_split).max(), np.abs(Py_split).max());
		bnd = boundary;
		direct_vs_split = (max(np.abs(Px_direct - Px_split)[~bnd].max(), np.abs(Py_direct - Py_split)[~bnd].max())/scaleP,
						   max(np.abs(Px_direct - Px_split)[bnd].max(), np.abs(Py_direct - Py_split)[bnd].max())/scaleP);
		Px_new, Py_new = Px_new.copy(), Py_new.copy();

		# ---- (7) rigid-motion correction: exact linear + angular momentum ------
		# Add the (consistently projected) momentum of a rigid velocity field
		# U + omega e_z x (x - x_c), with (U, omega) chosen so that the totals
		# sum(pi) and sum(x pi_y - y pi_x) match the pre-remesh values exactly.
		def totals(Px, Py, gx, gy): return np.array([Px.sum(), Py.sum(), (gx*Py - gy*Px).sum()]);
		momentum_old = totals(Px_old, Py_old, gx_old, gy_old);
		momentum_projected = totals(Px_new, Py_new, gx_new, gy_new);
		if rigid_correction == 'transferred' and momentum_transfer != 'direct':
			fcx, fcy = (fx, fy) if momentum_transfer == 'split' else (fx_b, fy_b);		# impulses carried node by node
			target, current = totals(Px_old + fcx, Py_old + fcy, gx_old, gy_old), totals(Px_new + fcx, Py_new + fcy, gx_new, gy_new);
		elif rigid_correction in ('total', 'transferred'):
			target, current = momentum_old, momentum_projected;
		else: raise ValueError(f"rigid_correction must be 'total' or 'transferred', got {rigid_correction!r}");
		xc, yc = gx_new.mean(), gy_new.mean();
		basis = [(np.ones(nG), np.zeros(nG)), (np.zeros(nG), np.ones(nG)), (-(gy_new - yc), gx_new - xc)];
		dP = [(M_new@bx, M_new@by) for bx, by in basis];
		A = np.column_stack([totals(dPx, dPy, gx_new, gy_new) for dPx, dPy in dP]);
		coef = np.linalg.solve(A, target - current);
		for c, (dPx, dPy) in zip(coef, dP):
			Px_new += c*dPx;
			Py_new += c*dPy;
		momentum_new = totals(Px_new, Py_new, gx_new, gy_new);

		# split the global nodal momentum equally over the copies of each node
		# (the slab solution only depends on the sum; the split is absorbed by
		# the inter-element multipliers)
		pi_x_new, pi_y_new = (Px_new/self._mult)[gmap].T, (Py_new/self._mult)[gmap].T;

		info = {'max_node_shift': np.max(np.hypot(gx_new - gx_old, gy_new - gy_old)),
				'mass_old': mass(rho0), 'mass_new': mass(rho0_new), 'mass_remap_error': mass_remap_error,
				'rho_current_range': (rho_cur.min(), rho_cur.max()),
				'momentum_old': momentum_old, 'momentum_projected': momentum_projected, 'momentum_new': momentum_new,
				'rigid_correction': coef, 'n_locate_failures': n_fail_nodes + n_fail_quad, 'max_locate_outside': max_outside_quad,
				'min_detJ_new': J_new.min(),
				'momentum_transfer': momentum_transfer, 'direct_vs_split_interior_boundary': direct_vs_split, 'material_fields': material_new,
				# remeshed configuration and current density, for post-processing
				# (the solution history only stores end-of-slab states)
				'phi_x_new': phi_x_new, 'phi_y_new': phi_y_new, 'rho_new': (rho0_new/J_new)[..., 0]};
		return phi_x_new, phi_y_new, pi_x_new, pi_y_new, Xo_new, Yo_new, rho0_new, rho_mat_new, info;
