
# # Domain
# X0 = [0., 1.];
# X1 = [0., 2.];
# T = 0.001;
# # Number of elements
# N = 4;
# M = 8;
# Ndt = 500;
# # Polynomial degree
# p_xy = 3;
# p_t = 1;
# k = 4;

# # Ratio of Specific Heats
# gamma = 1.4;
# # Constant ambient Pressure
# P_ambient = 10.0;
# # Reference Pressure (A/rho from FGB paper)
# P_ref = 10.0;
# # Gravity
# g = 4.;

# # Settings


# # Transfinite mapping parameters
# mapping_parms = (0.,);

# def Phi(xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
# 	q = T*(1 + tau)/2;
# 	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 	x = r + 0.5*c*np.sin(2*np.pi*r)*np.sin(2*np.pi*s);
# 	y = s - 0.5*c*np.sin(2*np.pi*r)*np.sin(2*np.pi*s);
# 	t = q;
# 	return x, y, t;

# def dPhi(xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
# 	q = T*(1 + tau)/2;
# 	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 	dx_xi = ((X0[1] - X0[0])/Kx)/2*(1 + 0.5*c*2*np.pi*np.cos(2*np.pi*r)*np.sin(2*np.pi*s));
# 	dx_eta = ((X1[1] - X1[0])/Ky)/2*(0.5*c*2*np.pi*np.sin(2*np.pi*r)*np.cos(2*np.pi*s));
# 	dy_xi = ((X0[1] - X0[0])/Kx)/2*(-0.5*c*2*np.pi*np.cos(2*np.pi*r)*np.sin(2*np.pi*s));
# 	dy_eta = ((X1[1] - X1[0])/Ky)/2*(1 - 0.5*c*2*np.pi*np.sin(2*np.pi*r)*np.cos(2*np.pi*s));
# 	dt_tau = T/2*(q**0);
# 	return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

# msh = mesh3dspaceTimeTransfinite(X0, X1, T, N, M, p_xy, p_t, Phi, dPhi, mapping_parms, p_hiDOP);
# sem = SEM3DspaceTime(msh);
# msh.transfiniteMesh();
# msh.plotMesh();
# # plt.show();

# # Local index slices for the different types of DoFs
# idx_pi_x_st = slice(0, msh.p_t*msh.nNodes_per_elem);
# idx_pi_y_st = slice(idx_pi_x_st.stop, idx_pi_x_st.stop + msh.p_t*msh.nNodes_per_elem);
# idx_phi_x = slice(idx_pi_y_st.stop, idx_pi_y_st.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
# idx_phi_y = slice(idx_phi_x.stop, idx_phi_x.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
# idx_pi_x = slice(idx_phi_y.stop, idx_phi_y.stop + msh.nNodes_per_elem);
# idx_pi_y = slice(idx_pi_x.stop, idx_pi_x.stop + msh.nNodes_per_elem);
# size_local_sys = idx_pi_y.stop;

# # Mimetic operators
# E10xy = sem.E10_xy();
# E10_t = sem.E10_t();
# tEgamma0_loc_t = sem.tEgamma0_loc_t();
# Egamma0_loc_t = sem.Egamma0_loc();
# Egamma0_x = sem.Egamma0(glb_idx_offset = idx_phi_x.start, glb_idx_offset_elem = size_local_sys, BC_L = 'essential', BC_R = 'essential');
# Egamma0_y = sem.Egamma0(glb_idx_offset = idx_phi_y.start, glb_idx_offset_elem = size_local_sys, BC_T = 'essential', BC_B = 'essential');
# idx_gammas = Egamma0_x.shape[0] + Egamma0_y.shape[0];
# psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
# psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

# phi_x0, phi_y0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1)), np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
# pi_x0, pi_y0 = np.zeros((msh.nNodes_per_elem, msh.N*msh.M)), np.zeros((msh.nNodes_per_elem, msh.N*msh.M));
# # R = (np.sqrt((msh.x[:, :, :, 0].T.flatten() - 0.5)**2 + (msh.y[:, :, :, 0].T.flatten() - 0.5)**2));
# # R = np.where(R == 0, 1, R)
# # pi_x0, pi_y0 = 0.01*M1_t@((msh.y[:, :, :, 0].T.flatten() - 0.5)), 0.01*M1_t@(-(msh.x[:, :, :, 0].T.flatten() - 0.5));
# # omega_e = 1; #320*0.960262044;
# # r0 = 0.1;
# # x1, y1 = 0.0, 0.1;
# # x2, y2 = 0.0, -0.1;
# # pi_x0 = np.einsum('Kil, lK -> iK', M1_t, (-0.5*omega_e*(phi_y0[:msh.nNodes_per_elem, :] - y1)*np.exp((-((phi_x0[:msh.nNodes_per_elem, :] - x1)**2 + (phi_y0[:msh.nNodes_per_elem, :] - y1)**2)/r0**2)))); # + 0.5*omega_e*(pi_y0[:msh.nNodes_per_elem, :] - y2)*np.exp((-((pi_x0[:msh.nNodes_per_elem, :] - x2)**2 + (pi_y0[:msh.nNodes_per_elem, :] - y2)**2)/r0**2)));
# # pi_y0 = np.einsum('Kil, lK -> iK', M1_t, ( 0.5*omega_e*(phi_x0[:msh.nNodes_per_elem, :] - x1)*np.exp((-((phi_x0[:msh.nNodes_per_elem, :] - x1)**2 + (phi_y0[:msh.nNodes_per_elem, :] - y1)**2)/r0**2))));  #-0.5*omega_e*(pi_x0[:msh.nNodes_per_elem, :] - x2)*np.exp((-((pi_x0[:msh.nNodes_per_elem, :] - x2)**2 + (pi_y0[:msh.nNodes_per_elem, :] - y2)**2)/r0**2))));

# D_phi_x0 = E10xy@phi_x0;
# D_phi_y0 = E10xy@phi_y0;

# phi_x0_r = sem.reconstruct(phi_x0, psi0);
# phi_y0_r = sem.reconstruct(phi_y0, psi0);
# Dx_phi_x0_r = sem.reconstruct(D_phi_x0, psi_u);
# Dy_phi_x0_r = sem.reconstruct(D_phi_x0, psi_v);
# Dx_phi_y0_r = sem.reconstruct(D_phi_y0, psi_u);
# Dy_phi_y0_r = sem.reconstruct(D_phi_y0, psi_v);

# det_J0 = Dx_phi_x0_r*Dy_phi_y0_r - Dx_phi_y0_r*Dy_phi_x0_r;
# rho_h, rho_l = 5.0, 1.0;
# lambda_rho = X0[1];
# delta = 0.01*lambda_rho;
# a = 0.2*lambda_rho;

# rho = ((rho_h + rho_l)/2. + (rho_h - rho_l)/2.*np.tanh(1/delta*(phi_y0_r - 2*X1[1]/3 - a*np.cos(2*np.pi/lambda_rho*phi_x0_r))));

# M1_t = sem.massMatrix(1, weight = rho, hiDOP = True);
# M1inv_t = sem.massMatrix(1, weight = rho, inv = True, hiDOP = True);
# gravity_force_x = rho*0.;
# gravity_force_y = rho*g;
# gravity_source_x = sem.l2innerProduct(psi0, gravity_force_x[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);
# gravity_source_y = sem.l2innerProduct(psi0, gravity_force_y[:, np.newaxis, :, :, :], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], local = False);

# pressure_hodge_optimal_path = np.einsum_path('Kixyt, Kjxyt, Kxyt, x, y, t -> Kij', psi_u, psi_v, det_J0, msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, optimize = 'optimal')[0]

# phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
# phi_x[:, :, 0] = phi_x0;
# phi_y[:, :, 0] = phi_y0;
# pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
# pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0;
# pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0;
# u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
# pressure_r = np.zeros((Ndt + 1, *det_J0.shape));
# pressure_r[0, ...] = P_ref*(1/det_J0)**gamma;
# rho_r = np.zeros((Ndt + 1, *det_J0.shape));
# rho_r[0, ...] = rho/det_J0;
# SOLN = np.zeros((size_local_sys)*msh.N*msh.M + idx_gammas);

# zeros_vec_pi_xy = np.zeros(2*msh.p_t*msh.nNodes_per_elem);

# def assembleGlobalSysF(M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, H_xy, H_yx, pi_x, pi_y, phi_x, phi_y, source_x, source_y):
# 	n_elems = msh.N*msh.M;
# 	local_sys = []*n_elems;
# 	local_rhs = np.zeros((n_elems, size_local_sys));

# 	for i in range(n_elems):
# 		DP_11 = E10xy.T@H_xy[i]@E10xy;
# 		DP_22 = E10xy.T@H_yx[i]@E10xy;

# 		DP_x = DP_11 - DP_22;
# 		DP_y = DP_22 - DP_11;

# 		local_sys_i = sp.bmat([[M1inv_t[i], None, -E10_t, None, None, None], \
# 								[None, M1inv_t[i], None, -E10_t, None, None], \
# 								[E10_t.T, None, None, DP_x, tEgamma0_loc_t, None], \
# 								[None, E10_t.T, DP_y, None, None, tEgamma0_loc_t], \
# 								[None, None, Egamma0_loc_t, None, None, None], \
# 								[None, None, None, Egamma0_loc_t, None, None]], format = 'csr');
# 		local_sys.append(local_sys_i);

# 		local_rhs[i, ...] = np.concatenate((zeros_vec_pi_xy, pi_x[:, i] + source_x[i, ...].flatten(), pi_y[:, i] + source_y[i, ...].flatten(), phi_x[:, i], phi_y[:, i]));
	
# 	global_sys = sp.block_diag(local_sys, format = 'csr');
# 	global_rhs = local_rhs.flatten();

# 	if Egamma0_x.shape[0] == 0:
# 		return global_sys, global_rhs;

# 	sys = sp.bmat([[global_sys, Egamma0_x.T, Egamma0_y.T], \
# 				   [Egamma0_x, None, None], \
# 				   [Egamma0_y, None, None]], format = 'csr');
	
# 	rhs = np.concatenate((global_rhs, np.zeros(Egamma0_x.shape[0] + Egamma0_y.shape[0])));

# 	return sys, rhs;

# for t_idx in range(Ndt):
# 	iteration = 0;
# 	resd = 1;
# 	while iteration < max_iter and resd > tol:
# 		iteration += 1;
# 		P_W = P_ref*(1/det_J0)**gamma - P_ambient;

# 		H_xy = sem.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);
# 		H_yx = sem.pressureHodge(psi_v, psi_u, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP, opt_path = pressure_hodge_optimal_path);

# 		sys, rhs = assembleGlobalSysF(M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, H_xy, H_yx, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx], gravity_source_x, gravity_source_y);

# 		SOLN += la.spsolve(sys, rhs - sys@SOLN);
		
# 		solution = SOLN[:-idx_gammas].reshape(-1, msh.N*msh.M, order = 'F');

# 		phi_x_new = solution[idx_phi_x, :];
# 		phi_y_new = solution[idx_phi_y, :];

# 		D_phi_x_new = E10xy@phi_x_new;
# 		D_phi_y_new = E10xy@phi_y_new;

# 		Dx_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_u);
# 		Dy_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_v);
# 		Dx_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_u);
# 		Dy_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_v);

# 		det_J_new = Dx_phi_x_new_r*Dy_phi_y_new_r - Dx_phi_y_new_r*Dy_phi_x_new_r;

# 		resd = np.linalg.norm(det_J_new - det_J0);
# 		det_J0 = det_J_new.copy();
# 		print(f't = {(t_idx + 1)*T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');

# 	pi_x[:msh.nNodes_per_elem, :, t_idx + 1] = solution[idx_pi_x, :].copy();
# 	pi_y[:msh.nNodes_per_elem, :, t_idx + 1] = solution[idx_pi_y, :].copy();
# 	u_x[:, :, t_idx + 1] = E10_t@phi_x_new;
# 	u_y[:, :, t_idx + 1] = E10_t@phi_y_new;
# 	phi_x[:, :, t_idx + 1] = phi_x_new.copy();
# 	phi_y[:, :, t_idx + 1] = phi_y_new.copy();
# 	pressure_r[t_idx + 1, ...] = (P_ref*((1/det_J_new)**gamma));
# 	rho_r[t_idx + 1, ...] = rho/det_J_new;

# print('\n');
