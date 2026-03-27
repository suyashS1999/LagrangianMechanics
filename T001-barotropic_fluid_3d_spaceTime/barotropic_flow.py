import numpy as np
from numeriX._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
from numeriX._3d_spaceTime.mimeticSEM import SEM3DspaceTime
import matplotlib.pyplot as plt
plt.style.use('/home/suyash/Uni/PhD/mimeticSEMvms/pltStyle.mplstyle')
import scipy.sparse as sp
import scipy.sparse.linalg as la

# Domain
X0 = [0., 1.];
X1 = [0., 1.];
T = 0.01;
# Number of elements
N = 4;
M = 4;
Ndt = 700;
# Polynomial degree
p_xy = 2;
p_t = 1;
p_hiDOP = p_xy + 6;

# Density (kg/m^3)
rho = 1.25;
# Ratio of Specific Heats
gamma = 1.4;
# Reference Pressure in Pa of air
P_ref = 1.;
# Pressure ratio (per) (external/internal)
per = 1.2;
# Pressure at the boundaries
P_env = per*P_ref;
A = P_ref/(rho**gamma);
# Settings
tol = 1e-6;
max_iter = 100;

# Transfinite mapping parameters
mapping_parms = (0.2,);

def Phi(xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	x = r + 0.5*c*np.cos(np.pi*r)*np.cos(2*np.pi*s);
	y = s - 0.5*c*np.sin(2*np.pi*r)
	t = q;
	return x, y, t;

def dPhi(xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	dx_xi = ((X0[1] - X0[0])/Kx)/2*(1 - 0.5*c*np.pi*np.sin(np.pi*r)*np.cos(2*np.pi*s));
	dx_eta = ((X1[1] - X1[0])/Ky)/2*(-0.5*c*2*np.pi*np.cos(np.pi*r)*np.sin(2*np.pi*s));
	dy_xi = ((X0[1] - X0[0])/Kx)/2*(-0.5*c*2*np.pi*np.cos(2*np.pi*r));
	dy_eta = ((X1[1] - X1[0])/Ky)/2*(1 - 0.0*c*2*np.pi*np.sin(2*np.pi*r)*np.cos(np.pi*s));
	dt_tau = T/2*(q**0);
	return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

msh = mesh3dspaceTimeTransfinite(X0, X1, T, N, M, p_xy, p_t, Phi, dPhi, mapping_parms, p_hiDOP);
sem = SEM3DspaceTime(msh);
msh.transfiniteMesh();
msh.plotMesh();
# plt.show();

# Local index slices for the different types of DoFs
idx_pi_x_st = slice(0, msh.p_t*msh.nNodes_per_elem);
idx_pi_y_st = slice(idx_pi_x_st.stop, idx_pi_x_st.stop + msh.p_t*msh.nNodes_per_elem);
idx_phi_x = slice(idx_pi_y_st.stop, idx_pi_y_st.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
idx_phi_y = slice(idx_phi_x.stop, idx_phi_x.stop + (msh.p_t + 1)*msh.nNodes_per_elem);
idx_pi_x = slice(idx_phi_y.stop, idx_phi_y.stop + msh.nNodes_per_elem);
idx_pi_y = slice(idx_pi_x.stop, idx_pi_x.stop + msh.nNodes_per_elem);
size_local_sys = idx_pi_y.stop;

# Mimetic operators
E10xy = sem.E10_xy();
E10_t = sem.E10_t();
tEgamma0_loc_t = sem.tEgamma0_loc_t();
Egamma0_loc_t, Egamma0_x = sem.Egamma0(glb_idx_offset = idx_phi_x.start, glb_idx_offset_elem = size_local_sys);
_, 			   Egamma0_y = sem.Egamma0(glb_idx_offset = idx_phi_y.start, glb_idx_offset_elem = size_local_sys);
idx_gammas = 2*Egamma0_x.shape[0];

M1_t = rho*sem.massMatrix(1, hiDOP = True);
M1inv_t = 1/rho*sem.massMatrix(1, inv = True, hiDOP = True);
psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

phi_x0, phi_y0 = np.tile(msh.x[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1)), np.tile(msh.y[:, :, :, 0].reshape(msh.N*msh.M, -1, order = 'F').T, (msh.p_t + 1, 1));
pi_x0, pi_y0 = np.zeros((msh.nNodes_per_elem, msh.N*msh.M)), np.zeros((msh.nNodes_per_elem, msh.N*msh.M));
# R = (np.sqrt((msh.x[:, :, :, 0].T.flatten() - 0.5)**2 + (msh.y[:, :, :, 0].T.flatten() - 0.5)**2));
# R = np.where(R == 0, 1, R)
# pi_x0, pi_y0 = 0.01*M1_t@((msh.y[:, :, :, 0].T.flatten() - 0.5)), 0.01*M1_t@(-(msh.x[:, :, :, 0].T.flatten() - 0.5));

D_phi_x_guess = E10xy@phi_x0;
D_phi_y_guess = E10xy@phi_y0;

Dx_phi_x_guess_r = sem.reconstruct(D_phi_x_guess, psi_u);
Dy_phi_x_guess_r = sem.reconstruct(D_phi_x_guess, psi_v);
Dx_phi_y_guess_r = sem.reconstruct(D_phi_y_guess, psi_u);
Dy_phi_y_guess_r = sem.reconstruct(D_phi_y_guess, psi_v);

det_J0 = np.ones_like(Dx_phi_x_guess_r); #*Dy_phi_y_guess_r - Dx_phi_y_guess_r*Dy_phi_x_guess_r;

phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
phi_x[:, :, 0] = phi_x0;
phi_y[:, :, 0] = phi_y0;
pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
pi_x[:msh.nNodes_per_elem, :, 0] = pi_x0;
pi_y[:msh.nNodes_per_elem, :, 0] = pi_y0;
u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes_per_elem, msh.N*msh.M, Ndt + 1));
pressure_r = np.zeros((Ndt + 1, *det_J0.shape));
pressure_r[0, ...] = P_ref*(1/det_J0)**gamma;

zeros_vec_pi_xy = np.zeros(2*msh.p_t*msh.nNodes_per_elem);

def assembleGlobalSysF(M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, H_xy, H_yx, pi_x, pi_y, phi_x, phi_y):
	n_elems = msh.N*msh.M;
	local_sys = [];
	local_rhs = np.zeros((n_elems, size_local_sys));

	for i in range(n_elems):
		DP_11 = E10xy.T@H_xy[i]@E10xy;
		DP_22 = E10xy.T@H_yx[i]@E10xy;

		DP_x = DP_11 - DP_22;
		DP_y = DP_22 - DP_11;

		local_sys_i = sp.bmat([[M1inv_t[i], None, -E10_t, None, None, None], \
								[None, M1inv_t[i], None, -E10_t, None, None], \
								[E10_t.T, None, None, DP_x, tEgamma0_loc_t, None], \
								[None, E10_t.T, DP_y, None, None, tEgamma0_loc_t], \
								[None, None, Egamma0_loc_t, None, None, None], \
								[None, None, None, Egamma0_loc_t, None, None]], format = 'csr');
		local_sys.append(local_sys_i);

		local_rhs[i, ...] = np.concatenate((zeros_vec_pi_xy, pi_x[:, i], pi_y[:, i], phi_x[:, i], phi_y[:, i]));
	
	global_sys = sp.block_diag(local_sys, format = 'csr');
	global_rhs = local_rhs.flatten();

	if Egamma0_x.shape[0] == 0:
		return global_sys, global_rhs;

	sys = sp.bmat([[global_sys, Egamma0_x.T, Egamma0_y.T], \
				   [Egamma0_x, None, None], \
				   [Egamma0_y, None, None]], format = 'csr');
	
	rhs = np.concatenate((global_rhs, np.zeros(Egamma0_x.shape[0] + Egamma0_y.shape[0])));

	return sys, rhs;

for t_idx in range(Ndt):
	iteration = 0;
	resd = 1;
	while iteration < max_iter and resd > tol:
		iteration += 1;
		print(f't = {(t_idx + 1)*T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');
		P_W = P_ref*(1/det_J0)**gamma - P_env;

		H_xy = sem.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);
		H_yx = sem.pressureHodge(psi_v, psi_u, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);

		sys, rhs = assembleGlobalSysF(M1inv_t, E10_t, E10xy, tEgamma0_loc_t, Egamma0_loc_t, Egamma0_x, Egamma0_y, H_xy, H_yx, pi_x[:, :, t_idx], pi_y[:, :, t_idx], phi_x[msh.p_t*msh.nNodes_per_elem:, :, t_idx], phi_y[msh.p_t*msh.nNodes_per_elem:, :, t_idx]);

		solution = la.spsolve(sys, rhs)[:-idx_gammas].reshape(-1, msh.N*msh.M, order = 'F');

		phi_x_new = solution[idx_phi_x, :];
		phi_y_new = solution[idx_phi_y, :];

		D_phi_x_new = E10xy@phi_x_new;
		D_phi_y_new = E10xy@phi_y_new;

		Dx_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_u);
		Dy_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_v);
		Dx_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_u);
		Dy_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_v);

		det_J_new = Dx_phi_x_new_r*Dy_phi_y_new_r - Dx_phi_y_new_r*Dy_phi_x_new_r;

		resd = np.linalg.norm(det_J_new - det_J0);
		det_J0 = det_J_new.copy();

	pi_x[:msh.nNodes_per_elem, :, t_idx + 1] = solution[idx_pi_x, :].copy();
	pi_y[:msh.nNodes_per_elem, :, t_idx + 1] = solution[idx_pi_y, :].copy();
	u_x[:, :, t_idx + 1] = E10_t@phi_x_new;
	u_y[:, :, t_idx + 1] = E10_t@phi_y_new;
	phi_x[:, :, t_idx + 1] = phi_x_new.copy();
	phi_y[:, :, t_idx + 1] = phi_y_new.copy();
	pressure_r[t_idx + 1, ...] = (P_ref*((1/det_J_new)**gamma));

print('\n');

phi_x_r = sem.reconstruct(phi_x, psi0);
phi_y_r = sem.reconstruct(phi_y, psi0);
u_x_r = sem.reconstruct(u_x, psi_t);
u_y_r = sem.reconstruct(u_y, psi_t);

# ============================================================================
# Animation of the Flowmap
# ============================================================================
from matplotlib.animation import FuncAnimation

fig = plt.figure();
ax = fig.add_subplot(111);

ax.set_xlim(X0[0] - 0.25, X0[1] + 0.25);
ax.set_ylim(X1[0] - 0.25, X1[1] + 0.25);
ax.set_aspect('equal');
ax.set_xlabel(r'$x$');
ax.set_ylabel(r'$y$');

# Time text
time_text_obj = fig.text(0.25, 0.02, '', ha = 'center', fontsize = 10);
# fig.tight_layout(rect=[0, 0.03, 1, 1])

def update_frame(frame):
	"""Update animation frame."""
	t_idx = frame

	# Get current and reference positions
	x_curr = phi_x_r[t_idx, :, :, :, -1];
	y_curr = phi_y_r[t_idx, :, :, :, -1];
	u_x_curr = u_x_r[t_idx, :, :, :, -1];
	u_y_curr = u_y_r[t_idx, :, :, :, -1];
	u_y_curr = u_y_r[t_idx, :, :, :, -1];
	pressure_r_curr = pressure_r[t_idx, :, :, :, -1];

	u_mag = np.sqrt(u_x_curr**2 + u_y_curr**2);
	# Clear axes for redraw
	ax.clear();

	# Plot 1: Current flowmap positions
	ax.contourf(msh.gridit(x_curr), msh.gridit(y_curr), msh.gridit(pressure_r_curr), cmap = 'inferno', level = 20, alpha = 0.8);
	ax.scatter(x_curr, y_curr, s = 15, c = u_mag, cmap = 'viridis', edgecolor = 'k', alpha = 1.0);
	ax.quiver(x_curr.flatten(), y_curr.flatten(), u_x_curr.flatten(), u_y_curr.flatten(), angles = 'xy', scale_units = 'xy', color = 'red');
	ax.set_xlim(X0[0] - 0.25, X0[1] + 0.25);
	ax.set_ylim(X1[0] - 0.25, X1[1] + 0.25);
	ax.set_aspect('equal');
	ax.set_xlabel(r'$x$');
	ax.set_ylabel(r'$y$');

	# Update time text
	current_time = t_idx*T;
	time_text_obj.set_text(r'$t = {:.2f} s$'.format(current_time));

	return fig,

# Create animation
print("Creating flowmap animation...")
anim = FuncAnimation(fig, update_frame, frames = Ndt, interval = 50, repeat = True);

# Save animation
# try:
#     anim.save('flowmap_animation.mp4', fps=20, dpi=100, writer='ffmpeg')
#     print("✓ Animation saved as 'flowmap_animation.mp4'")
# except Exception as e:
#     print(f"Warning: Could not save as MP4: {e}")
#     print("  Attempting to save as GIF instead...")
#     try:
#         anim.save('flowmap_animation.gif', fps=20, writer='pillow')
#         print("✓ Animation saved as 'flowmap_animation.gif'")
#     except Exception as e2:
#         print(f"Warning: Could not save animation: {e2}")

plt.show()

