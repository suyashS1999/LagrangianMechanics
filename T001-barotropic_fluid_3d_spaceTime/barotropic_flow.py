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
N = 1;
M = 1;
Ndt = 700;
# Polynomial degree
p_xy = 3;
p_t = 1;
p_hiDOP = p_xy + 6;

# Density (kg/m^3)
rho = 1.25;
# Ratio of Specific Heats
gamma = 1.4;
# Reference Pressure in Pa of air
P_ref = 1.;
# Pressure ratio (per) (external/internal)
per = 0.8;
# Pressure at the boundaries
P_env = per*P_ref;
A = P_ref/(rho**gamma);
# Settings
tol = 1e-6;
max_iter = 100;

# Transfinite mapping parameters
mapping_parms = (0.,);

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

E10xy = sem.E10_xy();
E10_t = sem.E10_t();
tEgamma0T = sem.tEgamma0T();
Egamma0 = sem.Egamma0();

M1_t = rho*sem.massMatrix(1, hiDOP = True);
M1inv_t = 1/rho*sem.massMatrix(1, inv = True, hiDOP = True);
psi0 = sem.k_formBasis(0, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);
psi_u, psi_v, psi_t = sem.k_formBasis(1, msh.xi_hiDOP, msh.eta_hiDOP, msh.tau_hiDOP);

phi_x0, phi_y0 = msh.x[:, :, :, 0].T.flatten(), msh.y[:, :, :, 0].T.flatten();
phi_x0 = np.tile(phi_x0, msh.p_t + 1);
phi_y0 = np.tile(phi_y0, msh.p_t + 1);
pi_x0, pi_y0 = np.zeros(msh.nNodes), np.zeros(msh.nNodes);
# R = (np.sqrt((msh.x[:, :, :, 0].T.flatten() - 0.5)**2 + (msh.y[:, :, :, 0].T.flatten() - 0.5)**2));
# R = np.where(R == 0, 1, R)
# pi_x0, pi_y0 = 0.01*M1_t@((msh.y[:, :, :, 0].T.flatten() - 0.5)), 0.01*M1_t@(-(msh.x[:, :, :, 0].T.flatten() - 0.5));

D_phi_x_guess = E10xy@phi_x0;
D_phi_y_guess = E10xy@phi_y0;

Dx_phi_x_guess_r = sem.reconstruct(D_phi_x_guess, psi_u);
Dy_phi_x_guess_r = sem.reconstruct(D_phi_x_guess, psi_v);
Dx_phi_y_guess_r = sem.reconstruct(D_phi_y_guess, psi_u);
Dy_phi_y_guess_r = sem.reconstruct(D_phi_y_guess, psi_v);

det_J0 = Dx_phi_x_guess_r*Dy_phi_y_guess_r - Dx_phi_y_guess_r*Dy_phi_x_guess_r;

phi_x, phi_y = np.zeros(((msh.p_t + 1)*msh.nNodes, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes, Ndt + 1));
phi_x[:, 0], phi_y[:, 0] = phi_x0, phi_y0;
pi_x, pi_y = np.zeros(((msh.p_t + 1)*msh.nNodes, Ndt + 1)), np.zeros(((msh.p_t + 1)*msh.nNodes, Ndt + 1));
pi_x[:msh.nNodes, 0], pi_y[:msh.nNodes, 0] = pi_x0, pi_y0;
u_x, u_y = np.zeros(((msh.p_t)*msh.nNodes, Ndt + 1)), np.zeros(((msh.p_t)*msh.nNodes, Ndt + 1));
pressure_r = np.zeros((Ndt + 1, *det_J0.shape));
pressure_r[0, ...] = P_ref*(1/det_J0)**gamma;

for t_idx in range(Ndt):
	iteration = 0;
	resd = 1;
	while iteration < max_iter and resd > tol:
		iteration += 1;
		print(f't = {(t_idx + 1)*T:0.4f},		Iteration: {iteration},		residual: {resd:0.4e}', end = '\r');
		P_W = P_ref*(1/det_J0)**gamma - P_env;

		H_xy = sem.pressureHodge(psi_u, psi_v, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);
		H_yx = sem.pressureHodge(psi_v, psi_u, P_W*msh.detJ_hiDOP*msh.J_hiDOP[:, -1, ...], msh.wx_hiDOP, msh.wy_hiDOP, msh.wt_hiDOP);

		DP_11 = E10xy.T@H_xy@E10xy;
		DP_22 = E10xy.T@H_yx@E10xy;

		DP_x = DP_11 - DP_22;
		DP_y = DP_22 - DP_11;
		
		sys = sp.bmat([[M1inv_t, None, -E10_t, None, None, None], \
					   [None, M1inv_t, None, -E10_t, None, None], \
					   [E10_t.T, None, None, DP_x, tEgamma0T, None], \
					   [None, E10_t.T, DP_y, None, None, tEgamma0T], \
					   [None, None, Egamma0, None, None, None], \
					   [None, None, None, Egamma0, None, None]], format = 'csr');
		
		rhs = np.concatenate((np.zeros(2*msh.p_t*msh.nNodes), pi_x[:, t_idx], pi_y[:, t_idx], phi_x[msh.p_t*msh.nNodes:, t_idx], phi_y[msh.p_t*msh.nNodes:, t_idx]));

		solution = la.spsolve(sys, rhs);

		# pi_new = solution[:2*msh.nNodes];
		phi_x_new = solution[2*msh.p_t*msh.nNodes:2*msh.p_t*msh.nNodes + (msh.p_t + 1)*msh.nNodes];
		phi_y_new = solution[2*msh.p_t*msh.nNodes + (msh.p_t + 1)*msh.nNodes:2*msh.p_t*msh.nNodes + 2*(msh.p_t + 1)*msh.nNodes];

		D_phi_x_new = E10xy@phi_x_new;
		D_phi_y_new = E10xy@phi_y_new;

		Dx_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_u);
		Dy_phi_x_new_r = sem.reconstruct(D_phi_x_new, psi_v);
		Dx_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_u);
		Dy_phi_y_new_r = sem.reconstruct(D_phi_y_new, psi_v);

		det_J_new = Dx_phi_x_new_r*Dy_phi_y_new_r - Dx_phi_y_new_r*Dy_phi_x_new_r;

		resd = np.linalg.norm(det_J_new - det_J0);
		det_J0 = det_J_new.copy();

	pi_x[:msh.nNodes, t_idx + 1] = solution[2*msh.p_t*msh.nNodes + 2*(msh.p_t + 1)*msh.nNodes:2*msh.p_t*msh.nNodes + 2*(msh.p_t + 1)*msh.nNodes + msh.nNodes].copy();
	pi_y[:msh.nNodes, t_idx + 1] = solution[2*msh.p_t*msh.nNodes + 2*(msh.p_t + 1)*msh.nNodes + msh.nNodes:].copy();
	u_x[:, t_idx + 1] = E10_t@phi_x_new;
	u_y[:, t_idx + 1] = E10_t@phi_y_new;
	phi_x[:, t_idx + 1] = phi_x_new.copy();
	phi_y[:, t_idx + 1] = phi_y_new.copy();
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
	x_curr = phi_x_r[t_idx, :, :, :, 0];
	y_curr = phi_y_r[t_idx, :, :, :, 0];
	u_x_curr = u_x_r[t_idx, :, :, :, 0];
	u_y_curr = u_y_r[t_idx, :, :, :, 0];
	u_y_curr = u_y_r[t_idx, :, :, :, 0];
	pressure_r_curr = pressure_r[t_idx, :, :, :, 0];

	u_mag = np.sqrt(u_x_curr**2 + u_y_curr**2);
	# Clear axes for redraw
	ax.clear();

	# Plot 1: Current flowmap positions
	ax.contourf(np.hstack(x_curr), np.hstack(y_curr), np.hstack(pressure_r_curr), levels = 50, cmap = 'inferno', alpha = 0.6)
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

