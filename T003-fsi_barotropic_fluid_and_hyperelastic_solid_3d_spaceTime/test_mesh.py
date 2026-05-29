import numpy as np
from numeriX_spaceTime._3d_spaceTime.mesh import mesh3dspaceTimeTransfinite
import matplotlib.pyplot as plt
plt.style.use('/home/suyash/Uni/PhD/mimeticSEMvms/pltStyle.mplstyle')

N = 4;
M = 4;
T = 1;
p_xy = 3;
p_t = 2;

# Fluid
r_in = 0.5;
r_out = 2.0;
mapping_parms = ();
Fx_L = lambda y_hat: np.zeros_like(y_hat);
Fy_L = lambda y_hat: r_out*(y_hat) + r_in;
Fx_R = lambda y_hat: np.zeros_like(y_hat);
Fy_R = lambda y_hat: -(r_out*(y_hat) + r_in);
Fx_B = lambda x_hat: r_in*5*(np.sin(np.pi*x_hat));
Fy_B = lambda x_hat: r_in*np.cos(np.pi*x_hat);
Fx_T = lambda x_hat: (r_out + r_in)*2*(np.sin(np.pi*x_hat));
Fy_T = lambda x_hat: (r_out + r_in)*np.cos(np.pi*x_hat);

dFx_L = lambda y_hat: np.zeros_like(y_hat);
dFy_L = lambda y_hat: r_out*np.ones_like(y_hat);
dFx_R = lambda y_hat: np.zeros_like(y_hat);
dFy_R = lambda y_hat: -r_out*np.ones_like(y_hat);
dFx_B = lambda x_hat: r_in*5*(np.pi*np.cos(np.pi*x_hat));
dFy_B = lambda x_hat: -r_in*np.pi*np.sin(np.pi*x_hat);
dFx_T = lambda x_hat: (r_out + r_in)*2*(np.pi*np.cos(np.pi*x_hat));
dFy_T = lambda x_hat: -(r_out + r_in)*np.pi*np.sin(np.pi*x_hat);

def Phi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	x = (1 - s)*Fx_B(r) + s*Fx_T(r) + (1 - r)*Fx_L(s) + r*Fx_R(s) - (r*s*Fx_T(1) + r*(1 - s)*Fx_B(1) + s*(1 - r)*Fx_T(0) + (1 - r)*(1 - s)*Fx_B(0));
	y = (1 - s)*Fy_B(r) + s*Fy_T(r) + (1 - r)*Fy_L(s) + r*Fy_R(s) - (r*s*Fy_T(1) + r*(1 - s)*Fy_B(1) + s*(1 - r)*Fy_T(0) + (1 - r)*(1 - s)*Fy_B(0));
	t = q;
	return x, y, t;

def dPhi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFx_B(r) + s*dFx_T(r) + (-1)*Fx_L(s) + 1*Fx_R(s) - (1*s*Fx_T(1) + 1*(1 - s)*Fx_B(1) + s*(-1)*Fx_T(0) + (-1)*(1 - s)*Fx_B(0)));
	dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fx_B(r) + 1*Fx_T(r) + (1 - r)*dFx_L(s) + r*dFx_R(s) - (r*1*Fx_T(1) + r*(-1)*Fx_B(1) + 1*(1 - r)*Fx_T(0) + (1 - r)*(-1)*Fx_B(0)));
	dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFy_B(r) + s*dFy_T(r) + (-1)*Fy_L(s) + 1*Fy_R(s) - (1*s*Fy_T(1) + 1*(1 - s)*Fy_B(1) + s*(-1)*Fy_T(0) + (-1)*(1 - s)*Fy_B(0)));
	dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fy_B(r) + 1*Fy_T(r) + (1 - r)*dFy_L(s) + r*dFy_R(s) - (r*1*Fy_T(1) + r*(-1)*Fy_B(1) + 1*(1 - r)*Fy_T(0) + (1 - r)*(-1)*Fy_B(0)));
	dt_tau = T/2*(q**0);
	return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

		
msh_fluid = mesh3dspaceTimeTransfinite(X0 = (0, 1), X1 = (0, 1), T = T, N = N, M = M, p_xy = p_xy, p_t = p_t, Phi = Phi, dPhi = dPhi, mapping_parms = mapping_parms, p_hiDOP = 4);
msh_fluid.transfiniteMesh();

# Solid 
r_in_s = 0.25;
r_out_s = r_in - r_in_s;
mapping_parms = ();
Fx_L_s = lambda y_hat: np.zeros_like(y_hat);
Fy_L_s = lambda y_hat: r_out_s*(y_hat) + r_in_s;
Fx_R_s = lambda y_hat: np.zeros_like(y_hat);
Fy_R_s = lambda y_hat: -(r_out_s*(y_hat) + r_in_s);
Fx_B_s = lambda x_hat: r_in_s*9*(np.sin(np.pi*x_hat));
Fy_B_s = lambda x_hat: r_in_s*np.cos(np.pi*x_hat);
Fx_T_s = lambda x_hat: (r_out_s + r_in_s)*5*(np.sin(np.pi*x_hat));
Fy_T_s = lambda x_hat: (r_out_s + r_in_s)*np.cos(np.pi*x_hat);

dFx_L_s = lambda y_hat: np.zeros_like(y_hat);
dFy_L_s = lambda y_hat: r_out_s*np.ones_like(y_hat);
dFx_R_s = lambda y_hat: np.zeros_like(y_hat);
dFy_R_s = lambda y_hat: -r_out_s*np.ones_like(y_hat);
dFx_B_s = lambda x_hat: r_in_s*9*(np.pi*np.cos(np.pi*x_hat));
dFy_B_s = lambda x_hat: -r_in_s*np.pi*np.sin(np.pi*x_hat);
dFx_T_s = lambda x_hat: (r_out_s + r_in_s)*5*(np.pi*np.cos(np.pi*x_hat));
dFy_T_s = lambda x_hat: -(r_out_s + r_in_s)*np.pi*np.sin(np.pi*x_hat);

def Phi_s(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	x = (1 - s)*Fx_B_s(r) + s*Fx_T_s(r) + (1 - r)*Fx_L_s(s) + r*Fx_R_s(s) - (r*s*Fx_T_s(1) + r*(1 - s)*Fx_B_s(1) + s*(1 - r)*Fx_T_s(0) + (1 - r)*(1 - s)*Fx_B_s(0));
	y = (1 - s)*Fy_B_s(r) + s*Fy_T_s(r) + (1 - r)*Fy_L_s(s) + r*Fy_R_s(s) - (r*s*Fy_T_s(1) + r*(1 - s)*Fy_B_s(1) + s*(1 - r)*Fy_T_s(0) + (1 - r)*(1 - s)*Fy_B_s(0));
	t = q;
	return x, y, t;

def dPhi_s(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	q = T*(1 + tau)/2;
	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFx_B_s(r) + s*dFx_T_s(r) + (-1)*Fx_L_s(s) + 1*Fx_R_s(s) - (1*s*Fx_T_s(1) + 1*(1 - s)*Fx_B_s(1) + s*(-1)*Fx_T_s(0) + (-1)*(1 - s)*Fx_B_s(0)));
	dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fx_B_s(r) + 1*Fx_T_s(r) + (1 - r)*dFx_L_s(s) + r*dFx_R_s(s) - (r*1*Fx_T_s(1) + r*(-1)*Fx_B_s(1) + 1*(1 - r)*Fx_T_s(0) + (1 - r)*(-1)*Fx_B_s(0)));
	dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFy_B_s(r) + s*dFy_T_s(r) + (-1)*Fy_L_s(s) + 1*Fy_R_s(s) - (1*s*Fy_T_s(1) + 1*(1 - s)*Fy_B_s(1) + s*(-1)*Fy_T_s(0) + (-1)*(1 - s)*Fy_B_s(0)));
	dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fy_B_s(r) + 1*Fy_T_s(r) + (1 - r)*dFy_L_s(s) + r*dFy_R_s(s) - (r*1*Fy_T_s(1) + r*(-1)*Fy_B_s(1) + 1*(1 - r)*Fy_T_s(0) + (1 - r)*(-1)*Fy_B_s(0)));
	dt_tau = T/2*(q**0);
	return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

msh_solid = mesh3dspaceTimeTransfinite(X0 = (0, 1), X1 = (0, 1), T = T, N = N, M = M, p_xy = p_xy, p_t = p_t, Phi = Phi_s, dPhi = dPhi_s, mapping_parms = mapping_parms, p_hiDOP = 4);
msh_solid.transfiniteMesh();

fig = plt.figure();
ax = fig.add_subplot(111, projection = '3d');
for i in range(msh_fluid.x_hiDOP.shape[0]):
	# Plot the surfaces of the 3D elements
	# Face at xi = -1
	ax.plot_surface(msh_fluid.x_hiDOP[i, 0, :, :], msh_fluid.y_hiDOP[i, 0, :, :], msh_fluid.t_hiDOP[i, 0, :, :], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at xi = 1
	ax.plot_surface(msh_fluid.x_hiDOP[i, -1, :, :], msh_fluid.y_hiDOP[i, -1, :, :], msh_fluid.t_hiDOP[i, -1, :, :], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at eta = -1
	ax.plot_surface(msh_fluid.x_hiDOP[i, :, 0, :], msh_fluid.y_hiDOP[i, :, 0, :], msh_fluid.t_hiDOP[i, :, 0, :], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at eta = 1
	ax.plot_surface(msh_fluid.x_hiDOP[i, :, -1, :], msh_fluid.y_hiDOP[i, :, -1, :], msh_fluid.t_hiDOP[i, :, -1, :], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at tau = -1
	ax.plot_surface(msh_fluid.x_hiDOP[i, :, :, 0], msh_fluid.y_hiDOP[i, :, :, 0], msh_fluid.t_hiDOP[i, :, :, 0], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at tau = 1
	ax.plot_surface(msh_fluid.x_hiDOP[i, :, :, -1], msh_fluid.y_hiDOP[i, :, :, -1], msh_fluid.t_hiDOP[i, :, :, -1], color='cyan', alpha=0.5, edgecolor='k', linewidth=0.5)
	
	ax.plot_surface(msh_solid.x_hiDOP[i, 0, :, :], msh_solid.y_hiDOP[i, 0, :, :], msh_solid.t_hiDOP[i, 0, :, :], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at xi = 1
	ax.plot_surface(msh_solid.x_hiDOP[i, -1, :, :], msh_solid.y_hiDOP[i, -1, :, :], msh_solid.t_hiDOP[i, -1, :, :], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at eta = -1
	ax.plot_surface(msh_solid.x_hiDOP[i, :, 0, :], msh_solid.y_hiDOP[i, :, 0, :], msh_solid.t_hiDOP[i, :, 0, :], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at eta = 1
	ax.plot_surface(msh_solid.x_hiDOP[i, :, -1, :], msh_solid.y_hiDOP[i, :, -1, :], msh_solid.t_hiDOP[i, :, -1, :], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at tau = -1
	ax.plot_surface(msh_solid.x_hiDOP[i, :, :, 0], msh_solid.y_hiDOP[i, :, :, 0], msh_solid.t_hiDOP[i, :, :, 0], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
	# Face at tau = 1
	ax.plot_surface(msh_solid.x_hiDOP[i, :, :, -1], msh_solid.y_hiDOP[i, :, :, -1], msh_solid.t_hiDOP[i, :, :, -1], color='red', alpha=0.5, edgecolor='k', linewidth=0.5)
ax.set_xlabel(r'$x$');
ax.set_ylabel(r'$y$');
ax.set_zlabel(r'$t$');

ax.set_aspect('equal');
plt.show();