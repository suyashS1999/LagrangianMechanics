import numpy as np

class setUpTemplate():
	def __init__(self) -> None:
		self.name = None;
		self.X0, self.X1 = None, None;
		self.T = None;
		self.mapping_parms = None;
		self.gravity_x, self.gravity_y = None, None;
		self.gamma = None;
		self.P_ref = None;
		self.P_ambient = None;
		self.Lambda = None;
		self.mu = None;
		self.BC_L_x_f, self.BC_R_x_f, self.BC_B_x_f, self.BC_T_x_f = None, None, None, None;
		self.BC_L_y_f, self.BC_R_y_f, self.BC_B_y_f, self.BC_T_y_f = None, None, None, None;
		self.BC_L_x_s, self.BC_R_x_s, self.BC_B_x_s, self.BC_T_x_s = None, None, None, None;
		self.BC_L_y_s, self.BC_R_y_s, self.BC_B_y_s, self.BC_T_y_s = None, None, None, None;
		self.mapping_parms = None;
		self.gamma = None;

	def Phi_f(self):
		raise NotImplementedError;

	def dPhi_f(self):
		raise NotImplementedError;

	def Phi_s(self):
		raise NotImplementedError;

	def dPhi_s(self):
		raise NotImplementedError;

	def rho0_f_Func(self):
		raise NotImplementedError;

	def rho0_s_Func(self):
		raise NotImplementedError;

	def pi_x0Func(self):
		raise NotImplementedError;

	def pi_y0Func(self):
		raise NotImplementedError;

	def pi_xSourceFunc(self):
		raise NotImplementedError;

	def pi_ySourceFunc(self):
		raise NotImplementedError;

	def u_x_L_Func(self, y, t):
		raise NotImplementedError;

	def u_x_R_Func(self, y, t):
		raise NotImplementedError;

	def u_x_T_Func(self, x, t):
		raise NotImplementedError;

	def u_x_B_Func(self, x, t):
		raise NotImplementedError;

	def u_y_L_Func(self, y, t):
		raise NotImplementedError;

	def u_y_R_Func(self, y, t):
		raise NotImplementedError;

	def u_y_B_Func(self, x, t):
		raise NotImplementedError;

	def u_y_T_Func(self, x, t):
		raise NotImplementedError;

	def traction_x_L_Func(self, yL, t, length):
		raise NotImplementedError;

	def traction_x_R_Func(self, yR, t, length):
		raise NotImplementedError;

	def traction_y_L_Func(self, yL, t, length):
		raise NotImplementedError;

	def traction_y_R_Func(self, yR, t, length):
		raise NotImplementedError;

	def traction_x_B_Func(self, xL, t, length):
		raise NotImplementedError;

	def traction_x_T_Func(self, xR, t, length):
		raise NotImplementedError;

	def traction_y_B_Func(self, xL, t, length):
		raise NotImplementedError;

	def traction_y_T_Func(self, xR, t, length):
		raise NotImplementedError;

class pistonTest():
	def __init__(self):
		self.name = 'pistonTest';
		self.X0 = [0., 2.];
		self.X1 = [0., 1.];
		self.T = 1e-4;
		self.mapping_parms = ();
		self.gravity_x = 0.;
		self.gravity_y = 1.;
		self.gamma = 2.0;
		self.rho_h, self.rho_l = 4.0, 1.0;
		self.lambda_rho = 0.5;
		self.delta = 0.01;
		# self.A = 0.1;
		self.c = 1.0;
		self.P_ref = 1.0;
		self.P_ambient = 0.0;
		self.Lambda_solid = 43.2099;
		self.mu_solid = 18.5185;
		self.Lambda_fluid = 0.001;
		self.mu_fluid = 0.001;
		self.BC_L_x_f = 'essential';
		self.BC_R_x_f = 'essential';
		self.BC_B_x_f = 'natural';
		self.BC_T_x_f = 'natural';
		self.BC_L_y_f = 'natural';
		self.BC_R_y_f = 'natural';
		self.BC_B_y_f = 'natural';
		self.BC_T_y_f = 'natural';

		self.BC_L_x_s = 'essential';
		self.BC_R_x_s = 'essential';
		self.BC_B_x_s = 'natural';
		self.BC_T_x_s = 'natural';
		self.BC_L_y_s = 'essential';
		self.BC_R_y_s = 'essential';
		self.BC_B_y_s = 'natural';
		self.BC_T_y_s = 'natural';

	def Phi_f(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r;
		y = s;
		t = q;
		return x, y, t;

	def dPhi_f(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(r*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(s*0);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(s**0);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def Phi_s(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r;
		y = 0.5*s - 0.5;
		t = q;
		return x, y, t;

	def dPhi_s(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(r*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(s*0);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(0.5*s**0);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0_f_Func(self, x, y):
		return self.rho_l + (self.rho_h - self.rho_l)*0.25*(1 - np.tanh(1/self.delta*(x - 1.0)))*(1 - np.tanh(1/self.delta*(y - 0.5)));

	def rho0_s_Func(self, x, y):
		return 1*np.ones_like(x);

	def pi_x0_f_Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0_f_Func(self, x, y):
		return np.zeros_like(x);

	def pi_x0_s_Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0_s_Func(self, x, y):
		return np.zeros_like(x);

	def u_y_T_f_Func(self, x, t):
		pos = np.zeros_like(x);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_R_f_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_L_f_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_R_s_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_L_s_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_L_s_Func(self, y, t):
		pos = 0.*np.sin(2*np.pi*t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_R_s_Func(self, y, t):
		pos = 0.*np.sin(np.pi*t)*(t <= 1.0);
		u = pos[..., 1:] - pos[..., :-1];
		return u;


# class horseShoeTest():
# 	def __init__(self):
# 		self.name = 'horseShoeTest';
# 		self.X0 = [0., 1.];
# 		self.X1 = [0., 1.];
# 		self.T = 0.01;
# 		self.mapping_parms = ();
# 		self.gravity_x = 0.;
# 		self.gravity_y = 0.;
# 		self.gamma = 1.4;
# 		self.P_ref = 1.0;
# 		self.P_ambient = self.P_ref;
# 		self.Lambda = 100.0;
# 		self.mu = 100.0;
# 		self.BC_L_x_f = 'essential';
# 		self.BC_R_x_f = 'essential';
# 		self.BC_B_x_f = 'natural';
# 		self.BC_T_x_f = 'natural';
# 		self.BC_L_y_f = 'essential';
# 		self.BC_R_y_f = 'essential';
# 		self.BC_B_y_f = 'natural';
# 		self.BC_T_y_f = 'natural';

# 		self.BC_L_x_s = 'essential';
# 		self.BC_R_x_s = 'essential';
# 		self.BC_B_x_s = 'natural';
# 		self.BC_T_x_s = 'natural';
# 		self.BC_L_y_s = 'essential';
# 		self.BC_R_y_s = 'essential';
# 		self.BC_B_y_s = 'natural';
# 		self.BC_T_y_s = 'natural';
# 		self.r_in_f = 0.5;
# 		self.r_out_f = 2.0;

# 		self.Fx_L_f = lambda y_hat: np.zeros_like(y_hat);
# 		self.Fy_L_f = lambda y_hat: self.r_out_f*(y_hat) + self.r_in_f;
# 		self.Fx_R_f = lambda y_hat: np.zeros_like(y_hat);
# 		self.Fy_R_f = lambda y_hat: -(self.r_out_f*(y_hat) + self.r_in_f);
# 		self.Fx_B_f = lambda x_hat: self.r_in_f*5*(np.sin(np.pi*x_hat));
# 		self.Fy_B_f = lambda x_hat: self.r_in_f*np.cos(np.pi*x_hat);
# 		self.Fx_T_f = lambda x_hat: (self.r_out_f + self.r_in_f)*2*(np.sin(np.pi*x_hat));
# 		self.Fy_T_f = lambda x_hat: (self.r_out_f + self.r_in_f)*np.cos(np.pi*x_hat);

# 		self.dFx_L_f = lambda y_hat: np.zeros_like(y_hat);
# 		self.dFy_L_f = lambda y_hat: self.r_out_f*np.ones_like(y_hat);
# 		self.dFx_R_f = lambda y_hat: np.zeros_like(y_hat);
# 		self.dFy_R_f = lambda y_hat: -self.r_out_f*np.ones_like(y_hat);
# 		self.dFx_B_f = lambda x_hat: self.r_in_f*5*(np.pi*np.cos(np.pi*x_hat));
# 		self.dFy_B_f = lambda x_hat: -self.r_in_f*np.pi*np.sin(np.pi*x_hat);
# 		self.dFx_T_f = lambda x_hat: (self.r_out_f + self.r_in_f)*2*(np.pi*np.cos(np.pi*x_hat));
# 		self.dFy_T_f = lambda x_hat: -(self.r_out_f + self.r_in_f)*np.pi*np.sin(np.pi*x_hat);
	
# 		self.r_in_s = 0.25;
# 		self.r_out_s = self.r_in_f - self.r_in_s;
# 		self.Fx_L_s = lambda y_hat: np.zeros_like(y_hat);
# 		self.Fy_L_s = lambda y_hat: self.r_out_s*(y_hat) + self.r_in_s;
# 		self.Fx_R_s = lambda y_hat: np.zeros_like(y_hat);
# 		self.Fy_R_s = lambda y_hat: -(self.r_out_s*(y_hat) + self.r_in_s);
# 		self.Fx_B_s = lambda x_hat: self.r_in_s*9*(np.sin(np.pi*x_hat));
# 		self.Fy_B_s = lambda x_hat: self.r_in_s*np.cos(np.pi*x_hat);
# 		self.Fx_T_s = lambda x_hat: (self.r_out_s + self.r_in_s)*5*(np.sin(np.pi*x_hat));
# 		self.Fy_T_s = lambda x_hat: (self.r_out_s + self.r_in_s)*np.cos(np.pi*x_hat);

# 		self.dFx_L_s = lambda y_hat: np.zeros_like(y_hat);
# 		self.dFy_L_s = lambda y_hat: self.r_out_s*np.ones_like(y_hat);
# 		self.dFx_R_s = lambda y_hat: np.zeros_like(y_hat);
# 		self.dFy_R_s = lambda y_hat: -self.r_out_s*np.ones_like(y_hat);
# 		self.dFx_B_s = lambda x_hat: self.r_in_s*9*(np.pi*np.cos(np.pi*x_hat));
# 		self.dFy_B_s = lambda x_hat: -self.r_in_s*np.pi*np.sin(np.pi*x_hat);
# 		self.dFx_T_s = lambda x_hat: (self.r_out_s + self.r_in_s)*5*(np.pi*np.cos(np.pi*x_hat));
# 		self.dFy_T_s = lambda x_hat: -(self.r_out_s + self.r_in_s)*np.pi*np.sin(np.pi*x_hat);

# 	def Phi_f(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
# 		q = T*(1 + tau)/2;
# 		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 		x = (1 - s)*self.Fx_B_f(r) + s*self.Fx_T_f(r) + (1 - r)*self.Fx_L_f(s) + r*self.Fx_R_f(s) - (r*s*self.Fx_T_f(1) + r*(1 - s)*self.Fx_B_f(1) + s*(1 - r)*self.Fx_T_f(0) + (1 - r)*(1 - s)*self.Fx_B_f(0));
# 		y = (1 - s)*self.Fy_B_f(r) + s*self.Fy_T_f(r) + (1 - r)*self.Fy_L_f(s) + r*self.Fy_R_f(s) - (r*s*self.Fy_T_f(1) + r*(1 - s)*self.Fy_B_f(1) + s*(1 - r)*self.Fy_T_f(0) + (1 - r)*(1 - s)*self.Fy_B_f(0));
# 		t = q;
# 		return x, y, t;

# 	def dPhi_f(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
# 		q = T*(1 + tau)/2;
# 		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 		dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFx_B_f(r) + s*self.dFx_T_f(r) + (-1)*self.Fx_L_f(s) + 1*self.Fx_R_f(s) - (1*s*self.Fx_T_f(1) + 1*(1 - s)*self.Fx_B_f(1) + s*(-1)*self.Fx_T_f(0) + (-1)*(1 - s)*self.Fx_B_f(0)));
# 		dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fx_B_f(r) + 1*self.Fx_T_f(r) + (1 - r)*self.dFx_L_f(s) + r*self.dFx_R_f(s) - (r*1*self.Fx_T_f(1) + r*(-1)*self.Fx_B_f(1) + 1*(1 - r)*self.Fx_T_f(0) + (1 - r)*(-1)*self.Fx_B_f(0)));
# 		dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFy_B_f(r) + s*self.dFy_T_f(r) + (-1)*self.Fy_L_f(s) + 1*self.Fy_R_f(s) - (1*s*self.Fy_T_f(1) + 1*(1 - s)*self.Fy_B_f(1) + s*(-1)*self.Fy_T_f(0) + (-1)*(1 - s)*self.Fy_B_f(0)));
# 		dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fy_B_f(r) + 1*self.Fy_T_f(r) + (1 - r)*self.dFy_L_f(s) + r*self.dFy_R_f(s) - (r*1*self.Fy_T_f(1) + r*(-1)*self.Fy_B_f(1) + 1*(1 - r)*self.Fy_T_f(0) + (1 - r)*(-1)*self.Fy_B_f(0)));
# 		dt_tau = T/2*(q**0);
# 		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

# 	def Phi_s(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
# 		q = T*(1 + tau)/2;
# 		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 		x = (1 - s)*self.Fx_B_s(r) + s*self.Fx_T_s(r) + (1 - r)*self.Fx_L_s(s) + r*self.Fx_R_s(s) - (r*s*self.Fx_T_s(1) + r*(1 - s)*self.Fx_B_s(1) + s*(1 - r)*self.Fx_T_s(0) + (1 - r)*(1 - s)*self.Fx_B_s(0));
# 		y = (1 - s)*self.Fy_B_s(r) + s*self.Fy_T_s(r) + (1 - r)*self.Fy_L_s(s) + r*self.Fy_R_s(s) - (r*s*self.Fy_T_s(1) + r*(1 - s)*self.Fy_B_s(1) + s*(1 - r)*self.Fy_T_s(0) + (1 - r)*(1 - s)*self.Fy_B_s(0));
# 		t = q;
# 		return x, y, t;

# 	def dPhi_s(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
# 		q = T*(1 + tau)/2;
# 		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
# 		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
# 		dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFx_B_s(r) + s*self.dFx_T_s(r) + (-1)*self.Fx_L_s(s) + 1*self.Fx_R_s(s) - (1*s*self.Fx_T_s(1) + 1*(1 - s)*self.Fx_B_s(1) + s*(-1)*self.Fx_T_s(0) + (-1)*(1 - s)*self.Fx_B_s(0)));
# 		dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fx_B_s(r) + 1*self.Fx_T_s(r) + (1 - r)*self.dFx_L_s(s) + r*self.dFx_R_s(s) - (r*1*self.Fx_T_s(1) + r*(-1)*self.Fx_B_s(1) + 1*(1 - r)*self.Fx_T_s(0) + (1 - r)*(-1)*self.Fx_B_s(0)));
# 		dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*self.dFy_B_s(r) + s*self.dFy_T_s(r) + (-1)*self.Fy_L_s(s) + 1*self.Fy_R_s(s) - (1*s*self.Fy_T_s(1) + 1*(1 - s)*self.Fy_B_s(1) + s*(-1)*self.Fy_T_s(0) + (-1)*(1 - s)*self.Fy_B_s(0)));
# 		dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*self.Fy_B_s(r) + 1*self.Fy_T_s(r) + (1 - r)*self.dFy_L_s(s) + r*self.dFy_R_s(s) - (r*1*self.Fy_T_s(1) + r*(-1)*self.Fy_B_s(1) + 1*(1 - r)*self.Fy_T_s(0) + (1 - r)*(-1)*self.Fy_B_s(0)));
# 		dt_tau = T/2*(q**0);
# 		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

# 	def rho0_f_Func(self, x, y):
# 		return 1.*np.ones_like(x);

# 	def rho0_s_Func(self, x, y):
# 		return np.ones_like(x) + x;

# 	def pi_x0_f_Func(self, x, y):
# 		return np.zeros_like(x);

# 	def pi_y0_f_Func(self, x, y):
# 		return np.zeros_like(x);

# 	def pi_x0_s_Func(self, x, y):
# 		return np.zeros_like(x);

# 	def pi_y0_s_Func(self, x, y):
# 		return np.zeros_like(x);

# 	def u_x_L_Func(self, y, t):
# 		pos = np.zeros_like(y);
# 		u = pos[..., 1:] - pos[..., :-1];
# 		return u;

# 	def u_y_L_Func(self, y, t):
# 		pos = np.zeros_like(y);
# 		u = pos[..., 1:] - pos[..., :-1];
# 		return u;

# ==========================================================================
# Multi-block cases (see fsi_multiblock.py)
# ==========================================================================
def gradedBreaks(a, b, K, h_fine, fine_at = 'b'):
	# K + 1 element breaks on [a, b] with geometrically growing element sizes, the
	# smallest one (h_fine) at the end fine_at ('a' or 'b'). Falls back to uniform
	# if h_fine >= (b - a)/K.
	L = b - a;
	if h_fine*K >= L: return np.linspace(a, b, K + 1);
	f = lambda r: h_fine*(r**K - 1)/(r - 1) - L;
	lo, hi = 1. + 1e-12, 2.;
	while f(hi) < 0: hi *= 2;
	for _ in range(200):
		mid = 0.5*(lo + hi);
		lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid);
	h = h_fine*lo**np.arange(K);
	h *= L/h.sum();
	if fine_at == 'b': h = h[::-1];
	return a + np.concatenate(([0.], np.cumsum(h)));


class blockCase():
	# Minimal per-block case object: the attributes the single-block sub-solvers
	# (viscous_flow.barotropicFuild3DSpaceTimeSolver, hyperelasticSolid3DSpaceTimeSolver)
	# read from their case_defObj, for one rectangular block [X0] x [X1] (affine map).
	# Boundary conditions per side and component: 'essential' (data from
	# u_<c>_<S>_Func, default zero motion) or 'natural' (zero traction). Sides
	# coupled to another block are left 'natural' here; the coupling is added
	# by the multi-block solver.
	def __init__(self, name, X0, X1, T, **kw):
		self.name = name;
		self.X0, self.X1 = list(X0), list(X1);
		self.T = T;
		self.mapping_parms = ();
		self.gravity_x, self.gravity_y = 0., 0.;
		self.P_ref, self.gamma, self.P_ambient = 0., 1., 0.;
		self.mu, self.Lambda = 0., 0.;
		for c in ('x', 'y'):
			for S in ('L', 'R', 'B', 'T'):
				setattr(self, f'BC_{S}_{c}', 'natural');
		for k, v in kw.items(): setattr(self, k, v);

	# Element breaks: uniform by default; x_breaks / y_breaks (Kx + 1 / Ky + 1 increasing
	# coordinates, e.g. from gradedBreaks) give a graded but still piecewise affine mesh.
	# Blocks sharing a side must use the same breaks along it (conforming nodes).
	def _breaks(self, which, a, b, K):
		br = getattr(self, which, None);
		return np.linspace(a, b, K + 1) if br is None else np.asarray(br, dtype = float);

	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		xb, yb = self._breaks('x_breaks', *X0, Kx), self._breaks('y_breaks', *X1, Ky);
		x = xb[i] + (xb[i + 1] - xb[i])*(xi + 1)/2;
		y = yb[j] + (yb[j + 1] - yb[j])*(eta + 1)/2;
		return x, y, T*(1 + tau)/2;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		xb, yb = self._breaks('x_breaks', *X0, Kx), self._breaks('y_breaks', *X1, Ky);
		return (xb[i + 1] - xb[i])/2*np.ones_like(xi), np.zeros_like(xi), np.zeros_like(xi), (yb[j + 1] - yb[j])/2*np.ones_like(xi), T/2*np.ones_like(xi);

	def rho0Func(self, x, y):
		return self.rho*np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	# zero essential motion (the rows impose phi^{k-1} - phi^k = c), overridden per block if needed
	def _zero(self, s, t): return np.zeros_like(t[..., 1:]);
	u_x_L_Func = u_x_R_Func = u_x_B_Func = u_x_T_Func = _zero;
	u_y_L_Func = u_y_R_Func = u_y_B_Func = u_y_T_Func = _zero;


class floatingPlate():
	# Thin, light, very flexible elastic plate floating on the wave tank of
	# T004 (caseSetup.waveTank), excited by the piston-generated wave train.
	# Multi-block, conforming layout (reference configuration):
	#
	#   y = h + t_s            +-----------+
	#                          |   solid   |                              (natural on all free sides)
	#   y = h  ~~~~~~~~~~~~~~~~+-----------+~~~~~~~~~~~~~~~~~~~~~~~~~~~   free surface (natural)
	#          |  fluid_L      |  fluid_C  |  fluid_R                 |
	#   piston |  [0, a]       |  [a, b]   |  [b, L]                  | wall
	#   y = 0  +---------------+-----------+--------------------------+   free-slip bottom
	#
	# Interfaces (all components, nodes conforming): fluid_L.R - fluid_C.L,
	# fluid_C.R - fluid_R.L, fluid_C.T - solid.B (the plate is bonded to the
	# water surface; its ends at x = a, b are free).
	# The fluid blocks carry the hydrostatic reference pressure of waveTank.
	# Plate weight: by default the plate has inertia but no weight
	# (solid_weight = False). With weight the flat reference state is not in
	# equilibrium (the plate would settle to a draft rho_s t_s/rho_w and radiate
	# waves at the start); for a light plate this only shifts its mean position.
	# Plate material: St Venant-Kirchhoff (Lame mu_s, Lambda_s). With the
	# defaults E t_s^3/12 k^4 / (rho_w g) ~ 3e-4: bending is negligible against
	# hydrostatics, the plate follows the waves (membrane/inertia effects only).
	# The solid stress is lagged in the fixed-point iteration like the fluid
	# pressure: keep c_p dt / dx_min(solid) < ~1, c_p = sqrt((Lambda_s + 2 mu_s)/rho_s).
	def __init__(self, a = 4.0, b = 8.0, t_s = 0.1, rho_s = 0.5, mu_s = 0.2, Lambda_s = 0.3, solid_weight = False,
				 N_L = 8, N_C = 8, N_R = 16, M_f = 2, M_s = 1, with_plate = True, **wave_kw):
		import importlib
		self.wave = importlib.import_module('T004-viscous_barotropic_fluid_3d_spaceTime_v2.caseSetup').waveTank(**wave_kw);
		w = self.wave;
		self.name = 'floatingPlate';
		self.a, self.b, self.t_s = a, b, t_s;
		self.rho_s, self.mu_s, self.Lambda_s, self.solid_weight = rho_s, mu_s, Lambda_s, solid_weight;
		self.N_L, self.N_C, self.N_R, self.M_f, self.M_s = N_L, N_C, N_R, M_f, M_s;
		self.with_plate = with_plate;		# False: three fluid blocks only (must reproduce the single-block waveTank)
		self.T = w.T;
		self.nonlinear_tol = w.nonlinear_tol;
		self.h, self.L, self.g, self.period = w.h, w.L, w.g, w.period;
		self.c_p_solid = np.sqrt((Lambda_s + 2*mu_s)/rho_s);
		E = mu_s*(3*Lambda_s + 2*mu_s)/(Lambda_s + mu_s);
		self.E_s = E;
		self.bending_ratio = E*t_s**3/12*w.k**4/(w.rho_w*w.g);		# flexural rigidity vs hydrostatic restoring

	def _fluidBlock(self, name, X0, **bc):
		w = self.wave;
		return blockCase(name, X0, [0., w.h], w.T, rho = w.rho_w, gravity_y = w.g, P_ref = w.P_ref, gamma = w.gamma,
						 P_ambient = w.P_ambient, P_ambientFunc = w.P_ambientFunc, mu = w.mu, Lambda = w.Lambda,
						 nonlinear_tol = w.nonlinear_tol, BC_B_y = 'essential', **bc);

	def blocks(self):
		w = self.wave;
		fL = self._fluidBlock('fluid_L', [0., self.a], BC_L_x = 'essential');
		fL.u_x_L_Func = w.u_x_L_Func;										# piston
		fC = self._fluidBlock('fluid_C', [self.a, self.b]);
		fR = self._fluidBlock('fluid_R', [self.b, w.L], BC_R_x = 'essential');	# wall
		s = blockCase('solid', [self.a, self.b], [w.h, w.h + self.t_s], w.T, rho = self.rho_s, mu = self.mu_s, Lambda = self.Lambda_s,
					  gravity_y = w.g if self.solid_weight else 0., nonlinear_tol = w.nonlinear_tol);
		# remeshing (multiBlockFSISolver remesh_every > 0): fluid blocks are relabelled, the plate is
		# not. Nodes slide along a wall only if its prescribed motion is uniform along it, so a
		# flap paddle side keeps its nodes.
		blocks = [dict(name = 'fluid_L', kind = 'fluid', case = fL, N = self.N_L, M = self.M_f, remesh_fixed_sides = ('L',) if w.paddle == 'flap' else ()),
				  dict(name = 'fluid_C', kind = 'fluid', case = fC, N = self.N_C, M = self.M_f),
				  dict(name = 'fluid_R', kind = 'fluid', case = fR, N = self.N_R, M = self.M_f)];
		if self.with_plate: blocks.append(dict(name = 'solid', kind = 'solid', case = s, N = self.N_C, M = self.M_s));
		return blocks;

	def interfaces(self):
		ifs = [('fluid_L', 'R', 'fluid_C', 'L'), ('fluid_C', 'R', 'fluid_R', 'L')];
		return ifs + [('fluid_C', 'T', 'solid', 'B')] if self.with_plate else ifs;


class perpendicularFlap():
	# preCICE "perpendicular flap" (https://precice.org/tutorials/perpendicular-flap/),
	# in the frame of the fluid at rest: the channel walls, with the flap clamped to
	# the floor, move at the speed U to the left; in the frame of the walls (the
	# tutorial's) this is the channel flow U past the clamped flap.
	# Six blocks, conforming (reference configuration, flap at x in [-w/2, w/2]):
	#
	#   y = H    +--------------------------+---+------------------+   top wall: no-slip, u = (-U r(t), 0)
	#            |         fluid2           | 3 |      fluid4      |   (top_moving = False: slip wall at rest)
	#   y = H_f  +--------------------------+---+------------------+
	#  periodic  |         fluid1           |flap|     fluid5      |  periodic
	#   y = 0    +--------------------------+---+------------------+   floor and flap foot: no-slip, u = (-U r(t), 0)
	#          x_L                        -w/2  w/2               x_R
	#
	# Block 3 is fluid3 (above the flap). The channel is periodic in x with period
	# L = x_R - x_L (fluid1.L - fluid5.R and fluid2.L - fluid4.R): in the wall frame
	# a stream past a periodic row of flaps, L apart. Open ends do not work with a
	# moving no-slip floor in a Lagrangian setting (the end lines are material, their
	# floor corners are dragged away and the end elements collapse), end walls
	# contradict the moving floor at the corners.
	# Driving force: with no-slip walls and no inflow nothing sustains the flow
	# relative to the walls (the fluid would be dragged along, time scale H^2/nu).
	# As in a periodic channel, a uniform body force G replaces the driving pressure
	# gradient: G = 12 mu U/H^2 (Poiseuille with mean velocity U relative to the
	# walls; slip top wall: 3 mu U/H^2), ramped in with r(t). The flap gets the same
	# force per unit volume, as it would from a pressure gradient.
	# Start-up: r(t) = sin^2(pi t/(2 t_ramp)) for t < t_ramp, 1 after (smooth start,
	# no impulsive acoustic wave in the weakly compressible fluid). During the ramp
	# the wall frame is accelerated (a = dV/dt): there the fluid feels -rho_f a (in
	# the tutorial: the pressure gradient that ramps the inflow up), but the heavy
	# flap -rho_s a, which kicks it into large oscillations (its period >> t_ramp).
	# compensate_ramp = True (default) adds the body force (rho_s - rho_f) a to the
	# flap, so that the start-up is the tutorial's with a ramped inflow; it vanishes
	# after the ramp.
	# Material. The tutorial has U = 10, fluid rho = 1, nu = 1 (Re = U H_f/nu = 10)
	# and a flap with rho_s = 3000, E = 4e6, nu_s = 0.3. The defaults here are the
	# dynamically similar problem at U = 1: same Re (nu = 0.1), density ratio and
	# Cauchy number rho U^2/E (E = 4e4), i.e. the tutorial with time stretched by
	# 10 (its t = 5 s is t = 50 here). St Venant-Kirchhoff flap; weakly
	# compressible fluid with c0 = c0_factor*U (Mach 0.1).
	#
	# Remeshing: remesh_mode = 'global' (multiBlockFSISolver.remeshGlobal). The
	# block layout follows the walls and the flap: the wall sides and the flap are
	# material (they translate with the walls), the fluid-fluid interfaces are
	# straightened, the two interior corners on the periodic seam follow the floor
	# in x and the flap tip in y (remesh_corner_rules), and the state is transferred
	# across block boundaries and across the seam (fluid flows through them).
	# Time step: the solid stress, the fluid pressure and the viscous stress are
	# all lagged in the fixed-point iteration: keep c_p dt/dx_min, c0 dt/dx_min
	# and in particular nu dt/dx_min^2 small (dx_min: smallest GLL spacing,
	# (1 - 1/sqrt 5)/2 of the element size for p = 3, here 0.028 in and next to
	# the flap). Tests (30-40 slabs): nu = 1 needs dt <= 2.5e-4 (diverges at
	# 5e-4); nu = 0.1: dt = 1e-3 ~6-7 iterations per slab, 2e-3 creeps up to 17.
	def __init__(self, U = 1.0, t_ramp = 0.5, dt = 1e-3, H = 4.0, H_f = 1.0, w = 0.1, x_L = -10.0, x_R = 4.0,
				 rho_f = 1.0, nu_f = 0.1, Lambda_f = 0.0, c0_factor = 10.0, rho_s = 3000.0, E_s = 4e4, nu_s = 0.3,
				 N_left = 16, N_right = 10, M_flap = 4, M_top = 6, h_x = 0.1, h_y = 0.25, top_moving = True, drive = True, compensate_ramp = True):
		self.name = 'perpendicularFlap';
		self.top_moving, self.drive, self.compensate_ramp = top_moving, drive, compensate_ramp;
		self.U, self.t_ramp, self.T = U, t_ramp, dt;
		self.H, self.H_f, self.w, self.x_L, self.x_R = H, H_f, w, x_L, x_R;
		self.period_x = x_R - x_L;
		self.rho_f, self.nu_f, self.mu_f, self.Lambda_f = rho_f, nu_f, rho_f*nu_f, Lambda_f;
		self.G = (12. if top_moving else 3.)*self.mu_f*U/H**2 if drive else 0.;
		self.gamma = 7.0;
		self.c0 = c0_factor*U;
		self.P_ref = rho_f*self.c0**2/self.gamma;
		self.rho_s, self.E_s, self.nu_s = rho_s, E_s, nu_s;
		self.mu_s = E_s/(2*(1 + nu_s));
		self.Lambda_s = E_s*nu_s/((1 + nu_s)*(1 - 2*nu_s));
		self.c_p_solid = np.sqrt((self.Lambda_s + 2*self.mu_s)/rho_s);
		self.N_left, self.N_right, self.M_flap, self.M_top = N_left, N_right, M_flap, M_top;
		self.nonlinear_tol = 1e-7;
		self.remesh_mode = 'global';
		self.permc_spec = 'MMD_ATA';		# sparse LU ordering (much less fill than COLAMD for this system)
		# element breaks: fine next to the flap (h_x) and its tip (h_y), conforming across blocks
		self.xb_left = gradedBreaks(x_L, -w/2, N_left, h_x, fine_at = 'b');
		self.xb_right = gradedBreaks(w/2, x_R, N_right, h_x, fine_at = 'a');
		self.yb_low = np.linspace(0., H_f, M_flap + 1);
		self.yb_top = gradedBreaks(H_f, H, M_top, h_y, fine_at = 'a');
		# corners on the periodic seam: x follows the floor below, y the flap tip (the same for both images)
		self.remesh_corner_rules = {(x_L, H_f): {0: (x_L, 0.), 1: (-w/2, H_f)}, (x_R, H_f): {0: (x_R, 0.), 1: (-w/2, H_f)}};
		if not top_moving:		# slip top wall: its corners on the seam follow the floor too
			self.remesh_corner_rules.update({(x_L, H): {0: (x_L, 0.)}, (x_R, H): {0: (x_R, 0.)}});

	def r(self, t):
		return np.where(t < self.t_ramp, np.sin(np.pi*t/(2*self.t_ramp))**2, 1.);

	def ramp(self, t):
		# displacement of the walls: x(t) = -U int_0^t r
		tr = self.t_ramp;
		return np.where(t < tr, -self.U*(0.5*t - tr/(2*np.pi)*np.sin(np.pi*t/tr)), -self.U*(0.5*tr + (t - tr)));

	def floorAccel(self, t):
		tr = self.t_ramp;
		return np.where(t < tr, -self.U*np.pi/(2*tr)*np.sin(np.pi*t/tr), 0.);

	# body forces per unit mass in the solvers' gravity convention (gravity_x > 0 points in -x)
	def _fluidBodyForce(self, t):
		return -self.G*float(self.r(t))/self.rho_f, 0.;

	def _flapBodyForce(self, t):
		comp = (1. - self.rho_f/self.rho_s)*float(self.floorAccel(t)) if self.compensate_ramp else 0.;
		return -comp - self.G*float(self.r(t))/self.rho_s, 0.;

	def _wallIncrement(self, x, t):
		# essential data between the time levels of the slab: the constraint rows impose
		# phi^{k-1} - phi^k = c, i.e. c is minus the displacement increment (the sign does
		# not show for the oscillating wave paddle, which uses the opposite convention)
		pos = self.ramp(t);
		return pos[..., :-1] - pos[..., 1:];

	def _fluid(self, name, X0, X1, xb, yb, **bc):
		return blockCase(name, X0, X1, self.T, rho = self.rho_f, P_ref = self.P_ref, gamma = self.gamma, P_ambient = 0.,
						 mu = self.mu_f, Lambda = self.Lambda_f, nonlinear_tol = self.nonlinear_tol, x_breaks = xb, y_breaks = yb,
						 body_force = self._fluidBodyForce, **bc);

	def blocks(self):
		w, H, H_f = self.w, self.H, self.H_f;
		XL, XC, XR = [self.x_L, -w/2], [-w/2, w/2], [w/2, self.x_R];
		floor = dict(BC_B_x = 'essential', BC_B_y = 'essential', u_x_B_Func = self._wallIncrement);
		top = dict(BC_T_x = 'essential', BC_T_y = 'essential', u_x_T_Func = self._wallIncrement) if self.top_moving else dict(BC_T_y = 'essential');
		f1 = self._fluid('fluid1', XL, [0., H_f], self.xb_left, self.yb_low, **floor);
		f2 = self._fluid('fluid2', XL, [H_f, H], self.xb_left, self.yb_top, **top);
		f3 = self._fluid('fluid3', XC, [H_f, H], None, self.yb_top, **top);
		f4 = self._fluid('fluid4', XR, [H_f, H], self.xb_right, self.yb_top, **top);
		f5 = self._fluid('fluid5', XR, [0., H_f], self.xb_right, self.yb_low, **floor);
		s = blockCase('flap', XC, [0., H_f], self.T, rho = self.rho_s, mu = self.mu_s, Lambda = self.Lambda_s, nonlinear_tol = self.nonlinear_tol,
					  y_breaks = self.yb_low, BC_B_x = 'essential', BC_B_y = 'essential', u_x_B_Func = self._wallIncrement, body_force = self._flapBodyForce);
		N, M = self.N_left, self.N_right;
		return [dict(name = 'fluid1', kind = 'fluid', case = f1, N = N, M = self.M_flap),
				dict(name = 'fluid2', kind = 'fluid', case = f2, N = N, M = self.M_top),
				dict(name = 'fluid3', kind = 'fluid', case = f3, N = 1, M = self.M_top),
				dict(name = 'fluid4', kind = 'fluid', case = f4, N = M, M = self.M_top),
				dict(name = 'fluid5', kind = 'fluid', case = f5, N = M, M = self.M_flap),
				dict(name = 'flap', kind = 'solid', case = s, N = 1, M = self.M_flap)];

	def interfaces(self):
		L = self.period_x;
		return [('fluid1', 'T', 'fluid2', 'B'), ('fluid2', 'R', 'fluid3', 'L'), ('fluid3', 'R', 'fluid4', 'L'), ('fluid5', 'T', 'fluid4', 'B'),
				('fluid1', 'R', 'flap', 'L'), ('flap', 'R', 'fluid5', 'L'), ('flap', 'T', 'fluid3', 'B'),
				('fluid5', 'R', 'fluid1', 'L', (-L, 0.)), ('fluid4', 'R', 'fluid2', 'L', (-L, 0.))];		# periodic seam
