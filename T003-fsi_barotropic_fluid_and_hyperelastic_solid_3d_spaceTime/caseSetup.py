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
		self.gamma = 1.4;
		self.rho_h, self.rho_l = 2.0, 0.5;
		self.lambda_rho = 0.5;
		self.delta = 0.01;
		# self.A = 0.1;
		self.c = 1.0;
		self.P_ref = 1000.0;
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