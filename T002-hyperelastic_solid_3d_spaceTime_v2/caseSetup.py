import numpy as np

class setUpTemplate():
	def __init__(self) -> None:
		self.name = None;
		self.X0, self.X1 = None, None;
		self.T = None;
		self.mapping_parms = None;
		self.gravity_x, self.gravity_y = None, None;
		self.Lambda = None;
		self.mu = None;
		self.BC_L_x, self.BC_R_x, self.BC_B_x, self.BC_T_x = None, None, None, None;
		self.BC_L_y, self.BC_R_y, self.BC_B_y, self.BC_T_y = None, None, None, None;
		self.mapping_parms = None;
		self.gamma = None;

	def Phi(self):
		raise NotImplementedError;

	def dPhi(self):
		raise NotImplementedError;

	def rho0Func(self):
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

class cooksMembrane():
	def __init__(self):
		self.name = 'cooksMembrane';
		self.X0 = [-1., 1.];
		self.X1 = [-1., 1.];
		self.T = 0.01;
		self.mapping_parms = ();
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.Lambda = 432.099;
		self.mu = 185.185;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'natural';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'essential';
		self.BC_R_y = 'natural-traction';
		self.BC_B_y = 'natural';
		self.BC_T_y = 'natural';

	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = 22*(1 + r);
		y = 37 + 15*s + 15*r - 7*r*s;
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(22*r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(r*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(15 - 7*s);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(15 - 7*r);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return 1.25*np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def pi_xSourceFunc(self, x, y, t):
		return np.zeros_like(x);

	def pi_ySourceFunc(self, x, y, t):
		return np.zeros_like(x);

	def u_x_L_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_L_Func(self, y, t):
		pos = np.zeros_like(y);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def traction_y_R_Func(self, yR, t, length):
		mag = -20.;
		dt = t[..., 1:] - t[..., :-1];
		return np.ones_like(yR[..., :-1])*mag*length[..., :-1]*dt;

class movingMesh():
	def __init__(self, dt = 0.001):
		self.name = 'movingMesh';
		self.X0 = [0., 1.];
		self.X1 = [0., 1.];
		self.T = dt;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.Lambda = 432099;
		self.mu = 185185;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'essential';
		self.BC_T_y = 'essential';

	def Phi(self,xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r + 0.5*c*np.sin(2*np.pi*r)*np.sin(2*np.pi*s);
		y = s - 0.5*c*np.sin(2*np.pi*r)*np.sin(2*np.pi*s);
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(1 + 0.5*c*2*np.pi*np.cos(2*np.pi*r)*np.sin(2*np.pi*s));
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(0.5*c*2*np.pi*np.sin(2*np.pi*r)*np.cos(2*np.pi*s));
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(-0.5*c*2*np.pi*np.cos(2*np.pi*r)*np.sin(2*np.pi*s));
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(1 - 0.5*c*2*np.pi*np.sin(2*np.pi*r)*np.cos(2*np.pi*s));
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return 10000*np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def u_x_L_Func(self, y, t):
		pos = -0.5*y*(y - 1)*np.sin(np.sqrt(2*np.pi)*t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_R_Func(self, y, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_B_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_T_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

class clamped_beam():
	def __init__(self):
		self.name = 'clamped_beam';
		self.X0 = [0., 2.];
		self.X1 = [0., 1.];
		self.T = 1e-3;
		self.mapping_parms = ();
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.Lambda = 43.2099;
		self.mu = 18.5185;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'essential';
		self.BC_R_y = 'essential';
		self.BC_B_y = 'natural';
		self.BC_T_y = 'natural';

	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r;
		y = 0.5*s - 0.5;
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(r*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(s*0);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(0.5*s**0);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return 1*np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def u_x_L_Func(self, y, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_R_Func(self, y, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_L_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_R_Func(self, x, t):
		pos = 0.1*np.sin(2*np.pi*t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;