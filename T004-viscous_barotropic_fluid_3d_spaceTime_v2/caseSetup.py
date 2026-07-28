import numpy as np

class setUpTemplate():
	def __init__(self) -> None:
		self.name = None;
		self.X0, self.X1 = None, None;
		self.T = None;
		self.mapping_parms = None;
		self.gravity_x, self.gravity_y = None, None;
		self.P_ref = None;
		self.P_ambient = None;
		self.BC_L_x, self.BC_R_x, self.BC_B_x, self.BC_T_x = None, None, None, None;
		self.BC_L_y, self.BC_R_y, self.BC_B_y, self.BC_T_y = None, None, None, None;
		self.mapping_parms = None;
		self.gamma = None;
		self.mu = None;
		self.Lambda = None;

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

class osciallting_square_bubble():
	def __init__(self):
		self.name = 'oscillating_bubble';
		self.X0 = [0., 1.];
		self.X1 = [0., 1.];
		self.T = 0.01;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = -0.85 + self.P_ref;
		self.gamma = 1.4;
		self.mu = 0.001;
		self.Lambda = 0.001;
		self.BC_L_x = 'natural';
		self.BC_R_x = 'natural';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'natural';
		self.BC_T_y = 'natural';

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
		return np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

class Reyleigh_Taylor_instab():
	def __init__(self):
		self.name = 'RT_instability';
		self.X0 = [0., 0.5];
		self.X1 = [0., 2.];
		self.T = 5e-4;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 1.;
		self.P_ref = 10.0;
		self.P_ambient = 0.0;
		self.gamma = 1.4;
		self.rho_h, self.rho_l = 5.0, 1.0;
		self.lambda_rho = 0.5;
		self.delta = 0.01;
		self.A = 0.1;
		self.c = 1.0;
		self.mu = 0.1;
		self.Lambda = 0.1;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'essential';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'essential';
		self.BC_T_y = 'natural';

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
		return ((self.rho_h + self.rho_l)/2. + (self.rho_h - self.rho_l)/2.*np.tanh(1/self.delta*(y - (self.c + self.A*np.sin(2*np.pi*x/self.lambda_rho + np.pi/2)))));

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def u_x_L_Func(self, y, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_R_Func(self, y, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_B_Func(self, x, t):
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

	def traction_y_T_Func(self, xT, t, length):
		mag = self.P_ambient + 0*self.P_ref*self.rho_h**self.gamma;
		dt = t[..., 1:] - t[..., :-1];
		return np.ones_like(xT[..., :-1])*mag*length[..., :-1]*dt;

class Couette_oscillating():
	def __init__(self):
		self.name = 'Couette_oscillating';
		self.X0 = [0., 4.];
		self.X1 = [0., 1.];
		self.T = 1e-3;
		self.mapping_parms = (0.5,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = 0.0;
		self.gamma = 1.4;
		self.mu = 0.1;
		self.Lambda = 0.1;
		self.BC_L_x = 'natural';
		self.BC_R_x = 'natural';
		self.BC_B_x = 'essential';
		self.BC_T_x = 'essential';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'essential';
		self.BC_T_y = 'essential';

	def Phi(self,xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r + c*np.sin(2*np.pi/(X0[1] - X0[0])*r);
		y = s;
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, c, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(r**0 + c*2*np.pi/(X0[1] - X0[0])*np.cos(2*np.pi/(X0[1] - X0[0])*r));
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(s*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(r*0);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(s**0);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def u_x_T_Func(self, x, t):
		pos = 0.5*np.cos(2.0*np.pi*t)*(np.tanh(5.0*x) - np.tanh(5.0*(x - 4.0)) - 1.0);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_x_B_Func(self, y, t):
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

class Taylor_Green_vortex():
	def __init__(self):
		self.name = 'Taylor_Green_vortex';
		self.X0 = [0., 2.*np.pi];
		self.X1 = [0., 2.*np.pi];
		self.T = 1e-4;
		self.mapping_parms = ();
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1000000.0;
		self.P_ambient = 0.0;
		self.gamma = 1.4;
		self.mu = 0.01;
		self.Lambda = 0.01;
		self.l = (self.X1[1] - self.X1[0])/2;
		self.delta = (self.l)/15;
		self.epsilon = 0.05;
		self.BC_L_x = 'natural';
		self.BC_R_x = 'natural';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'natural';
		self.BC_T_y = 'natural';

	def Phi(self,xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		x = r;
		y = s;
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		dx_xi = ((X0[1] - X0[0])/Kx)/2*(r**0);
		dx_eta = ((X1[1] - X1[0])/Ky)/2*(s*0);
		dy_xi = ((X0[1] - X0[0])/Kx)/2*(r*0);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*(s**0);
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.tanh((y - self.l/2)/self.delta)*(y <= self.l) + np.tanh((3*self.l/2 - y)/self.delta)*(y > self.l) #-np.sin(np.pi*x)*np.cos(np.pi*y);

	def pi_y0Func(self, x, y):
		return self.epsilon*np.sin(np.pi/self.l*x); #np.cos(np.pi*x)*np.sin(np.pi*y);
