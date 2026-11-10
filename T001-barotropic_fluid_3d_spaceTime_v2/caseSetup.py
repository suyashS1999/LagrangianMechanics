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

	def pi_x_sourceFunc(self, X, Y, t):
		raise NotImplementedError;

	def pi_y_sourceFunc(self, X, Y, t):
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
		self.gamma = 1.4;
		self.P_ambient = -0.85 + self.P_ref;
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
		return 1.*np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def pi_xSourceFunc(self, x, y, t):
		return np.zeros_like(x);

	def pi_ySourceFunc(self, x, y, t):
		return np.zeros_like(x);

	def pi_x_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

	def pi_y_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

		
class Reyleigh_Taylor_instab():
	def __init__(self):
		self.name = 'RT_instability';
		self.X0 = [0., 0.5];
		self.X1 = [0., 2.];
		self.T = 5e-5;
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
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'natural';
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

	def pi_x_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

	def pi_y_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);


class waveTank():
	def __init__(self):
		self.name = 'waveTank';
		self.X0 = [0., 10.];
		self.X1 = [0., 1.];
		self.T = 0.001;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = self.P_ref;
		self.gamma = 1.;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'natural';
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
		return np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def u_x_L_Func(self, y, t):
		pos = -0.1*y*np.sin(np.sqrt(400*np.pi)*t);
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

	def pi_x_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

	def pi_y_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

class blastWave():
	def __init__(self):
		self.name = 'blastWave';
		self.X0 = [0., 1.];
		self.X1 = [0., 1.];
		self.T = 0.001;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = self.P_ref;
		self.gamma = 1.4;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'natural';
		self.BC_B_x = 'natural';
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
		return 1 + 20*np.exp(-10*(x**2 + y**2));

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

	def u_y_B_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_T_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def pi_x_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

	def pi_y_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

class triplePoint():
	def __init__(self):
		self.name = 'triplePoint';
		self.X0 = [-1., 6.];
		self.X1 = [-1.5, 1.5];
		self.T = 0.0005;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.gamma0 = 1.5;
		self.gamma1 = 1.5;
		self.gamma2 = 1.4;
		self.rho0_0 = 1.0;
		self.rho0_1 = 0.125;
		self.rho0_2 = 1.0;
		self.P_ref = 2.0;
		self.P_ambient0 = 1.0;
		self.P_ambient1 = 0.1 - self.P_ref*(self.rho0_1**self.gamma1 - 1);
		self.P_ambient2 = 0.1;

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

	def rho0Func(self, x, y, block_id):
		if block_id == 0:
			return self.rho0_0*np.ones_like(x);
		elif block_id == 1:
			return self.rho0_1*np.ones_like(x);
		elif block_id == 2:
			return self.rho0_2*np.ones_like(x);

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

	def u_y_B_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def u_y_T_Func(self, x, t):
		pos = np.zeros_like(t);
		u = pos[..., 1:] - pos[..., :-1];
		return u;

	def pi_x_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

	def pi_y_sourceFunc(self, X, Y, t):
		return np.zeros_like(X);

class mms():
	def __init__(self, dt):
		self.name = 'mms';
		self.X0 = [0., 1.];
		self.X1 = [0., 1.];
		self.T = dt;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = 0.0;
		self.gamma = 2.;
		self.A = 0.05;
		self.omega = 2*np.pi;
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

	def pi_x_sourceFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		# return -A*omega**2*np.sin(omega*t);
		# Poly bubble
		# return A*(2097152*A*X**2*Y**2*(X - 1)*(2*X - 1)*(Y - 1)**2*(6*X**3*Y**2*np.sin(omega*t)**2 - 6*X**3*Y*np.sin(omega*t)**2 + X**3*np.sin(omega*t)**2 - 4*X**2*Y**3*np.cos(omega*t) + 4*X**2*Y**3 - 12*X**2*Y**2*np.sin(omega*t)**2 + 6*X**2*Y**2*np.cos(omega*t) - 6*X**2*Y**2 + 12*X**2*Y*np.sin(omega*t)**2 - 2*X**2*Y*np.cos(omega*t) + 2*X**2*Y - 2*X**2*np.sin(omega*t)**2 + 6*X*Y**3*np.cos(omega*t) - 6*X*Y**3 + 6*X*Y**2*np.sin(omega*t)**2 - 9*X*Y**2*np.cos(omega*t) + 9*X*Y**2 - 6*X*Y*np.sin(omega*t)**2 + 3*X*Y*np.cos(omega*t) - 3*X*Y + X*np.sin(omega*t)**2 - 2*Y**3*np.cos(omega*t) + 2*Y**3 + 3*Y**2*np.cos(omega*t) - 3*Y**2 - Y*np.cos(omega*t) + Y)*np.sin(omega*t)**2 - 1024*Y*(512*A*X**2*Y**2*(X - 1)**2*(Y - 1)*(np.cos(2*omega*t) - 1) + 512*A*X**2*Y*(X - 1)**2*(Y - 1)**2*(np.cos(2*omega*t) - 1) - 1)*(-16*X**3*Y**2*np.sin(omega*t)**2 + 24*X**3*Y*np.sin(omega*t)**2 - 8*X**3*np.sin(omega*t)**2 + 6*X**2*Y**3*np.cos(omega*t) - 6*X**2*Y**3 + 24*X**2*Y**2*np.sin(omega*t)**2 - 12*X**2*Y**2*np.cos(omega*t) + 12*X**2*Y**2 - 36*X**2*Y*np.sin(omega*t)**2 + 6*X**2*Y*np.cos(omega*t) - 6*X**2*Y + 12*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 8*X*Y**2*np.sin(omega*t)**2 + 12*X*Y**2*np.cos(omega*t) - 12*X*Y**2 + 12*X*Y*np.sin(omega*t)**2 - 6*X*Y*np.cos(omega*t) + 6*X*Y - 4*X*np.sin(omega*t)**2 + Y**3*np.cos(omega*t) - Y**3 - 2*Y**2*np.cos(omega*t) + 2*Y**2 + Y*np.cos(omega*t) - Y) + omega**2*(256*X**2*Y**2*(X - 1)**2*(Y - 1)**2 + 1)*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3*np.cos(omega*t))/(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3;
		# Asymmetric bubble 
		# return A*(16*pi**3*A*(np.cos(2*omega*t) - 1)*(48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X) - 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) + 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X) - 32*np.sin(pi*X)*np.sin(pi*Y)**4*np.sin(omega*t)**2 + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2 - 4*np.sin(pi*X)*np.sin(omega*t)**2 + np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y))*np.sin(pi*X)**2*np.sin(2*pi*Y)**2*np.cos(pi*X) + omega**2*(np.sin(pi*X)**2*np.sin(pi*Y)**2 + 1)*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3*np.cos(omega*t) - 4*pi**2*(4*pi*A*(np.cos(2*omega*t) - 1)*np.sin(pi*X)**2*np.sin(2*pi*Y)*np.cos(2*pi*Y) - 1)*(64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) - 64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) + 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 2*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(omega*t) + 2*np.sin(pi*X)**2*np.sin(pi*Y) + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 16*np.sin(pi*X)*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) + np.sin(pi*Y)*np.cos(omega*t) - np.sin(pi*Y))*np.sin(pi*Y))/(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3;
		# sin bubble 
		return A*(-2*pi**3*A*(np.cos(2*omega*t) - 1)*(4*np.sin(pi*(X + 2*Y)) - np.sin(-pi*X + 2*pi*Y + omega*t) + np.sin(-pi*X + 2*pi*Y + 2*omega*t) + np.sin(pi*X - 2*pi*Y + omega*t) - np.sin(pi*X - 2*pi*Y + 2*omega*t) - np.sin(pi*X + 2*pi*Y - 2*omega*t) - np.sin(pi*X + 2*pi*Y - omega*t)- np.sin(pi*X + 2*pi*Y + omega*t) - np.sin(pi*X + 2*pi*Y + 2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*X) + omega**2*(np.sin(pi*X)**2*np.sin(pi*Y)**2 + 1)*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3*np.cos(omega*t) - pi**2*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) + 1)*(4*np.sin(pi*(2*X + Y)) - np.sin(-2*pi*X + pi*Y + omega*t) + np.sin(-2*pi*X + pi*Y + 2*omega*t) + np.sin(2*pi*X - pi*Y + omega*t) - np.sin(2*pi*X - pi*Y + 2*omega*t) - np.sin(2*pi*X + pi*Y - 2*omega*t) - np.sin(2*pi*X + pi*Y - omega*t) - np.sin(2*pi*X + pi*Y + omega*t) - np.sin(2*pi*X + pi*Y + 2*omega*t))*np.sin(pi*Y))/(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t)+ 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3;

	def pi_y_sourceFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		# return A*omega**2*np.cos(omega*t)/2;
		# Poly bubble
		# return A*(1048576*A*X**2*Y**2*(X - 1)**2*(Y - 1)*(2*Y - 1)*(np.cos(omega*t) - 1)*(-16*X**3*Y**2*np.sin(omega*t)**2 + 24*X**3*Y*np.sin(omega*t)**2 - 8*X**3*np.sin(omega*t)**2 + 6*X**2*Y**3*np.cos(omega*t) - 6*X**2*Y**3 + 24*X**2*Y**2*np.sin(omega*t)**2 - 12*X**2*Y**2*np.cos(omega*t) + 12*X**2*Y**2 - 36*X**2*Y*np.sin(omega*t)**2 + 6*X**2*Y*np.cos(omega*t) - 6*X**2*Y + 12*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 8*X*Y**2*np.sin(omega*t)**2 + 12*X*Y**2*np.cos(omega*t) - 12*X*Y**2 + 12*X*Y*np.sin(omega*t)**2 - 6*X*Y*np.cos(omega*t) + 6*X*Y - 4*X*np.sin(omega*t)**2 + Y**3*np.cos(omega*t) - Y**3 - 2*Y**2*np.cos(omega*t) + 2*Y**2 + Y*np.cos(omega*t) - Y) - 4096*X*(512*A*X**2*Y**2*(X - 1)*(Y - 1)**2*(np.cos(omega*t) - 1) + 512*A*X*Y**2*(X - 1)**2*(Y - 1)**2*(np.cos(omega*t) - 1) - 1)*(-6*X**3*Y**2*np.sin(omega*t)**2 + 6*X**3*Y*np.sin(omega*t)**2 - X**3*np.sin(omega*t)**2 + 4*X**2*Y**3*np.cos(omega*t) - 4*X**2*Y**3 + 12*X**2*Y**2*np.sin(omega*t)**2 - 6*X**2*Y**2*np.cos(omega*t) + 6*X**2*Y**2 - 12*X**2*Y*np.sin(omega*t)**2 + 2*X**2*Y*np.cos(omega*t) - 2*X**2*Y + 2*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 6*X*Y**2*np.sin(omega*t)**2 + 9*X*Y**2*np.cos(omega*t) - 9*X*Y**2 + 6*X*Y*np.sin(omega*t)**2 - 3*X*Y*np.cos(omega*t) + 3*X*Y - X*np.sin(omega*t)**2 + 2*Y**3*np.cos(omega*t) - 2*Y**3 - 3*Y**2*np.cos(omega*t) + 3*Y**2 + Y*np.cos(omega*t) - Y) + omega**2*(2048*X**2*Y**2*(X - 1)**2*(Y - 1)**2*np.cos(2*omega*t) + np.cos(omega*t))*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3)/(2*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3);
		# Asymmetric bubble
		# return A*(16*pi**3*A*(np.cos(omega*t) - 1)*(64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) - 64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) + 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 2*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(omega*t) + 2*np.sin(pi*X)**2*np.sin(pi*Y) + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 16*np.sin(pi*X)*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) + np.sin(pi*Y)*np.cos(omega*t) - np.sin(pi*Y))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*Y) + omega**2*(8*np.sin(pi*X)**2*np.sin(2*pi*Y)**2*np.cos(2*omega*t) + np.cos(omega*t))*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3 - 16*pi**2*(2*pi*A*(np.cos(omega*t) - 1)*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) - 1)*(48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X) - 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) + 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X) - 32*np.sin(pi*X)*np.sin(pi*Y)**4*np.sin(omega*t)**2 + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2 - 4*np.sin(pi*X)*np.sin(omega*t)**2 + np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y))*np.sin(pi*X))/(2*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3);
		# sin bubble
		return A*(-4*pi**3*A*(np.cos(omega*t) - 1)*(4*np.sin(pi*(2*X + Y)) - np.sin(-2*pi*X + pi*Y + omega*t) + np.sin(-2*pi*X + pi*Y + 2*omega*t) + np.sin(2*pi*X - pi*Y + omega*t) - np.sin(2*pi*X - pi*Y + 2*omega*t) - np.sin(2*pi*X + pi*Y - 2*omega*t) - np.sin(2*pi*X + pi*Y - omega*t) - np.sin(2*pi*X + pi*Y + omega*t) - np.sin(2*pi*X + pi*Y + 2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*Y) + omega**2*(8*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(2*omega*t) + np.cos(omega*t))*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3 + 2*pi**2*(2*pi*A*(np.cos(omega*t) - 1)*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) - 1)*(4*np.sin(pi*(X + 2*Y)) - np.sin(-pi*X + 2*pi*Y + omega*t) + np.sin(-pi*X + 2*pi*Y + 2*omega*t) + np.sin(pi*X - 2*pi*Y + omega*t) - np.sin(pi*X - 2*pi*Y + 2*omega*t) - np.sin(pi*X + 2*pi*Y - 2*omega*t) - np.sin(pi*X + 2*pi*Y - omega*t) - np.sin(pi*X + 2*pi*Y + omega*t) - np.sin(pi*X + 2*pi*Y + 2*omega*t))*np.sin(pi*X))/(2*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3);

	def phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return A*(1 - np.cos(omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2 + A*(1 - np.cos(omega*t)) + X;

	def phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return A*(1 - np.cos(omega*t))/2 + A*(1 - np.cos(2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2 + Y;

	def u_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return A*omega*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.sin(omega*t) + A*omega*np.sin(omega*t);

	def u_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 2*A*omega*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.sin(2*omega*t) + A*omega*np.sin(omega*t)/2;

	def gradx_phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 2*pi*A*(1 - np.cos(omega*t))*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1;

	def grady_phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 2*pi*A*(1 - np.cos(omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(pi*Y);

	def gradx_phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 2*pi*A*(1 - np.cos(2*omega*t))*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X);

	def grady_phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 2*pi*A*(1 - np.cos(2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(pi*Y) + 1;

class mms_poly():
	def __init__(self, dt):
		self.name = 'mms_poly';
		self.X0 = [0., 1.];
		self.X1 = [0., 1.];
		self.T = dt;
		self.mapping_parms = (0.,);
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 1.0;
		self.P_ambient = 0.0;
		self.gamma = 2.;
		self.A = 0.05;
		self.omega = 2*np.pi;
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

	def pi_x_sourceFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		# return -A*omega**2*np.sin(omega*t);
		# Poly bubble
		return A*(2097152*A*X**2*Y**2*(X - 1)*(2*X - 1)*(Y - 1)**2*(6*X**3*Y**2*np.sin(omega*t)**2 - 6*X**3*Y*np.sin(omega*t)**2 + X**3*np.sin(omega*t)**2 - 4*X**2*Y**3*np.cos(omega*t) + 4*X**2*Y**3 - 12*X**2*Y**2*np.sin(omega*t)**2 + 6*X**2*Y**2*np.cos(omega*t) - 6*X**2*Y**2 + 12*X**2*Y*np.sin(omega*t)**2 - 2*X**2*Y*np.cos(omega*t) + 2*X**2*Y - 2*X**2*np.sin(omega*t)**2 + 6*X*Y**3*np.cos(omega*t) - 6*X*Y**3 + 6*X*Y**2*np.sin(omega*t)**2 - 9*X*Y**2*np.cos(omega*t) + 9*X*Y**2 - 6*X*Y*np.sin(omega*t)**2 + 3*X*Y*np.cos(omega*t) - 3*X*Y + X*np.sin(omega*t)**2 - 2*Y**3*np.cos(omega*t) + 2*Y**3 + 3*Y**2*np.cos(omega*t) - 3*Y**2 - Y*np.cos(omega*t) + Y)*np.sin(omega*t)**2 - 1024*Y*(512*A*X**2*Y**2*(X - 1)**2*(Y - 1)*(np.cos(2*omega*t) - 1) + 512*A*X**2*Y*(X - 1)**2*(Y - 1)**2*(np.cos(2*omega*t) - 1) - 1)*(-16*X**3*Y**2*np.sin(omega*t)**2 + 24*X**3*Y*np.sin(omega*t)**2 - 8*X**3*np.sin(omega*t)**2 + 6*X**2*Y**3*np.cos(omega*t) - 6*X**2*Y**3 + 24*X**2*Y**2*np.sin(omega*t)**2 - 12*X**2*Y**2*np.cos(omega*t) + 12*X**2*Y**2 - 36*X**2*Y*np.sin(omega*t)**2 + 6*X**2*Y*np.cos(omega*t) - 6*X**2*Y + 12*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 8*X*Y**2*np.sin(omega*t)**2 + 12*X*Y**2*np.cos(omega*t) - 12*X*Y**2 + 12*X*Y*np.sin(omega*t)**2 - 6*X*Y*np.cos(omega*t) + 6*X*Y - 4*X*np.sin(omega*t)**2 + Y**3*np.cos(omega*t) - Y**3 - 2*Y**2*np.cos(omega*t) + 2*Y**2 + Y*np.cos(omega*t) - Y) + omega**2*(256*X**2*Y**2*(X - 1)**2*(Y - 1)**2 + 1)*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3*np.cos(omega*t))/(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3;
		# Asymmetric bubble 
		# return A*(16*pi**3*A*(np.cos(2*omega*t) - 1)*(48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X) - 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) + 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X) - 32*np.sin(pi*X)*np.sin(pi*Y)**4*np.sin(omega*t)**2 + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2 - 4*np.sin(pi*X)*np.sin(omega*t)**2 + np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y))*np.sin(pi*X)**2*np.sin(2*pi*Y)**2*np.cos(pi*X) + omega**2*(np.sin(pi*X)**2*np.sin(pi*Y)**2 + 1)*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3*np.cos(omega*t) - 4*pi**2*(4*pi*A*(np.cos(2*omega*t) - 1)*np.sin(pi*X)**2*np.sin(2*pi*Y)*np.cos(2*pi*Y) - 1)*(64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) - 64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) + 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 2*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(omega*t) + 2*np.sin(pi*X)**2*np.sin(pi*Y) + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 16*np.sin(pi*X)*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) + np.sin(pi*Y)*np.cos(omega*t) - np.sin(pi*Y))*np.sin(pi*Y))/(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3;
		# sin bubble 
		# return A*(-2*pi**3*A*(np.cos(2*omega*t) - 1)*(4*np.sin(pi*(X + 2*Y)) - np.sin(-pi*X + 2*pi*Y + omega*t) + np.sin(-pi*X + 2*pi*Y + 2*omega*t) + np.sin(pi*X - 2*pi*Y + omega*t) - np.sin(pi*X - 2*pi*Y + 2*omega*t) - np.sin(pi*X + 2*pi*Y - 2*omega*t) - np.sin(pi*X + 2*pi*Y - omega*t)- np.sin(pi*X + 2*pi*Y + omega*t) - np.sin(pi*X + 2*pi*Y + 2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*X) + omega**2*(np.sin(pi*X)**2*np.sin(pi*Y)**2 + 1)*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3*np.cos(omega*t) - pi**2*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) + 1)*(4*np.sin(pi*(2*X + Y)) - np.sin(-2*pi*X + pi*Y + omega*t) + np.sin(-2*pi*X + pi*Y + 2*omega*t) + np.sin(2*pi*X - pi*Y + omega*t) - np.sin(2*pi*X - pi*Y + 2*omega*t) - np.sin(2*pi*X + pi*Y - 2*omega*t) - np.sin(2*pi*X + pi*Y - omega*t) - np.sin(2*pi*X + pi*Y + omega*t) - np.sin(2*pi*X + pi*Y + 2*omega*t))*np.sin(pi*Y))/(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t)+ 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3;

	def pi_y_sourceFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		# return A*omega**2*np.cos(omega*t)/2;
		# Poly bubble
		return A*(1048576*A*X**2*Y**2*(X - 1)**2*(Y - 1)*(2*Y - 1)*(np.cos(omega*t) - 1)*(-16*X**3*Y**2*np.sin(omega*t)**2 + 24*X**3*Y*np.sin(omega*t)**2 - 8*X**3*np.sin(omega*t)**2 + 6*X**2*Y**3*np.cos(omega*t) - 6*X**2*Y**3 + 24*X**2*Y**2*np.sin(omega*t)**2 - 12*X**2*Y**2*np.cos(omega*t) + 12*X**2*Y**2 - 36*X**2*Y*np.sin(omega*t)**2 + 6*X**2*Y*np.cos(omega*t) - 6*X**2*Y + 12*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 8*X*Y**2*np.sin(omega*t)**2 + 12*X*Y**2*np.cos(omega*t) - 12*X*Y**2 + 12*X*Y*np.sin(omega*t)**2 - 6*X*Y*np.cos(omega*t) + 6*X*Y - 4*X*np.sin(omega*t)**2 + Y**3*np.cos(omega*t) - Y**3 - 2*Y**2*np.cos(omega*t) + 2*Y**2 + Y*np.cos(omega*t) - Y) - 4096*X*(512*A*X**2*Y**2*(X - 1)*(Y - 1)**2*(np.cos(omega*t) - 1) + 512*A*X*Y**2*(X - 1)**2*(Y - 1)**2*(np.cos(omega*t) - 1) - 1)*(-6*X**3*Y**2*np.sin(omega*t)**2 + 6*X**3*Y*np.sin(omega*t)**2 - X**3*np.sin(omega*t)**2 + 4*X**2*Y**3*np.cos(omega*t) - 4*X**2*Y**3 + 12*X**2*Y**2*np.sin(omega*t)**2 - 6*X**2*Y**2*np.cos(omega*t) + 6*X**2*Y**2 - 12*X**2*Y*np.sin(omega*t)**2 + 2*X**2*Y*np.cos(omega*t) - 2*X**2*Y + 2*X**2*np.sin(omega*t)**2 - 6*X*Y**3*np.cos(omega*t) + 6*X*Y**3 - 6*X*Y**2*np.sin(omega*t)**2 + 9*X*Y**2*np.cos(omega*t) - 9*X*Y**2 + 6*X*Y*np.sin(omega*t)**2 - 3*X*Y*np.cos(omega*t) + 3*X*Y - X*np.sin(omega*t)**2 + 2*Y**3*np.cos(omega*t) - 2*Y**3 - 3*Y**2*np.cos(omega*t) + 3*Y**2 + Y*np.cos(omega*t) - Y) + omega**2*(2048*X**2*Y**2*(X - 1)**2*(Y - 1)**2*np.cos(2*omega*t) + np.cos(omega*t))*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3)/(2*(2048*A*X**4*Y**3*np.sin(omega*t)**2 - 3072*A*X**4*Y**2*np.sin(omega*t)**2 + 1024*A*X**4*Y*np.sin(omega*t)**2 - 1024*A*X**3*Y**4*np.cos(omega*t) + 1024*A*X**3*Y**4 - 4096*A*X**3*Y**3*np.sin(omega*t)**2 + 2048*A*X**3*Y**3*np.cos(omega*t) - 2048*A*X**3*Y**3 + 6144*A*X**3*Y**2*np.sin(omega*t)**2 - 1024*A*X**3*Y**2*np.cos(omega*t) + 1024*A*X**3*Y**2 - 2048*A*X**3*Y*np.sin(omega*t)**2 + 1536*A*X**2*Y**4*np.cos(omega*t) - 1536*A*X**2*Y**4 + 2048*A*X**2*Y**3*np.sin(omega*t)**2 - 3072*A*X**2*Y**3*np.cos(omega*t) + 3072*A*X**2*Y**3 - 3072*A*X**2*Y**2*np.sin(omega*t)**2 + 1536*A*X**2*Y**2*np.cos(omega*t) - 1536*A*X**2*Y**2 + 1024*A*X**2*Y*np.sin(omega*t)**2 - 512*A*X*Y**4*np.cos(omega*t) + 512*A*X*Y**4 + 1024*A*X*Y**3*np.cos(omega*t) - 1024*A*X*Y**3 - 512*A*X*Y**2*np.cos(omega*t) + 512*A*X*Y**2 + 1)**3);
		# Asymmetric bubble
		# return A*(16*pi**3*A*(np.cos(omega*t) - 1)*(64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) - 64*pi*A*np.sin(pi*X)**4*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y)*np.cos(omega*t) + 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*Y) - 2*np.sin(pi*X)**2*np.sin(pi*Y)*np.cos(omega*t) + 2*np.sin(pi*X)**2*np.sin(pi*Y) + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 16*np.sin(pi*X)*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) + np.sin(pi*Y)*np.cos(omega*t) - np.sin(pi*Y))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*Y) + omega**2*(8*np.sin(pi*X)**2*np.sin(2*pi*Y)**2*np.cos(2*omega*t) + np.cos(omega*t))*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3 - 16*pi**2*(2*pi*A*(np.cos(omega*t) - 1)*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) - 1)*(48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) - 48*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**6*np.sin(omega*t)**2*np.cos(pi*X) - 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(omega*t) + 40*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**4*np.sin(omega*t)**2*np.cos(pi*X) - 32*np.sin(pi*X)*np.sin(pi*Y)**4*np.sin(omega*t)**2 + 32*np.sin(pi*X)*np.sin(pi*Y)**2*np.sin(omega*t)**2 - 4*np.sin(pi*X)*np.sin(omega*t)**2 + np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - np.sin(pi*Y)*np.cos(pi*X)*np.cos(pi*Y))*np.sin(pi*X))/(2*(32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y)*np.cos(omega*t) - 32*pi**2*A**2*np.sin(pi*X)**3*np.sin(pi*Y)**5*np.sin(omega*t)**2*np.cos(pi*X)*np.cos(pi*Y) - 32*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)**3*np.sin(omega*t)**2*np.cos(pi*Y) + 16*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3);
		# sin bubble
		# return A*(-4*pi**3*A*(np.cos(omega*t) - 1)*(4*np.sin(pi*(2*X + Y)) - np.sin(-2*pi*X + pi*Y + omega*t) + np.sin(-2*pi*X + pi*Y + 2*omega*t) + np.sin(2*pi*X - pi*Y + omega*t) - np.sin(2*pi*X - pi*Y + 2*omega*t) - np.sin(2*pi*X + pi*Y - 2*omega*t) - np.sin(2*pi*X + pi*Y - omega*t) - np.sin(2*pi*X + pi*Y + omega*t) - np.sin(2*pi*X + pi*Y + 2*omega*t))*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(pi*Y) + omega**2*(8*np.sin(pi*X)**2*np.sin(pi*Y)**2*np.cos(2*omega*t) + np.cos(omega*t))*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3 + 2*pi**2*(2*pi*A*(np.cos(omega*t) - 1)*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) - 1)*(4*np.sin(pi*(X + 2*Y)) - np.sin(-pi*X + 2*pi*Y + omega*t) + np.sin(-pi*X + 2*pi*Y + 2*omega*t) + np.sin(pi*X - 2*pi*Y + omega*t) - np.sin(pi*X - 2*pi*Y + 2*omega*t) - np.sin(pi*X + 2*pi*Y - 2*omega*t) - np.sin(pi*X + 2*pi*Y - omega*t) - np.sin(pi*X + 2*pi*Y + omega*t) - np.sin(pi*X + 2*pi*Y + 2*omega*t))*np.sin(pi*X))/(2*(4*pi*A*np.sin(pi*X)**2*np.sin(pi*Y)*np.sin(omega*t)**2*np.cos(pi*Y) - 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X)*np.cos(omega*t) + 2*pi*A*np.sin(pi*X)*np.sin(pi*Y)**2*np.cos(pi*X) + 1)**3);

	def phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - X)**2*(1 - Y)**2*(1 - np.cos(omega*t)) + A*(1 - np.cos(omega*t)) + X;

	def phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - X)**2*(1 - Y)**2*(1 - np.cos(2*omega*t)) + A*(1 - np.cos(omega*t))/2 + Y;

	def u_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*omega*(1 - X)**2*(1 - Y)**2*np.sin(omega*t) + A*omega*np.sin(omega*t);

	def u_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 512*A*X**2*Y**2*omega*(1 - X)**2*(1 - Y)**2*np.sin(2*omega*t) + A*omega*np.sin(omega*t)/2;

	def gradx_phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - Y)**2*(1 - np.cos(omega*t))*(2*X - 2) + 512*A*X*Y**2*(1 - X)**2*(1 - Y)**2*(1 - np.cos(omega*t)) + 1;

	def grady_phi_x_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - X)**2*(1 - np.cos(omega*t))*(2*Y - 2) + 512*A*X**2*Y*(1 - X)**2*(1 - Y)**2*(1 - np.cos(omega*t));

	def gradx_phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - Y)**2*(1 - np.cos(2*omega*t))*(2*X - 2) + 512*A*X*Y**2*(1 - X)**2*(1 - Y)**2*(1 - np.cos(2*omega*t));

	def grady_phi_y_exactFunc(self, X, Y, t):
		A = self.A;
		pi = np.pi;
		omega = self.omega;
		return 256*A*X**2*Y**2*(1 - X)**2*(1 - np.cos(2*omega*t))*(2*Y - 2) + 512*A*X**2*Y*(1 - X)**2*(1 - Y)**2*(1 - np.cos(2*omega*t)) + 1;



# class test():
# 	def __init__(self):
# 		self
	# r_in = 0.1;
	# r_out = 2.0;
	# deformation = 0.;
	# mapping_parms = ();
	# Fx_L = lambda y_hat: np.zeros_like(y_hat);
	# Fy_L = lambda y_hat: r_out*(y_hat) + r_in;
	# Fx_R = lambda y_hat: r_out*(y_hat) + r_in;
	# Fy_R = lambda y_hat: np.zeros_like(y_hat);
	# Fx_B = lambda x_hat: r_in*(np.sin(0.5*np.pi*x_hat));
	# Fy_B = lambda x_hat: r_in*np.cos(0.5*np.pi*x_hat);
	# Fx_T = lambda x_hat: (r_out + r_in)*(np.sin(0.5*np.pi*x_hat));
	# Fy_T = lambda x_hat: (r_out + r_in)*np.cos(0.5*np.pi*x_hat);

	# dFx_L = lambda y_hat: np.zeros_like(y_hat);
	# dFy_L = lambda y_hat: r_out*np.ones_like(y_hat);
	# dFx_R = lambda y_hat: r_out*np.ones_like(y_hat);
	# dFy_R = lambda y_hat: np.zeros_like(y_hat);
	# dFx_B = lambda x_hat: r_in*(0.5*np.pi*np.cos(0.5*np.pi*x_hat));
	# dFy_B = lambda x_hat: -r_in*0.5*np.pi*np.sin(0.5*np.pi*x_hat);
	# dFx_T = lambda x_hat: (r_out + r_in)*(0.5*np.pi*np.cos(0.5*np.pi*x_hat));
	# dFy_T = lambda x_hat: -(r_out + r_in)*0.5*np.pi*np.sin(0.5*np.pi*x_hat);

	# def Phi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	# 	q = T*(1 + tau)/2;
	# 	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	# 	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	# 	x = (1 - s)*Fx_B(r) + s*Fx_T(r) + (1 - r)*Fx_L(s) + r*Fx_R(s) - (r*s*Fx_T(1) + r*(1 - s)*Fx_B(1) + s*(1 - r)*Fx_T(0) + (1 - r)*(1 - s)*Fx_B(0));
	# 	y = (1 - s)*Fy_B(r) + s*Fy_T(r) + (1 - r)*Fy_L(s) + r*Fy_R(s) - (r*s*Fy_T(1) + r*(1 - s)*Fy_B(1) + s*(1 - r)*Fy_T(0) + (1 - r)*(1 - s)*Fy_B(0));
	# 	t = q;
	# 	return x, y, t;

	# def dPhi(xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
	# 	q = T*(1 + tau)/2;
	# 	r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
	# 	s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
	# 	dx_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFx_B(r) + s*dFx_T(r) + (-1)*Fx_L(s) + 1*Fx_R(s) - (1*s*Fx_T(1) + 1*(1 - s)*Fx_B(1) + s*(-1)*Fx_T(0) + (-1)*(1 - s)*Fx_B(0)));
	# 	dx_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fx_B(r) + 1*Fx_T(r) + (1 - r)*dFx_L(s) + r*dFx_R(s) - (r*1*Fx_T(1) + r*(-1)*Fx_B(1) + 1*(1 - r)*Fx_T(0) + (1 - r)*(-1)*Fx_B(0)));
	# 	dy_xi = ((X0[1] - X0[0])/Kx)/2*((1 - s)*dFy_B(r) + s*dFy_T(r) + (-1)*Fy_L(s) + 1*Fy_R(s) - (1*s*Fy_T(1) + 1*(1 - s)*Fy_B(1) + s*(-1)*Fy_T(0) + (-1)*(1 - s)*Fy_B(0)));
	# 	dy_eta = ((X1[1] - X1[0])/Ky)/2*((-1)*Fy_B(r) + 1*Fy_T(r) + (1 - r)*dFy_L(s) + r*dFy_R(s) - (r*1*Fy_T(1) + r*(-1)*Fy_B(1) + 1*(1 - r)*Fy_T(0) + (1 - r)*(-1)*Fy_B(0)));
	# 	dt_tau = T/2*(q**0);
	# 	return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

			
