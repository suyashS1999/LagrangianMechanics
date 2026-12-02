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

class oscillating_cylinder():
	# Viscous barotropic fluid in an annulus around a cylinder, meshed with an
	# O-grid: xi -> angle (periodic, glued by Egamma0 via BC_L = BC_R = 'periodic'),
	# eta -> radius (eta = -1 on the cylinder, eta = +1 on the outer boundary).
	# The cylinder surface moves rigidly along a prescribed trajectory
	# (self.trajectory: translation, oscillation, or a spiral onto a clockwise
	# orbit about the domain centre). The outer boundary is a
	# natural (zero traction) boundary; the reference state is stress free
	# (P_ambient = 0 => P_W = P_ref*((rho0/J)^gamma - rho0^gamma)).
	def __init__(self):
		self.name = 'oscillating_cylinder';
		self.X0 = [0., 1.];		# angular coordinate as a fraction of a full turn
		self.X1 = [0., 1.];		# radial coordinate, mapped geometrically from R_in to R_out
		self.T = 5e-4;
		self.mapping_parms = ();
		self.R_in = 0.1;
		self.R_out = 4.0;
		self.A_x = -1.0;		# oscillation amplitude (in units of length, D = 1)
		self.A_y = 0.0;
		self.freq = 1.0;
		self.omega = 2*np.pi*self.freq;
		# Cylinder trajectory: 'translate' (x_c = A*t), 'oscillate' (x_c = A*(1 - cos(omega*t)))
		# or 'orbit' (start from rest moving left, curve upward, then settle on a clockwise
		# circle of radius R_c about the domain centre, see cylinder_displacement()).
		self.trajectory = 'orbit';
		self.R_c = 2.0;			# radius of the final orbit (closest approach to the outer boundary: R_out - R_c - R_in)
		self.orbit_omega = 1.0;	# orbital angular velocity, speed U = R_c*orbit_omega
		self.theta0 = 1.0;		# spiral rate: larger = more gradual turn from leftward to upward
		self.tau = 0.5;			# start-up time scale (the cylinder starts from rest)
		self.gravity_x = 0.;
		self.gravity_y = 0.;
		self.P_ref = 100.0;		# speed of sound c = sqrt(gamma*P_ref) ~ 11.8, Mach = A*omega/c ~ 0.02
		self.P_ambient = 0.0;
		self.gamma = 1.4;
		self.mu = 0.01;
		self.Lambda = 0.01;
		self.consistent_rho0 = True;	# rho0 = rho*det_J0: start exactly at rest despite the curved-mesh discrete Jacobian
		self.pressure_levels = np.linspace(0.97*self.P_ref, 1.03*self.P_ref, 25);
		self.quiver_scale = 2.0;
		self.BC_L_x = 'periodic';
		self.BC_R_x = 'periodic';
		self.BC_B_x = 'essential';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'periodic';
		self.BC_R_y = 'periodic';
		self.BC_B_y = 'essential';
		self.BC_T_y = 'natural';

	def _radius(self, s):
		return self.R_in*(self.R_out/self.R_in)**s;

	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		theta = -2*np.pi*r;		# clockwise in xi so that det(J) > 0 with eta pointing outward
		R = self._radius(s);
		x = R*np.cos(theta);
		y = R*np.sin(theta);
		t = q;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		q = T*(1 + tau)/2;
		r = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		s = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		theta = -2*np.pi*r;
		R = self._radius(s);
		dtheta_dxi = -2*np.pi*((X0[1] - X0[0])/Kx)/2;
		dR_deta = R*np.log(self.R_out/self.R_in)*((X1[1] - X1[0])/Ky)/2;
		dx_xi = -R*np.sin(theta)*dtheta_dxi;
		dx_eta = np.cos(theta)*dR_deta;
		dy_xi = R*np.cos(theta)*dtheta_dxi;
		dy_eta = np.sin(theta)*dR_deta;
		dt_tau = T/2*(q**0);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return np.ones_like(x);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def cylinder_displacement(self, t):
		if self.trajectory == 'translate':
			return self.A_x*t, self.A_y*t;
		if self.trajectory == 'oscillate':
			return self.A_x*(1 - np.cos(self.omega*t)), self.A_y*(1 - np.cos(self.omega*t));
		if self.trajectory == 'orbit':
			# x_c = r(theta)*(-cos(theta), sin(theta)): at theta = 0 (r = 0) the cylinder moves in -x,
			# turns upward as r grows and approaches a clockwise circle of radius R_c, r -> R_c.
			# theta'(0) = 0, so it starts from rest; the speed ramps up to R_c*orbit_omega over ~tau.
			theta = self.orbit_omega*(t - self.tau*(1 - np.exp(-t/self.tau)));
			r = self.R_c*(1 - np.exp(-theta/self.theta0));
			return -r*np.cos(theta), r*np.sin(theta);
		raise ValueError(f"unknown cylinder trajectory {self.trajectory!r}");

	# Essential BCs on the cylinder (eta = -1). Note the sign: the essential rows of
	# SEM3DspaceTime.Egamma0 carry (-1, +1) on (phi^k, phi^{k-1}), i.e. they impose
	# phi^{k-1} - phi^k = c, so c must be minus the displacement increment for the
	# cylinder to follow +cylinder_displacement(t).
	def u_x_B_Func(self, x, t):
		pos, _ = self.cylinder_displacement(t);
		u = pos[..., :-1] - pos[..., 1:];
		return u;

	def u_y_B_Func(self, x, t):
		_, pos = self.cylinder_displacement(t);
		u = pos[..., :-1] - pos[..., 1:];
		return u;

class waveTank():
	# Rectangular tank of (weakly compressible) water, depth h, under gravity, starting
	# in hydrostatic equilibrium. A wavemaker on the left wall generates a train of
	# small-amplitude, linear surface gravity waves of prescribed wavelength and
	# steepness ka on the free surface (top, zero gauge pressure).
	#
	# Hydrostatic start: the pressure of the solver is
	#   P_W = P_ambient(X) + P_ref*((rho0/J)^gamma - rho_mat^gamma),
	# i.e. P_ambient is the pressure in the reference configuration (a pre-stress). Here it
	# is the hydrostatic pressure P_ambientFunc(X, Y) = rho_w*g*(h - Y) with rho0 = rho_w
	# uniform and an undeformed reference mesh (J = 1), so the initial state is in exact
	# equilibrium: no start-up compression wave, the column does not "settle".
	#
	# Wavemaker (left wall, essential x, free slip in y), displacement of the wall
	#   'flap'  : x_L(y, t) = (y/h)*S(t)   hinged at the bottom (velocity profile closer to
	#                                       the deep-water exp(k y) decay)
	#   'piston': x_L(y, t) = S(t)
	# Prefer the piston: the wall particles slide along the wall (free slip in y) but the
	# essential BC fixes x by the reference height Y, so for the flap a particle that slides
	# up keeps the x of its original height instead of following the tilted flap (a small
	# inconsistency that seeded node-to-node surface noise near the paddle in tests).
	# with S(t) = A*r(t)*sin(omega*t) and the smooth start r(t) = sin^2(pi*t/(2*t_ramp))
	# for t < t_ramp (r = 1 after), so displacement, velocity and acceleration all start
	# from zero. omega follows from the linear dispersion relation
	# omega^2 = g*k*tanh(k*h), and the paddle amplitude A from the linear wavemaker
	# (Biesel) transfer function, so that the far-field wave amplitude is a = ka/k.
	# Bottom and right wall: free slip (no viscous boundary layer to resolve).
	def __init__(self, wavelength = 4.0, steepness = 0.1, paddle = 'piston', L = 16.0, h = 1.0, n_dt_per_period = 500, c0_factor = 10.0):
		self.name = 'waveTank';
		self.h = h;					# water depth
		self.L = L;					# tank length
		self.X0 = [0., self.L];
		self.X1 = [0., self.h];
		self.g = 1.0;
		self.rho_w = 1.0;
		self.wavelength = wavelength;	# default 4h: kh = pi/2, intermediate depth, c_g ~ 0.49 sqrt(g h)
		self.steepness = steepness;		# ka; 0.1 is still close to linear (a = 0.064 h for the defaults)
		self.paddle = paddle;			# 'piston' (default) or 'flap', see below
		self.k = 2*np.pi/self.wavelength;
		self.omega = np.sqrt(self.g*self.k*np.tanh(self.k*self.h));
		self.period = 2*np.pi/self.omega;
		self.a = self.steepness/self.k;							# target wave amplitude
		self.A = self.a/self.paddleTransfer();					# paddle amplitude (at the free surface)
		self.t_ramp = 2.0*self.period;
		# Slab time step. Accuracy for the waves alone needs ~period/40, but the pressure is
		# lagged in the fixed-point iteration of the solver, which only converges for an
		# acoustic CFL c0*dt/dx_min below ~1 (dx_min = smallest GLL node spacing, (1 - 1/sqrt(5))/2*h ~ 0.28h
		# for p = 3). E.g. p = 3: period/500 for 0.5 x 0.5 elements and wavelength 4 (c0 dt/dx_min
		# ~ 0.75); period/600 for 0.25 x 0.25 elements and wavelength 2 (~ 0.85); ~1.3 diverges.
		self.T = self.period/n_dt_per_period;
		self.nonlinear_tol = 1e-7;	# the default 1e-10 is below the round-off floor of the det J residual here
		self.mapping_parms = ();
		self.gravity_x = 0.;
		self.gravity_y = self.g;		# this solver's convention: gravity_y > 0 points in -y (cf. Reyleigh_Taylor_instab)
		# Weakly compressible water: Tait-like law, c0 = sqrt(gamma*P_ref/rho_w) = c0_factor*sqrt(g h).
		# c0_factor = 10 gives Mach ~ 0.004; 5 still keeps the compressibility correction to the
		# dispersion relation, ~ (omega h/c0)^2, below 1% and halves the acoustic CFL above.
		self.gamma = 7.0;
		self.c0_factor = c0_factor;
		self.c0 = c0_factor*np.sqrt(self.g*self.h);
		self.P_ref = self.rho_w*self.c0**2/self.gamma;
		self.P_ambient = 0.0;		# gauge pressure at the free surface (also the scalar fallback)
		self.mu = 1e-3;				# viscous wave damping rate ~ 2*nu*k^2 ~ 0.02
		self.Lambda = 0.05;			# second viscosity: damps acoustic modes, gravity waves are ~ divergence free
		self.u_mag_levels = np.linspace(0., 2.0*self.a*self.omega, 20);
		self.quiver_scale = 1.0;
		self.BC_L_x = 'essential';
		self.BC_R_x = 'essential';
		self.BC_B_x = 'natural';
		self.BC_T_x = 'natural';
		self.BC_L_y = 'natural';
		self.BC_R_y = 'natural';
		self.BC_B_y = 'essential';
		self.BC_T_y = 'natural';

	def paddleTransfer(self):
		# Linear wavemaker theory: wave amplitude a = (H/S)*A for a paddle amplitude A
		# (stroke S = 2A at the free surface), Dean & Dalrymple (1991), Sec. 6.
		kh = self.k*self.h;
		if self.paddle == 'piston':
			return 2*(np.cosh(2*kh) - 1)/(np.sinh(2*kh) + 2*kh);
		if self.paddle == 'flap':
			return 4*(np.sinh(kh)/kh)*(kh*np.sinh(kh) - np.cosh(kh) + 1)/(np.sinh(2*kh) + 2*kh);
		raise ValueError(f"unknown paddle type {self.paddle!r}");

	def Phi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		x = X0[0] + ((X0[1] - X0[0])/Kx)*(i + (xi + 1)/2);
		y = X1[0] + ((X1[1] - X1[0])/Ky)*(j + (eta + 1)/2);
		t = T*(1 + tau)/2;
		return x, y, t;

	def dPhi(self, xi, eta, tau, X0, X1, T, Kx, Ky, i, j):
		dx_xi = ((X0[1] - X0[0])/Kx)/2*np.ones_like(xi);
		dx_eta = np.zeros_like(xi);
		dy_xi = np.zeros_like(xi);
		dy_eta = ((X1[1] - X1[0])/Ky)/2*np.ones_like(xi);
		dt_tau = T/2*np.ones_like(xi);
		return dx_xi, dx_eta, dy_xi, dy_eta, dt_tau;

	def rho0Func(self, x, y):
		return self.rho_w*np.ones_like(x);

	def P_ambientFunc(self, x, y):
		# reference (hydrostatic) pressure as a function of the label
		return self.P_ambient + self.rho_w*self.g*(self.h - y);

	def pi_x0Func(self, x, y):
		return np.zeros_like(x);

	def pi_y0Func(self, x, y):
		return np.zeros_like(x);

	def paddle_displacement(self, y, t):
		r = np.where(t < self.t_ramp, np.sin(0.5*np.pi*np.minimum(t, self.t_ramp)/self.t_ramp)**2, 1.0);
		S = self.A*r*np.sin(self.omega*t);
		return S*(y/self.h) if self.paddle == 'flap' else S*np.ones_like(y);

	# Essential BCs: the rows of SEM3DspaceTime.Egamma0 impose phi^{k-1} - phi^k = c,
	# so c is minus the displacement increment (see oscillating_cylinder).
	def u_x_L_Func(self, y, t):
		pos = self.paddle_displacement(y, t);
		return pos[..., :-1] - pos[..., 1:];

	def u_x_R_Func(self, y, t):
		return np.zeros_like(t[..., 1:]);

	def u_y_B_Func(self, x, t):
		return np.zeros_like(t[..., 1:]);

	def surfaceElevation(self, x, t):
		# linear progressive wave far from the paddle (no ramp, no reflection), for comparison
		return self.a*np.cos(self.k*x - self.omega*t);
