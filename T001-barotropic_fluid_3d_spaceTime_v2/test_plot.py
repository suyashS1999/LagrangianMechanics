import numpy as np
import matplotlib.pyplot as plt
plt.style.use('./pltStyle.mplstyle')
from numeriX.mimeticMachinery import gaussLobatto
from mpltools import annotation

data_file = './T001-barotropic_fluid_3d_spaceTime_v2/data/mms/convergence_errors_pre_p_hiDOP35.bak.txt';
n_fit_pts = 5;   # finest-mesh points used to estimate each curve's asymptotic slope

# ==========================================================================
# Load the batch_convergence.py output, keeping only converged ('ok') runs
# ==========================================================================
p_xy_all, N_all, h_all, error_all = [], [], [], [];
with open(data_file, 'r') as f:
	for line in f:
		line = line.strip();
		if not line or line.startswith('#'):
			continue;
		parts = line.split();
		if parts[-1] != 'ok':
			continue;
		p_xy_all.append(int(parts[0]));
		N_all.append(int(parts[2]));
		# gll = gaussLobatto().gllNodes(int(parts[0]) + 1);
		# x = 0.5*(1 + gll)*1/int(parts[2]);
		# y = 0.5*(1 + gll)*1/int(parts[2]);
		# t = 0.5*(1 + gll)*1/(10*int(parts[2]));
		# h_all.append((np.mean((x[1:] - x[:-1]))*np.mean(y[1:] - y[:-1])*np.mean(t[1:] - t[:-1]))**(1/3));
		h_all.append(float(parts[5]));
		error_all.append(float(parts[7])/int(parts[4]));

p_xy_all = np.array(p_xy_all);
N_all = np.array(N_all);
h_all = np.array(h_all);
error_all = np.array(error_all);

# Spectral element resolution scales with the number of DOFs per element
# (~ p + 1), so the effective mesh size h/p -- not the raw element size h --
# is the right measure for comparing convergence rates across polynomial
# degrees on a common axis.
h_eff_all = (1/(10*(N_all*(p_xy_all + 1))**3))**(1/3); #((1/(N_all)**3*1/(10)))**1/3;

# ==========================================================================
# Slope-indicator triangle
# ==========================================================================

# ==========================================================================
# Plot error vs. degree-adjusted mesh size, one curve per polynomial degree,
# with a fitted-slope triangle alongside each
# ==========================================================================
fig = plt.figure();
ax = fig.add_subplot(111);

degrees = sorted(set(p_xy_all.tolist()));

for i, p in enumerate(degrees):
	mask = p_xy_all == p;
	h_p = h_eff_all[mask];
	e_p = error_all[mask];

	order = np.argsort(h_p);
	h_p = h_p[order];
	e_p = e_p[order];

	color = 'C%d'%i;
	ax.loglog(1/h_p, e_p, marker = 'o', color = color, label = r'$p = %d$'%p);

	n_fit = min(n_fit_pts, h_p.size);
	if n_fit >= 2:
		slope, _ = np.polyfit(np.log10(1/h_p[:n_fit]), np.log10(e_p[:n_fit]), 1);
		annotation.slope_marker((1/h_p[4]*1.05, e_p[4]), (round(slope, 0), 1), ax = ax, invert = False);
		
ax.set_xlabel(r'$\displaystyle \frac{1}{(h_x h_y h_t)^{1/3}}$');
ax.set_ylabel(r'$\lVert {\varphi} - {\varphi}_{exact} \rVert_{H^1(\Omega \times \mathcal{T})}$');
ax.grid(True);
ax.minorticks_on();
ax.grid(True, which = 'minor', color = '#999999', linestyle = '-', alpha = 0.2);
ax.tick_params(axis = 'both', which = 'minor', labelsize = 10);
ax.legend(bbox_to_anchor = (0., 1.01, 1., .102), loc = 'lower left',
					ncol = 4, mode = 'expand', borderaxespad = 0.);
fig.savefig('./T001-barotropic_fluid_3d_spaceTime_v2/data/mms/convergence.pdf')
plt.show();
