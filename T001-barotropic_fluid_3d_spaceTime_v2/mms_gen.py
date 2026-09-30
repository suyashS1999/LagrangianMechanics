"""
Manufactured solution for the 2D Lagrangian barotropic flow equations

    d(pi_i)/dt - d(P_ij)/dX_j = f_i
    pi_i  = rho0 * d(phi_i)/dt
    P_ij  = -P_W(J) * J * F^{-T}_ij
    F_ij  = d(phi_i)/dX_j

on the reference domain Omega_0 = [0,1]^2, with P . N = 0 on dOmega_0 for all t.

Construction:  phi = X + c(t) + g_i(t) b_i(X)
  - b_i and grad(b_i) vanish on the whole boundary  ->  F = I, J = 1 there
  - P_W(1) = 0 (zero pressure at reference density) ->  P = 0 there
  - c(t) is a rigid translation, so the boundary actually moves
"""
import sympy as sp

X, Y, t = sp.symbols("X Y t", real=True)
A, w = sp.symbols("A omega", positive=True)
pi_ = sp.pi

# Bubble functions: value AND gradient vanish on the boundary of [0,1]^2
# b1 = sp.sin(pi_ * X) ** 2 * sp.sin(pi_ * Y) ** 2
# b2 = sp.sin(pi_ * X) ** 2 * sp.sin(2 * pi_ * Y) ** 2
b = 256 * X**2 * (1 - X)**2 * Y**2 * (1 - Y)**2   # max value 1 at (1/2, 1/2)
# b = sp.sin(pi_ * X) ** 2 * sp.sin(pi_ * Y) ** 2   # max value 1 at (1/2, 1/2)
b1 = b
b2 = b

# Time amplitudes and rigid translation
g1 = A * (1 - sp.cos(w * t))
g2 = A * (1 - sp.cos(2 * w * t))
c1 = A * (1 - sp.cos(w * t))
c2 = sp.Rational(1, 2) * A * (1 - sp.cos(w * t))

# Barotropic EOS in terms of J = rho0/rho; must satisfy P_W(1) = 0.
# Linear: p = K (rho/rho0 - 1) = K (1/J - 1). Replace with your own.
def P_W(J):
    return (1 / J**2 - 1)

# ---------------------------------------------------------------------------
phi = sp.Matrix([X + c1 + g1 * b1, Y + c2 + g2 * b2])
F = phi.jacobian([X, Y])
J = F.det()
cofF = sp.Matrix([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]])  # = J F^{-T}
P = -P_W(J) * cofF
mom = phi.diff(t)

divP = sp.Matrix([P[i, 0].diff(X) + P[i, 1].diff(Y) for i in range(2)])
f = sp.simplify(mom.diff(t) - divP)

# --- Check: traction P.N vanishes on all four edges ------------------------
edges = {"X=0": ({X: 0}, [-1, 0]), "X=1": ({X: 1}, [1, 0]),
         "Y=0": ({Y: 0}, [0, -1]), "Y=1": ({Y: 1}, [0, 1])}
for name, (sub, N) in edges.items():
    tr = sp.simplify((P * sp.Matrix(N)).subs(sub))
    print(f"traction on {name}: {list(tr)}")

# --- Numerical callables for the solver -----------------------------------
# args = (X, Y, t, A, w)
# phi_fn = sp.lambdify(args, phi, "numpy")
# mom_fn = sp.lambdify(args, mom, "numpy")
# P_fn = sp.lambdify(args, P, "numpy")
# f_fn = sp.lambdify(args, f, "numpy")

if __name__ == "__main__":
    print("\nphi =", phi)
    print("\npi =", mom)
    print("\nF =", F)
    print("\nforcing f_1 =", f[0])
    print("\nforcing f_2 =", f[1])
    # Minimum J over the domain/time for a sample amplitude (should stay > 0)
    # import numpy as np
    # J_fn = sp.lambdify(args, J, "numpy")
    # xs = np.linspace(0, 1, 201)
    # XX, YY = np.meshgrid(xs, xs)
    # Jmin = min(J_fn(XX, YY, tt, 0.05, 2 * np.pi).min()
    #            for tt in np.linspace(0, 1, 101))
    # print(f"\nmin J for A=0.05: {Jmin:.4f}")