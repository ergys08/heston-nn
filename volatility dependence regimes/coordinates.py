"""Exact moment diagnostics and inversion of the derived regime coordinates."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class VarianceMoments:
    EY: float
    VY: float
    EJ: float
    VJ: float
    CYJ: float
    CMY: float
    CMJ: float


def variance_moments(a, b, c):
    """Moments at s=1, with deterministic Y(0)=c and M=int sqrt(Y)dBv."""
    if not all(math.isfinite(x) and x > 0 for x in (a, b, c)):
        raise ValueError("a, b, c must be finite and positive")
    xi = math.sqrt(2*a*b)
    # 1, EY, VarY, Cov(Y,J), VarJ, Cov(M,Y), Cov(M,J)
    Q = np.zeros((7, 7))
    Q[1, 0], Q[1, 1] = a, -a
    Q[2, 1], Q[2, 2] = xi**2, -2*a
    Q[3, 2], Q[3, 3] = 1, -a
    Q[4, 3] = 2
    Q[5, 1], Q[5, 5] = xi, -a
    Q[6, 5] = 1
    z = expm(Q) @ np.array([1., c, 0., 0., 0., 0., 0.])
    ej = 1+(c-1)*(-math.expm1(-a))/a
    if not np.all(np.isfinite(z)) or min(ej, z[2], z[4]) <= 0:
        raise ArithmeticError("Invalid variance moments")
    return VarianceMoments(z[1], z[2], ej, z[4], z[3], z[5], z[6])


def b_for_eta(a, c, eta):
    """Var(J) is linear in b; E[J] does not depend on b."""
    if not math.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be positive")
    m = variance_moments(a, 1., c)
    return eta*m.EJ**2/m.VJ


def dependence(m, d, rho):
    """Exact untruncated distribution diagnostics. No Monte Carlo."""
    if not math.isfinite(d) or d < 0 or not math.isfinite(rho) or abs(rho) > 1:
        raise ValueError("Require d>=0 and |rho|<=1")
    h = math.sqrt(d)/2
    locvar = rho*rho*m.EJ+h*h*m.VJ-2*h*rho*m.CMJ
    independent = (1-rho*rho)*m.EJ
    vr = locvar+independent
    if not math.isfinite(vr) or vr <= 0 or locvar < -1e-12*max(1.,vr):
        raise ArithmeticError("Invalid conditional-mean variance")
    return dict(eta=m.VJ/m.EJ**2, C_loc=float(np.clip(locvar/vr, 0, 1)),
                mean_J=m.EJ, var_J=m.VJ, mean_Y=m.EY, var_Y=m.VY,
                cov_YJ=m.CYJ, cov_MJ=m.CMJ, var_R=vr,
                location_variance=locvar, independent_variance=independent,
                corr_R_Y=(rho*m.CMY-h*m.CYJ)/math.sqrt(vr*m.VY),
                corr_R_J=(rho*m.CMJ-h*m.VJ)/math.sqrt(vr*m.VJ),
                stochastic_drift_strength=h*math.sqrt(m.VJ/m.EJ))


def rho_for_location(m, d, target, max_abs_rho=.999):
    """Return lower/upper roots of C_loc(rho)=target, or NaN if unavailable.

    Labels refer to numerical root ordering, not to leverage sign.
    At finite d both roots can be positive. Do not clip infeasible roots.
    """
    if not 0 <= target < 1 or not 0 < max_abs_rho < 1 or d < 0:
        raise ValueError("Require 0<=target<1, 0<max_abs_rho<1, d>=0")
    A = d*m.VJ/(4*m.EJ)
    B = math.sqrt(d)*m.CMJ/m.EJ
    # 1-rho^2=(1-C_loc)*(1+A-B*rho)
    p = -(1-target)*B
    q = (1-target)*(1+A)-1
    discriminant = p*p-4*q
    if discriminant < -1e-13:
        return (math.nan, math.nan)
    root = math.sqrt(max(0.,discriminant))
    candidates = ((-p-root)/2, (-p+root)/2)
    result = []
    for r in candidates:
        if abs(r) > max_abs_rho+1e-12:
            result.append(math.nan)
        else:
            r = float(np.clip(r,-max_abs_rho,max_abs_rho))
            value = dependence(m,d,r)["C_loc"]
            if abs(value-target) > 1e-9:
                raise ArithmeticError("Location-coordinate inversion failed")
            result.append(r)
    return tuple(result)
