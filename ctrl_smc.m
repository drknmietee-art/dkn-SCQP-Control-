function [u, cs] = ctrl_smc(x, cs, P)
%CTRL_SMC  Multi-input sliding mode control with equivalent control.
%
%   The previous single-surface reaching-law-only design was a straw man: it
%   scored ITAE 131 against 0.55 for FOPID, which no reviewer would accept as a
%   fair robust-control baseline. This version uses the standard multi-input
%   formulation with the sliding surface taken from the same Riccati solution
%   used elsewhere in the paper,
%
%       s     = B'P x                            (nu x 1)
%       u_eq  = -(B'PB)^{-1} B'P A x             (equivalent control)
%       u     = u_eq - (B'PB)^{-1} ( k1 s + k2 sat(s/phi) )
%
%   B'PB is positive definite because B has full column rank and P > 0, so the
%   inverse always exists. The boundary layer sat(.) suppresses chattering.
%   cs.Minv, cs.Ceq are precomputed once by the constructor.

s  = cs.C*x;
sa = max(min(s/cs.phi, 1), -1);
u  = -cs.Minv*(cs.Ceq*x + cs.k(1)*s + cs.k(2)*sa);
u  = min(max(u, P.umin(:)), P.umax(:));
end
