function [u, out] = safety_filter(x, a_q, w, C, P_mg, use_w)
%SAFETY_FILTER  Project the quantum policy action onto the CLF safe set.
%
%   [u,out] = safety_filter(x, a_q, w, C, P_mg, use_w)
%
%   By default (use_w = false) the enforced constraint is DISTURBANCE-FREE,
%       L_v u + phi <= 0,   L_v = 2x'PB,   phi = 2x'PAx + c0 V(x),
%   so the controller needs no measurement or estimate of w. The disturbance is
%   handled analytically in Theorem 1 through Young's inequality. This is both
%   more realistic and much tighter: including sigma*||w||^2 on the right-hand
%   side made the constraint so slack that the filter engaged on under 1% of
%   samples and did no useful work.
%
%   Setting use_w = true restores the disturbance-aware form, retained for the
%   ablation study.
%
%   The problem has a single inequality plus a box. Without the box it is a
%   half-space projection with the closed form
%       u = a_q - max(0,(L_v a_q + phi))/||L_v||^2 * L_v'.
%   With the box, clipping that projection is not optimal and can destroy
%   feasibility, so the exact solution is recovered from the scalar dual
%       u(mu) = sat(a_q - mu L_v'),   g(mu) = L_v u(mu) + phi,
%   with g non-increasing; bisection finds the smallest mu >= 0 with g <= 0.

if nargin < 6 || isempty(use_w), use_w = false; end

x = x(:);  a_q = a_q(:);  w = w(:);
A = P_mg.A;  B = P_mg.B;  E = P_mg.E;
umin = P_mg.umin(:);  umax = P_mg.umax(:);

V  = x'*C.P*x;
Lv = 2*(x'*C.P*B);

if use_w
    phi = 2*(x'*C.P*(A*x + E*w)) + C.c*V - C.sigma*(w'*w);
else
    phi = 2*(x'*C.P*(A*x)) + C.c0*V;
end

out.V      = V;
out.Vdot_b = -C.c*V + C.sigma*(w'*w);

nrm2 = Lv*Lv';
if nrm2 < 1e-14
    u = min(max(a_q,umin),umax);
    out.active = false;  out.lambda = 0;  out.g = phi;
    out.feasible = (phi <= 1e-9);  out.corr = 0;
    return;
end

g = @(mu) Lv*min(max(a_q - mu*Lv', umin), umax) + phi;

g0 = g(0);
if g0 <= 0
    u = min(max(a_q,umin),umax);
    out.active = false;  out.lambda = 0;  out.g = g0;
    out.feasible = true;  out.corr = norm(u-a_q);
    return;
end

mu_hi = max(1, 2*g0/nrm2);
for k = 1:60
    if g(mu_hi) <= 0, break; end
    mu_hi = mu_hi*2;
end

if g(mu_hi) > 0
    u = min(max(a_q - mu_hi*Lv', umin), umax);
    out.active = true;  out.lambda = mu_hi;  out.g = g(mu_hi);
    out.feasible = false;  out.corr = norm(u-a_q);
    return;
end

lo = 0;  hi = mu_hi;
for k = 1:60
    mid = 0.5*(lo+hi);
    if g(mid) > 0, lo = mid; else, hi = mid; end
    if hi-lo < 1e-14*max(1,hi), break; end
end
mu = hi;

u = min(max(a_q - mu*Lv', umin), umax);
out.active   = true;
out.lambda   = mu;
out.g        = Lv*u + phi;
out.feasible = out.g <= 1e-9;
out.corr     = norm(u-a_q);
end
