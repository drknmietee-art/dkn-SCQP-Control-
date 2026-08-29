function [xn, aux] = plant_step(x, u, w, P, aux)
%PLANT_STEP  Advance the microgrid plant by one control period Ts.
%
%   [xn,aux] = plant_step(x,u,w,P,aux)
%
%   Zero-order hold on u and w over Ts, integrated with fixed-step RK4 using
%   P.nsub substeps of length P.h. Enforces actuator saturation and state-of-
%   charge limits, and accumulates the LTI-vs-nonlinear model mismatch used in
%   the ISS bound.
%
%   aux fields:  SOCb, SOCe, mismatch (running max ||f_nl - f_lti||), usat (applied u)

if nargin < 5 || isempty(aux)
    aux = struct('SOCb',P.SOC0_b,'SOCe',P.SOC0_e,'mismatch',0,'usat',zeros(4,1));
end

u = u(:);

% ---- actuator saturation -------------------------------------------------
u = min(max(u, P.umin(:)), P.umax(:));

% ---- state-of-charge limits: block the direction that would violate them --
% (positive power = injecting into the microgrid = discharging)
if aux.SOCb <= P.SOCmin_b, u(3) = min(u(3), 0); end
if aux.SOCb >= P.SOCmax_b, u(3) = max(u(3), 0); end
if aux.SOCe <= P.SOCmin_e, u(4) = min(u(4), 0); end
if aux.SOCe >= P.SOCmax_e, u(4) = max(u(4), 0); end
aux.usat = u;

% ---- model mismatch at the current point (for the ISS disturbance bound) --
f_nl  = plant_deriv(x, u, w, P);
f_lti = P.A*x(:) + P.B*u + P.E*w(:);
aux.mismatch = max(aux.mismatch, norm(f_nl - f_lti));

% ---- RK4 with zero-order hold -------------------------------------------
xn = x(:);
for k = 1:P.nsub
    k1 = plant_deriv(xn,               u, w, P);
    k2 = plant_deriv(xn + 0.5*P.h*k1,  u, w, P);
    k3 = plant_deriv(xn + 0.5*P.h*k2,  u, w, P);
    k4 = plant_deriv(xn +     P.h*k3,  u, w, P);
    xn = xn + (P.h/6)*(k1 + 2*k2 + 2*k3 + k4);
end

% ---- state of charge integration (energy in pu*h, Ts in seconds) ---------
aux.SOCb = min(max(aux.SOCb - xn(5)*(P.Ts/3600)/P.Eb, 0), 1);
aux.SOCe = min(max(aux.SOCe - xn(6)*(P.Ts/3600)/P.Ee, 0), 1);
end
