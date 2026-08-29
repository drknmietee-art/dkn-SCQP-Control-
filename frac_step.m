function [y, fs] = frac_step(fs, u, Ts)
%FRAC_STEP  Advance the Oustaloup cascade one sample with exact ZOH.
%
%   Each section is  xdot = -p x + v,  y = (z - p) x + v.
%   Exact ZOH:  x+ = exp(-p Ts) x + (1-exp(-p Ts))/p * v
%
%   The output is taken BEFORE the state update, so the section is causal.

if isempty(fs.Ts) || fs.Ts ~= Ts
    fs.Ts = Ts;
    fs.ad = exp(-fs.p*Ts);
    fs.bd = (1 - fs.ad)./fs.p;
end

v = u;
for i = 1:fs.n
    yi     = (fs.z(i) - fs.p(i))*fs.x(i) + v;
    fs.x(i) = fs.ad(i)*fs.x(i) + fs.bd(i)*v;
    v = yi;
end
y = fs.K * v;
end
