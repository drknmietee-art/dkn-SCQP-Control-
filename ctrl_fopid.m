function [u, cs] = ctrl_fopid(x, cs, P)
%CTRL_FOPID  Fractional-order PID,  u = Kp e + Ki s^{-lambda} e + Kd s^{mu} e,
%   with the fractional operators realised by Oustaloup cascades.
e = -x(1);
[yi, cs.fi] = frac_step(cs.fi, e, P.Ts);      % s^{-lambda}
[yd, cs.fd] = frac_step(cs.fd, e, P.Ts);      % s^{+mu}
us = cs.g(1)*e + cs.g(2)*yi + cs.g(3)*yd;
u  = cs.pf(:)*us;
u  = min(max(u, P.umin(:)), P.umax(:));
end
