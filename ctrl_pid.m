function [u, cs] = ctrl_pid(x, cs, P)
%CTRL_PID  Classical PID on the frequency error, distributed to the four
%   actuation channels by fixed participation factors.
%   cs.g = [Kp Ki Kd];  cs.pf = participation factors
e  = -x(1);                                   % raise power when df < 0
cs.I = cs.I + e*P.Ts;
de   = (e - cs.ep)/P.Ts;
cs.ep = e;
us   = cs.g(1)*e + cs.g(2)*cs.I + cs.g(3)*de;
u    = cs.pf(:)*us;
u    = min(max(u, P.umin(:)), P.umax(:));
end
