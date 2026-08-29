function [trig, F, e] = fidelity_trigger(x, xk, delta, delta0, P_mg)
%FIDELITY_TRIGGER  Quantum-state-fidelity event-triggering condition.
%
%   [trig,F,e] = fidelity_trigger(x, xk, delta, delta0, P_mg)
%
%   xk is the last state transmitted to the controller. The trigger fires when
%
%       1 - F( |psi(x)>, |psi(xk)> )  >=  delta + delta0
%
%   For the angle encoding  |psi(x)> = tensor_q Ry((pi/2)*xbar_q)|0>  the
%   fidelity is available in closed form, with no simulation required:
%
%       F = prod_q cos^2( (pi/4) * (xbar_q - xbarq_k) )
%
%   WHY THE ENCODING ANGLE IS (pi/2)*xbar AND NOT pi*xbar.
%   With angle pi*xbar, two states differing by e_q = 2 (i.e. xbar = -1 vs +1)
%   give Ry(-pi)|0> = -|1> and Ry(pi)|0> = |1>, which are the same physical
%   state up to global phase, so F = 1 and the trigger is BLIND to the largest
%   possible deviation. Halving the encoding angle maps e_q in [-2,2] onto a
%   half-period of cos^2, which is strictly decreasing in |e_q|. This removes
%   the aliasing and is what makes the two-sided bound of Lemma 1 hold.
%
%   LEMMA 1 (fidelity-error equivalence).  On xbar in [-1,1]^nq,
%       alpha1*||e||^2  <=  1 - F  <=  alpha2*||e||^2
%   with
%       alpha2 = pi^2/16      from  1 - prod(a_q) <= sum(1-a_q)  and  sin z <= z
%       alpha1 = 1/(4*nq)     from  1-F >= max_q sin^2((pi/4)e_q)  and
%                                   sin z >= (2/pi) z  on [0,pi/2]

xb  = min(max(x(:) ./P_mg.xscale(:), -1), 1);
xbk = min(max(xk(:)./P_mg.xscale(:), -1), 1);
e   = xb - xbk;

F    = prod(cos((pi/4)*e).^2);
trig = (1 - F) >= (delta + delta0);
end
