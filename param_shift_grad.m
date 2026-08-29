function dz = param_shift_grad(enc, theta, Q)
%PARAM_SHIFT_GRAD  Exact gradients of <Z_q> w.r.t. the circuit parameters.
%
%   dz = param_shift_grad(enc, theta, Q)   ->  dz is nq x B x nparam
%
%   Every trainable parameter enters through a single-qubit rotation generated
%   by a Pauli operator, U(t) = exp(-i*t*P/2) with P^2 = I. For such gates the
%   parameter-shift rule is EXACT (not a finite-difference approximation):
%
%       d<O>/dt = [ <O>(t + pi/2) - <O>(t - pi/2) ] / 2
%
%   This is the same estimator that would be used on real quantum hardware,
%   which is why we use it here rather than numerical differentiation.
%
%   Cost: 2*nparam batched circuit evaluations.

np = numel(theta);
B  = size(enc,2);
dz = zeros(Q.nq, B, np);

for j = 1:np
    tp = theta;  tp(j) = tp(j) + pi/2;
    tm = theta;  tm(j) = tm(j) - pi/2;
    dz(:,:,j) = ( qsim_forward(enc, tp, Q) - qsim_forward(enc, tm, Q) ) / 2;
end
end
