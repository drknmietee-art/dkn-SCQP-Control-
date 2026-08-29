function W = init_policy_params(Q, nu, seed)
%INIT_POLICY_PARAMS  Initialise the hybrid quantum-classical actor parameters.
%
%   W = init_policy_params(Q, nu, seed)
%
%   W.theta  nparam x 1  circuit rotation angles, U(-pi/4, pi/4).
%            Moderate (not near-zero) initialisation is used deliberately:
%            near-zero angles collapse the ansatz towards the identity, while
%            fully uniform angles on [0,2pi) worsen barren-plateau behaviour.
%   W.Wout   nu x nq     linear readout, scaled by 1/sqrt(nq)
%   W.b      nu x 1      readout bias, zero

if nargin >= 3 && ~isempty(seed), rng(seed); end

W.theta = (pi/4)*(2*rand(Q.nparam,1) - 1);
W.Wout  = randn(nu, Q.nq)/sqrt(Q.nq);
W.b     = zeros(nu,1);
end
