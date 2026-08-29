function [a, z, enc] = quantum_policy(x, W, Q, P)
%QUANTUM_POLICY  PQC actor: microgrid state -> control action.
%
%   [a, z, enc] = quantum_policy(x, W, Q, P)
%
%   INPUTS
%     x   nx x B matrix of microgrid states
%     W   struct of trainable parameters:
%           W.theta  nparam x 1   circuit rotation angles
%           W.Wout   nu x nq      linear readout on the Pauli-Z expectations
%           W.b      nu x 1       readout bias
%     Q   struct from QSIM_INIT   (requires Q.nq == nx: one qubit per state)
%     P   microgrid parameter struct (uses P.xscale and P.umax)
%
%   OUTPUTS
%     a   nu x B actions in [umin,umax]
%     z   nq x B Pauli-Z expectations
%     enc nq x B encoding angles
%
%   ENCODING.  One qubit per state variable. Each state is normalised by its
%   nominal operating range, clipped to [-1,1], and mapped to a single-qubit
%   Ry rotation of angle (pi/2)*xbar. No learned input compression is used,
%   which keeps the state-to-qubit correspondence physically interpretable.
%
%   The half-angle is REQUIRED, not cosmetic. With angle pi*xbar the encodings
%   of xbar = -1 and xbar = +1 differ only by a global phase, so the fidelity
%   trigger of FIDELITY_TRIGGER would be blind to the largest possible state
%   deviation and the lower bound of Lemma 1 would fail. See FIDELITY_TRIGGER.

xb  = min(max(x ./ P.xscale(:), -1), 1);       % nx x B, normalised
enc = (pi/2) * xb;                              % encoding angles
z   = qsim_forward(enc, W.theta, Q);            % nq x B
a   = P.umax(:) .* tanh(W.Wout*z + W.b);        % nu x B
end
