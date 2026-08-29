function [z, psi] = qsim_forward(enc, theta, Q)
%QSIM_FORWARD  Batched state-vector simulation of the PQC (optimised).
%
%   [z, psi] = qsim_forward(enc, theta, Q)
%
%     enc    nq x B angle-encoding rotations [rad]
%     theta  nparam x 1 trainable circuit parameters
%     Q      struct from QSIM_INIT
%     z      nq x B Pauli-Z expectations;  psi  dim x B state vectors
%
%   THREE OPTIMISATIONS over the direct gate-by-gate implementation. All are
%   exact -- s04_test_qsim TEST 4 still compares the result against an
%   independent dense kron construction at machine precision.
%
%   1. ENCODING IS A PRODUCT STATE. Applying Ry(enc_q) to |0...0> yields a
%      separable state, so it is built directly by nq vector doublings instead
%      of nq gate applications. Built from qubit nq down to 1 so that qubit 1
%      ends up as the most significant index.
%
%   2. AN Rz LAYER IS ONE DIAGONAL. Rz gates are diagonal, so a whole layer of
%      nq of them collapses to a single elementwise multiply by
%      exp(-i/2 * zsign*theta_rz).  nq gate applications -> 1.
%
%   3. THE CNOT RING IS ONE PERMUTATION. Precomposed in QSIM_INIT.
%      nq gathers -> 1.
%
%   Per layer this is nq rotations + 1 multiply + 1 gather, instead of 3*nq
%   gate applications.

B = size(enc,2);

% ---- 1. angle encoding as a product state ---------------------------------
c = cos(enc/2);  s = sin(enc/2);              % nq x B
psi = ones(1,B);
for q = Q.nq:-1:1
    psi = [psi .* c(q,:); psi .* s(q,:)];     %#ok<AGROW>
end

% ---- variational layers ---------------------------------------------------
p = 0;
for l = 1:Q.L
    % Ry on every qubit
    for q = 1:Q.nq
        p = p + 1;
        a  = theta(p);
        cc = cos(a/2);  ss = sin(a/2);
        i0 = Q.I0{q};   i1 = Q.I1{q};
        p0 = psi(i0,:); p1 = psi(i1,:);
        psi(i0,:) = cc*p0 - ss*p1;
        psi(i1,:) = ss*p0 + cc*p1;
    end
    % 2. whole Rz layer as one diagonal
    rz  = theta(p+1 : p+Q.nq);   p = p + Q.nq;
    psi = exp(-0.5i*(Q.zsign*rz(:))) .* psi;
    % 3. whole CNOT ring as one permutation
    if Q.nq > 1
        psi = psi(Q.ringperm, :);
    end
end

z = Q.zsign.' * abs(psi).^2;                  % nq x B
end
