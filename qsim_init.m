function Q = qsim_init(nq, L)
%QSIM_INIT  Precompute the static structure of the parameterized quantum circuit.
%
%   Q = qsim_init(nq, L)
%
%   CONVENTION.  Qubit 1 is the MOST significant bit of the computational-basis
%   index, matching  U = U1 (x) U2 (x) ... (x) Unq.
%
%   ANSATZ.  L layers of { Ry(theta), Rz(theta) on every qubit } followed by a
%   ring of CNOTs (1->2, 2->3, ..., nq->1).  nparam = 2*nq*L.
%
%   PRECOMPUTED ACCELERATION STRUCTURES (see QSIM_FORWARD for how they are used):
%     Q.I0{q}, Q.I1{q}  paired basis-state index vectors for qubit q, so a
%                       single-qubit rotation is two gathers and two scatters
%                       instead of a 4-D reshape with temporaries.
%     Q.ringperm        the ENTIRE ring of nq CNOTs composed into ONE row
%                       permutation. CNOTs are permutation matrices and their
%                       product is a permutation matrix, so nq gathers collapse
%                       to one.
%     Q.zsign           dim x nq matrix of +/-1. Used both for <Z_q> and to build
%                       a whole Rz layer as a single diagonal vector.

if nargin < 2, L = 3; end

Q.nq     = nq;
Q.L      = L;
Q.dim    = 2^nq;
Q.nparam = 2*nq*L;

idx = (0:Q.dim-1)';

% ---- Pauli-Z sign vectors -------------------------------------------------
Q.zsign = zeros(Q.dim, nq);
for q = 1:nq
    bit = bitand(bitshift(idx, -(nq-q)), 1);
    Q.zsign(:,q) = 1 - 2*bit;                  % |0> -> +1, |1> -> -1
end

% ---- paired index vectors for single-qubit rotations ----------------------
Q.I0 = cell(1,nq);  Q.I1 = cell(1,nq);
for q = 1:nq
    step = 2^(nq-q);
    bit  = bitand(bitshift(idx, -(nq-q)), 1);
    i0   = idx(bit==0);
    Q.I0{q} = i0 + 1;                          % 1-based
    Q.I1{q} = i0 + step + 1;                   % flipping bit q adds 2^(nq-q)
end

% ---- ring CNOT permutations, and their composition ------------------------
Q.perm = cell(1,nq);
Q.ringperm = (1:Q.dim)';
if nq > 1
    for k = 1:nq
        c = k;  t = mod(k,nq)+1;
        bc  = bitand(bitshift(idx, -(nq-c)), 1);
        tgt = bitxor(idx, bc*2^(nq-t));
        Pm  = zeros(Q.dim,1);
        Pm(tgt+1) = idx+1;                     % psi_new(tgt) = psi(idx)
        Q.perm{k} = Pm;
        % compose: if psi_new(j) = psi(comp(j)) then applying Pm gives
        % comp <- comp(Pm)
        Q.ringperm = Q.ringperm(Pm);
    end
end
end
