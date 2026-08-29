function [P, K, info] = solve_care(A, B, Qw, Rw)
%SOLVE_CARE  Continuous-time algebraic Riccati equation, base MATLAB only.
%
%   [P,K,info] = solve_care(A,B,Qw,Rw)  solves
%       A'P + P A - P B inv(Rw) B' P + Qw = 0,      K = inv(Rw) B' P
%
%   METHOD.  Ordered real Schur decomposition of the Hamiltonian
%       H = [ A          -B inv(Rw) B'
%            -Qw         -A'        ]
%   The stable invariant subspace spans [X1; X2] and P = X2/X1. Using ORDSCHUR
%   rather than EIG keeps this numerically well behaved when H has closely
%   spaced or defective eigenvalues.
%
%   Uses only schur/ordschur/eig, all core MATLAB. Control System Toolbox is not
%   required; s06_test_clf cross-checks the result against ICARE when available.

n = size(A,1);
H = [A, -B*(Rw\B'); -Qw, -A'];

[U,T] = schur(H,'real');
[U,T] = ordschur(U,T,'lhp');          % stable eigenvalues to the top-left

X1 = U(1:n,      1:n);
X2 = U(n+1:2*n,  1:n);

if rcond(X1) < eps
    error('solve_care:singular','X1 is singular; (A,B) may not be stabilisable.');
end

P = X2/X1;
P = real((P+P')/2);                   % symmetrise
K = Rw\(B'*P);

info.residual  = norm(A'*P + P*A - P*B*(Rw\(B'*P)) + Qw, 'fro');
info.eigP      = eig(P);
info.minEigP   = min(info.eigP);
info.eigCL     = eig(A - B*K);
info.stableCL  = all(real(info.eigCL) < 0);
info.eigH      = real(diag(T));
end
