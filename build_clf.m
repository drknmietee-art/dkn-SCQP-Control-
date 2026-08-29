function C = build_clf(P_mg, Qw, Rw, rho)
%BUILD_CLF  Control Lyapunov function and the ISS constants of Theorem 1.
%
%   C = build_clf(P_mg, Qw, Rw, rho)
%
%   TIGHT CONSTANTS.  An earlier version used the conservative pair
%       c = lambda_min(M)/(2*lambda_max(P)),   sigma = 2||PE||^2/lambda_min(M)
%   which on this plant gave c = 0.0156 1/s against an actual closed-loop decay
%   of 0.316 1/s -- a 20x conservative certificate -- and sigma = 2754, which
%   made the decrease condition so slack that the safety filter almost never
%   engaged. Both are replaced here.
%
%   (1) The decay rate is obtained from the GENERALISED eigenvalue problem
%           c_g = lambda_min(M, P) = max{ c : M >= c P },   M = Qw + K'Rw K,
%       which is the exact largest decay rate of V under the backup law, not a
%       bound built from lambda_min(M)/lambda_max(P).
%
%   (2) The filter enforces the DISTURBANCE-FREE condition
%           2 x'P(Ax + Bu)  <=  -c0 V,     c0 = rho * c_g,  rho in (0,1)
%       so the controller never needs to know or estimate w. Feasibility holds
%       with margin because the backup law u = -Kx achieves -x'Mx <= -c_g V.
%
%   (3) The disturbance then enters only through Young's inequality:
%           Vdot <= -c0 V + 2 x'PEw
%                <= -(c0/2) V + (2/c0) lambda_max(E'PE) ||w||^2
%       giving  c = c0/2  and  sigma = 2*lambda_max(E'PE)/c0.

if nargin < 4 || isempty(rho), rho = 0.90; end

A = P_mg.A;  B = P_mg.B;  E = P_mg.E;
[P, K, info] = solve_care(A, B, Qw, Rw);

M = Qw + K'*Rw*K;   M = (M+M')/2;
P = (P+P')/2;

% ---- tight decay rate: largest c with M >= c P --------------------------
eg  = eig(M, P);
c_g = min(real(eg));

c0    = rho*c_g;                       % rate enforced by the filter
lamEP = max(eig((E'*P*E + (E'*P*E)')/2));
c     = c0/2;
sigma = 2*lamEP/c0;

% ---- the previous (conservative) constants, kept for comparison ----------
lam_old   = min(eig(M));
c_old     = lam_old/(2*max(eig(P)));
sigma_old = 2*norm(P*E,2)^2/lam_old;

C.P = P;  C.K = K;  C.Qw = Qw;  C.Rw = Rw;  C.M = M;
C.rho = rho;  C.c_g = c_g;  C.c0 = c0;
C.c = c;  C.sigma = sigma;
C.lamEP = lamEP;
C.lmaxP = max(eig(P));  C.lminP = min(eig(P));
C.c_old = c_old;  C.sigma_old = sigma_old;
C.info = info;
C.decayCL = -max(real(info.eigCL));
end
