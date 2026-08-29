function s04_test_qsim()
%S04_TEST_QSIM  Phase-2 verification of the hand-coded quantum simulator.
%
%   The central test (TEST 4) rebuilds the entire circuit as an explicit dense
%   unitary using kron products -- a completely independent code path -- and
%   compares it against the fast reshape/permutation implementation. If those
%   two agree to machine precision, the simulator is correct.
%
%   Usage:  >> s04_test_qsim

clc; rng(0);
fprintf('\n########## PHASE 2 : QUANTUM SIMULATOR VERIFICATION ##########\n');
tolm = 1e-12;
pass = true(1,7);

% =====================================================================
% TEST 1 : state normalisation
% =====================================================================
Q = qsim_init(7,3);
B = 16;
enc   = pi*(2*rand(7,B)-1);
theta = 2*pi*rand(Q.nparam,1);
[z, psi] = qsim_forward(enc, theta, Q);
nrm  = sum(abs(psi).^2, 1);
err1 = max(abs(nrm-1));
pass(1) = err1 < tolm;
fprintf('\n--- TEST 1 : normalisation  <psi|psi> = 1 ---\n');
fprintf('   nq=%d  L=%d  dim=%d  nparam=%d  batch=%d\n', Q.nq,Q.L,Q.dim,Q.nparam,B);
fprintf('   max |<psi|psi> - 1|          = %.3e   [%s]\n', err1, pf(pass(1)));

% =====================================================================
% TEST 2 : single qubit analytic,  Ry(t)|0>  =>  <Z> = cos(t)
% =====================================================================
Q1 = qsim_init(1,0);
tt = linspace(-pi, pi, 9);
z1 = qsim_forward(tt, zeros(0,1), Q1);
err2 = max(abs(z1 - cos(tt)));
pass(2) = err2 < tolm;
fprintf('\n--- TEST 2 : single-qubit analytic <Z> = cos(theta) ---\n');
fprintf('   max |<Z> - cos(theta)|       = %.3e   [%s]\n', err2, pf(pass(2)));

% =====================================================================
% TEST 3 : ring-CNOT permutations vs explicitly built CNOT matrices
% =====================================================================
err3 = 0;
for nq = 2:5
    Qk = qsim_init(nq,1);
    for k = 1:nq
        t  = mod(k,nq)+1;
        M  = eye(2^nq);  M = M(Qk.perm{k}, :);      % operator from the permutation
        Mr = cnot_mat(nq, k, t);                    % independent kron construction
        err3 = max(err3, max(abs(M(:)-Mr(:))));
    end
end
pass(3) = err3 < tolm;
fprintf('\n--- TEST 3 : CNOT permutation vs kron-built CNOT (nq = 2..5) ---\n');
fprintf('   max |M_perm - M_kron|        = %.3e   [%s]\n', err3, pf(pass(3)));

% =====================================================================
% TEST 4 : FULL CIRCUIT vs independent dense reference   <-- the key test
% =====================================================================
fprintf('\n--- TEST 4 : full circuit vs dense kron reference ---\n');
err4 = 0;
cases = [3 2; 4 1; 5 3; 2 4];
for ci = 1:size(cases,1)
    nq = cases(ci,1);  L = cases(ci,2);
    Qc = qsim_init(nq,L);
    e  = pi*(2*rand(nq,1)-1);
    th = 2*pi*rand(Qc.nparam,1);
    [zf, psif] = qsim_forward(e, th, Qc);
    [zr, psir] = dense_reference(e, th, nq, L);
    ep = max(abs(psif - psir));
    ez = max(abs(zf - zr));
    err4 = max([err4, ep, ez]);
    fprintf('   nq=%d L=%d : max|dpsi| = %.3e   max|dz| = %.3e\n', nq, L, ep, ez);
end
pass(4) = err4 < 1e-11;
fprintf('   worst case                   = %.3e   [%s]\n', err4, pf(pass(4)));

% =====================================================================
% TEST 5 : batching consistency
% =====================================================================
zb = qsim_forward(enc, theta, Q);
zs = zeros(size(zb));
for i = 1:B
    zs(:,i) = qsim_forward(enc(:,i), theta, Q);
end
err5 = max(abs(zb(:)-zs(:)));
pass(5) = err5 < tolm;
fprintf('\n--- TEST 5 : batched vs per-sample evaluation ---\n');
fprintf('   max |z_batch - z_single|     = %.3e   [%s]\n', err5, pf(pass(5)));

% =====================================================================
% TEST 6 : expectation values within [-1,1]
% =====================================================================
zr_ = qsim_forward(pi*(2*rand(7,256)-1), 2*pi*rand(Q.nparam,1), Q);
pass(6) = all(zr_(:) >= -1-1e-12) && all(zr_(:) <= 1+1e-12);
fprintf('\n--- TEST 6 : <Z> range ---\n');
fprintf('   min = %+.6f   max = %+.6f          [%s]\n', min(zr_(:)), max(zr_(:)), pf(pass(6)));

% =====================================================================
% TEST 7 : timing budget  (decides the training schedule)
% =====================================================================
fprintf('\n--- TEST 7 : timing on this machine ---\n');
fprintf('   physical cores detected      = %d\n', feature('numcores'));
Bt = 64;
et = pi*(2*rand(7,Bt)-1);
qsim_forward(et, theta, Q);                     % warm up
nrep = 200;
t0 = tic; for i=1:nrep, qsim_forward(et,theta,Q); end; tf = toc(t0)/nrep;
t0 = tic; dz = param_shift_grad(et, theta, Q);  tg = toc(t0);
fprintf('   forward pass  (batch %d)     = %.3f ms\n', Bt, 1e3*tf);
fprintf('   parameter-shift gradient     = %.1f ms  (%d circuit evals)\n', 1e3*tg, 2*Q.nparam);
fprintf('   dz size                      = [%d %d %d]\n', size(dz,1),size(dz,2),size(dz,3));
ngrad = 300*1200/2;                 % episodes x steps, actor updated every 2nd step
est   = tg*ngrad/3600;
fprintf('   => 300 episodes x 1200 steps, actor update every 2nd step = %d gradients\n', ngrad);
nc  = feature('numcores');
nrun = 9;                            % 3 architectures x 3 seeds
fprintf('      %.2f h per run on one core\n', est);
fprintf('      %.2f h wall-clock for %d runs on %d workers\n', est*ceil(nrun/nc), nrun, nc);
pass(7) = true;

% =====================================================================
fprintf('\n==================== PHASE 2 RESULT ====================\n');
names = {'normalisation','single-qubit analytic','CNOT permutation', ...
         'dense kron reference','batching','<Z> range','timing'};
for k = 1:numel(pass)
    fprintf('   %-24s : %s\n', names{k}, pf(pass(k)));
end
if all(pass)
    fprintf('\n   SIMULATOR VERIFIED against an independent dense implementation.\n');
else
    fprintf('\n   *** FAILURE - send me this console output. ***\n');
end
fprintf('========================================================\n\n');
end

% ======================================================================
%  INDEPENDENT DENSE REFERENCE  (built only from kron and small matrices)
% ======================================================================
function [z, psi] = dense_reference(enc, theta, nq, L)
dim = 2^nq;
psi = zeros(dim,1);  psi(1) = 1;

for q = 1:nq
    psi = kron_op(nq, q, ry(enc(q))) * psi;
end
p = 0;
for l = 1:L
    for q = 1:nq, p=p+1; psi = kron_op(nq,q,ry(theta(p)))*psi; end
    for q = 1:nq, p=p+1; psi = kron_op(nq,q,rz(theta(p)))*psi; end
    if nq > 1
        for k = 1:nq
            psi = cnot_mat(nq, k, mod(k,nq)+1) * psi;
        end
    end
end

z = zeros(nq,1);
for q = 1:nq
    Zq = kron_op(nq, q, [1 0; 0 -1]);
    z(q) = real(psi' * Zq * psi);
end
end

function M = kron_op(nq, q, U)
M = 1;
for i = 1:nq
    if i == q, M = kron(M, U); else, M = kron(M, eye(2)); end
end
end

function M = cnot_mat(nq, c, t)
P0 = [1 0;0 0];  P1 = [0 0;0 1];  X = [0 1;1 0];
A = 1;  Bm = 1;
for i = 1:nq
    if i == c, A = kron(A,P0); else, A = kron(A,eye(2)); end
    if     i == c, Bm = kron(Bm,P1);
    elseif i == t, Bm = kron(Bm,X);
    else,          Bm = kron(Bm,eye(2)); end
end
M = A + Bm;
end

function U = ry(a), U = [cos(a/2) -sin(a/2); sin(a/2) cos(a/2)]; end
function U = rz(a), U = [exp(-1i*a/2) 0; 0 exp(1i*a/2)]; end
function s = pf(b), if b, s='PASS'; else, s='FAIL'; end, end
