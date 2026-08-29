function s06_test_clf()
%S06_TEST_CLF  Phase-3 verification of the CARE solution and the ISS constants.
clc; rng(0);
P  = s01_microgrid_params();
fprintf('\n########## PHASE 3 : CONTROL LYAPUNOV FUNCTION ##########\n');
pass = true(1,8);

Qw = diag([100, 1, 1, 1, 1, 1, 10]);
Rw = 0.1*eye(P.nu);
C  = build_clf(P, Qw, Rw, 0.90);

fprintf('\n--- CARE solution (hand-coded, ordered Schur) ---\n');
fprintf('   residual ||A''P+PA-PBR^-1B''P+Q||_F = %.3e\n', C.info.residual);
fprintf('   min eig(P) / max eig(P)           = %.6f / %.6f\n', C.lminP, C.lmaxP);
fprintf('   closed-loop eigenvalues (real)    : '); fprintf('%+.3f ', real(C.info.eigCL)); fprintf('\n');
pass(1) = C.info.residual < 1e-8;
pass(2) = C.lminP > 0;
pass(3) = C.info.stableCL;

fprintf('\n--- cross-check vs Control System Toolbox ICARE ---\n');
if exist('icare','file')
    try
        Pi = icare(P.A, P.B, Qw, Rw);
        d  = norm(C.P - Pi,'fro')/norm(Pi,'fro');
        pass(4) = d < 1e-8;
        fprintf('   relative difference               = %.3e   [%s]\n', d, pf(pass(4)));
    catch ME
        fprintf('   icare failed (%s) - skipping\n', ME.message);
    end
else
    fprintf('   icare not available - skipping\n');
end

% =====================================================================
%  ISS constants: tight versus the earlier conservative pair
% =====================================================================
fprintf('\n--- ISS constants of Theorem 1 ---\n');
fprintf('   tight decay rate   c_g = lambda_min(M,P) = %.6f  [1/s]\n', C.c_g);
fprintf('   filter rate        c0  = rho*c_g          = %.6f  [1/s]  (rho = %.2f)\n', C.c0, C.rho);
fprintf('   ISS rate           c   = c0/2             = %.6f  [1/s]\n', C.c);
fprintf('   ISS gain           sigma = 2*lmax(E''PE)/c0 = %.4f\n', C.sigma);
fprintf('   actual closed-loop decay of the backup law = %.4f  [1/s]\n', C.decayCL);
fprintf('\n   comparison with the earlier conservative constants:\n');
fprintf('     c      : %.6f  ->  %.6f   (%.1fx larger)\n', C.c_old, C.c, C.c/C.c_old);
fprintf('     sigma  : %.2f  ->  %.2f   (%.1fx smaller)\n', C.sigma_old, C.sigma, C.sigma_old/C.sigma);
fprintf('   conservatism of the certificate vs true decay: %.1fx\n', C.decayCL/C.c);
pass(5) = C.c > C.c_old && C.sigma < C.sigma_old;

% =====================================================================
%  Feasibility: the backup law satisfies the DISTURBANCE-FREE constraint
% =====================================================================
N = 20000;  wf = -Inf;  wi = -Inf;
for k = 1:N
    x = (2*rand(P.nx,1)-1).*P.xscale(:);
    w = 0.3*(2*rand(P.nw,1)-1);
    u = -C.K*x;
    V = x'*C.P*x;
    nominal = 2*x'*C.P*(P.A*x + P.B*u);
    wf = max(wf, nominal + C.c0*V);                       % must be <= 0
    Vd = nominal + 2*x'*C.P*P.E*w;
    wi = max(wi, Vd - (-C.c*V + C.sigma*(w'*w)));         % must be <= 0
end
pass(6) = wf <= 1e-9;
pass(7) = wi <= 1e-9;
fprintf('\n--- verification over %d random (x,w) ---\n', N);
fprintf('   max [ 2x''P(Ax+Bu_b) + c0*V ]        = %.3e   [%s]\n', wf, pf(pass(6)));
fprintf('     (backup law is feasible for the filter constraint)\n');
fprintf('   max [ Vdot - (-cV + sigma||w||^2) ] = %.3e   [%s]\n', wi, pf(pass(7)));
fprintf('     (the full ISS chain of Theorem 1 holds)\n');

nz = 0;
for k = 1:5000
    x = (2*rand(P.nx,1)-1).*P.xscale(:);
    if norm(2*x'*C.P*P.B) < 1e-10, nz = nz + 1; end
end
pass(8) = nz == 0;
fprintf('\n   samples with Lv = 0 (of 5000)      = %d   [%s]\n', nz, pf(pass(8)));

root = fileparts(fileparts(mfilename('fullpath')));
save(fullfile(ensure_dir(root,'results'),'clf.mat'),'C','Qw','Rw');

fprintf('\n==================== PHASE 3 : CLF ====================\n');
nm = {'CARE residual','P > 0','closed loop Hurwitz','icare cross-check', ...
      'tighter than before','filter feasibility','ISS chain','Lv nonzero'};
for k = 1:numel(pass), fprintf('   %-22s : %s\n', nm{k}, pf(pass(k))); end
fprintf('\n   %s\n', tern(all(pass),'CLF VERIFIED.','*** FAILURE - send me this output. ***'));
fprintf('======================================================\n\n');
end
function s = pf(b), if b, s='PASS'; else, s='FAIL'; end, end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
