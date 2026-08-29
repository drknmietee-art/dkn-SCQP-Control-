function s07_test_filter()
%S07_TEST_FILTER  Phase-3 verification of the closed-form CLF safety filter.
clc; rng(0);
P = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
S = load(fullfile(root,'results','clf.mat'));  C = S.C;

fprintf('\n########## PHASE 3 : SAFETY FILTER ##########\n');
pass = true(1,5);
N = 5000;

nact = 0; ninf = 0; worstg = -Inf; worstV = -Inf; corr = zeros(N,1);
for k = 1:N
    x   = (2*rand(P.nx,1)-1).*P.xscale(:);
    a_q = P.umax(:).*(2*rand(P.nu,1)-1);        % an arbitrary (adversarial) action
    w   = 0.3*(2*rand(P.nw,1)-1);
    [u,o] = safety_filter(x, a_q, w, C, P, false);
    nact = nact + o.active;
    ninf = ninf + ~o.feasible;
    corr(k) = o.corr;
    if o.feasible
        worstg = max(worstg, o.g);
        V  = x'*C.P*x;
        Vd = 2*x'*C.P*(P.A*x + P.B*u + P.E*w);
        worstV = max(worstV, Vd - (-C.c*V + C.sigma*(w'*w)));
    end
end
pass(1) = worstg <= 1e-8;
pass(2) = worstV <= 1e-8;
fprintf('\n--- constraint satisfaction over %d random (x,a_q,w) ---\n', N);
fprintf('   filter active                     = %d  (%.1f%%)\n', nact, 100*nact/N);
fprintf('   infeasible (saturation-limited)   = %d  (%.1f%%)\n', ninf, 100*ninf/N);
fprintf('   mean correction ||u-a_q||         = %.4f\n', mean(corr));
fprintf('   max constraint value g            = %.3e   [%s]\n', worstg, pf(pass(1)));
fprintf('   max [Vdot - bound] (feasible set) = %.3e   [%s]\n', worstV, pf(pass(2)));
fprintf('   (both must be <= 0)\n');

% ---- unconstrained case must match the closed-form projection ------------
fprintf('\n--- closed form vs dual solution (box inactive) ---\n');
Pw = P;  Pw.umin = -1e6*ones(1,P.nu);  Pw.umax = 1e6*ones(1,P.nu);
e_cf = 0;
for k = 1:2000
    x   = (2*rand(P.nx,1)-1).*P.xscale(:);
    a_q = 2*rand(P.nu,1)-1;
    w   = 0.3*(2*rand(P.nw,1)-1);
    [u,~] = safety_filter(x, a_q, w, C, Pw, false);
    Lv  = 2*(x'*C.P*P.B);
    V   = x'*C.P*x;
    phi = 2*(x'*C.P*(P.A*x)) + C.c0*V;
    ucf = a_q - max(0,(Lv*a_q + phi)/(Lv*Lv'))*Lv';
    e_cf = max(e_cf, norm(u-ucf));
end
pass(3) = e_cf < 1e-7;
fprintf('   max ||u_dual - u_closedform||     = %.3e   [%s]\n', e_cf, pf(pass(3)));

% ---- independent cross-check against QUADPROG ---------------------------
fprintf('\n--- cross-check vs Optimization Toolbox QUADPROG ---\n');
if exist('quadprog','file')
    opt = optimoptions('quadprog','Display','none');
    e_qp = 0;  nchk = 0;
    for k = 1:400
        x   = (2*rand(P.nx,1)-1).*P.xscale(:);
        a_q = P.umax(:).*(2*rand(P.nu,1)-1);
        w   = 0.3*(2*rand(P.nw,1)-1);
        [u,o] = safety_filter(x, a_q, w, C, P, false);
        if ~o.feasible, continue; end
        Lv  = 2*(x'*C.P*P.B);
        V   = x'*C.P*x;
        phi = 2*(x'*C.P*(P.A*x)) + C.c0*V;
        uq = quadprog(2*eye(P.nu), -2*a_q, Lv, -phi, [], [], ...
                      P.umin(:), P.umax(:), [], opt);
        if isempty(uq), continue; end
        e_qp = max(e_qp, norm(u-uq));  nchk = nchk + 1;
    end
    pass(4) = e_qp < 1e-5;
    fprintf('   compared on %d feasible cases\n', nchk);
    fprintf('   max ||u_ours - u_quadprog||       = %.3e   [%s]\n', e_qp, pf(pass(4)));
else
    fprintf('   quadprog not available - skipping\n');
end

% ---- timing (supports the real-time claim) ------------------------------
x = 0.1*P.xscale(:); a_q = 0.1*ones(P.nu,1); w = 0.05*ones(P.nw,1);
safety_filter(x,a_q,w,C,P,false);
nrep = 20000; t0 = tic;
for k=1:nrep, safety_filter(x,a_q,w,C,P,false); end
tf = toc(t0)/nrep;
fprintf('\n--- execution time ---\n');
fprintf('   mean filter evaluation            = %.1f microseconds\n', 1e6*tf);
fprintf('   control period Ts                 = %.0f ms  -> %.4f%% of the budget\n', ...
        1e3*P.Ts, 100*tf/P.Ts);
pass(5) = tf < 1e-3;

fprintf('\n==================== PHASE 3 : FILTER ====================\n');
nm = {'constraint g <= 0','Vdot within bound','matches closed form', ...
      'quadprog cross-check','real-time feasible'};
for k=1:numel(pass), fprintf('   %-24s : %s\n', nm{k}, pf(pass(k))); end
fprintf('\n   %s\n', tern(all(pass),'SAFETY FILTER VERIFIED.','*** FAILURE - send output. ***'));
fprintf('==========================================================\n\n');
end
function s = pf(b), if b, s='PASS'; else, s='FAIL'; end, end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
