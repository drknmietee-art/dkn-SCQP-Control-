function s09_tune_baselines()
%S09_TUNE_BASELINES  Tune the three classical baselines (PID, FOPID, SMC) by
%   particle swarm optimisation on the training profiles, then evaluate them on
%   held-out profiles. Saves results/baselines.mat
%
%   Runtime is dominated by the number of plant steps:
%       npart * niter * nprof * nstep  per controller.
%   With the defaults below this is about 900k steps per controller.

clc; rng(0);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
S    = load(fullfile(root,'results','profiles.mat'));  pr = S.profiles;
Sc   = load(fullfile(root,'results','clf.mat'));       C  = Sc.C;

% ------------------------------------------------------------ settings
CFG.nprof  = 3;      % profiles used inside the cost function
CFG.nstep  = 600;    % 30 s tuning episodes (evaluation uses the full 60 s)
CFG.npart  = 20;
CFG.niter  = 25;
CFG.ntest  = 20;     % held-out profiles for the reported numbers
pf = [0.40; 0.20; 0.30; 0.10];    % DEG, FC, BESS, EV participation factors

fprintf('\n########## PHASE 4 : CLASSICAL BASELINES ##########\n');
fprintf('   PSO: %d particles x %d iterations x %d profiles x %d steps\n', ...
        CFG.npart, CFG.niter, CFG.nprof, CFG.nstep);
fprintf('   ~%.1fk plant steps per controller\n\n', ...
        CFG.npart*CFG.niter*CFG.nprof*CFG.nstep/1000);

tr = pr.idx_train(1:CFG.nprof);
te = pr.idx_test(1:CFG.ntest);
Wtr = pr.W(1:CFG.nstep,:,tr);

% =====================================================================
% 1. PID
% =====================================================================
fprintf('--- 1. PID ---\n');
lb = [0 0 0];  ub = [20 30 5];
cost = @(g) mean_itae(@() pid_ctrl(g,pf), Wtr, P, CFG);
t0 = tic;
[gpid, fpid] = pso(cost, lb, ub, CFG.npart, CFG.niter, 1);
fprintf('   gains  Kp=%.4f  Ki=%.4f  Kd=%.4f   cost=%.5f   (%.1f s)\n', ...
        gpid(1), gpid(2), gpid(3), fpid, toc(t0));

% =====================================================================
% 2. FOPID  (Oustaloup-realised fractional operators)
% =====================================================================
fprintf('\n--- 2. FOPID ---\n');
lb = [0 0 0 0.10 0.10];  ub = [20 30 5 0.99 0.99];
cost = @(g) mean_itae(@() fopid_ctrl(g,pf), Wtr, P, CFG);
t0 = tic;
[gfo, ffo] = pso(cost, lb, ub, CFG.npart, CFG.niter, 2);
fprintf('   gains  Kp=%.4f Ki=%.4f Kd=%.4f  lambda=%.3f mu=%.3f  cost=%.5f  (%.1f s)\n', ...
        gfo(1), gfo(2), gfo(3), gfo(4), gfo(5), ffo, toc(t0));

% =====================================================================
% 3. SMC
% =====================================================================
fprintf('\n--- 3. SMC ---\n');
lb = [0    0    1e-3];
ub = [50   20   1.0 ];
cost = @(g) mean_itae(@() smc_ctrl(g,C,P), Wtr, P, CFG);
t0 = tic;
[gsmc, fsmc] = pso(cost, lb, ub, CFG.npart, CFG.niter, 3);
fprintf('   k1=%.4f  k2=%.4f  phi=%.4f   cost=%.5f   (%.1f s)\n', ...
        gsmc(1),gsmc(2),gsmc(3), fsmc, toc(t0));

% =====================================================================
% Evaluation on held-out profiles, full 60 s episodes
% =====================================================================
fprintf('\n--- held-out evaluation (%d profiles, full %.0f s) ---\n', ...
        CFG.ntest, size(pr.W,1)*P.Ts);
names = {'PID','FOPID','SMC'};
makers = {@() pid_ctrl(gpid,pf), @() fopid_ctrl(gfo,pf), @() smc_ctrl(gsmc,C,P)};
R = struct();
fprintf('   %-7s %-10s %-10s %-10s %-10s %-8s\n', ...
        'ctrl','ITAE','ISE','nadir[Hz]','RoCoF','div');
for c = 1:3
    m = eval_set(makers{c}, pr.W(:,:,te), P, C);
    R.(names{c}) = m;
    fprintf('   %-7s %-10.5f %-10.5f %-10.5f %-10.5f %-8d\n', ...
            names{c}, m.ITAE, m.ISE, m.nadir, m.rocof, m.ndiv);
end

gains = struct('pid',gpid,'fopid',gfo,'smc',gsmc,'pf',pf,'CFG',CFG);
save(fullfile(ensure_dir(root,'results'),'baselines.mat'),'gains','R');

fprintf('\n==================== PHASE 4 : BASELINES ====================\n');
ok = ~any(structfun(@(s) s.ndiv > 0, R));
fprintf('   all baselines stable on held-out profiles : %s\n', pf_(ok));
fprintf('   saved results/baselines.mat\n');
fprintf('============================================================\n\n');
end

% ======================================================================
%  Controller constructors -- each returns a struct with .step and .state
% ======================================================================
function ctrl = pid_ctrl(g, pf)
ctrl.step  = @ctrl_pid;
ctrl.state = struct('g',g,'I',0,'ep',0,'pf',pf);
end

function ctrl = fopid_ctrl(g, pf)
ctrl.step  = @ctrl_fopid;
ctrl.state = struct('g',g(1:3),'pf',pf, ...
                    'fi',oustaloup(-g(4),1e-3,1e3,5), ...
                    'fd',oustaloup( g(5),1e-3,1e3,5));
end

function ctrl = smc_ctrl(g, C, P)
%SMC_CTRL  Sliding surface taken from the same Riccati solution used by the
%   safety filter:  s = B'P x, with equivalent control -(B'PB)^{-1}B'PA x.
Cs   = P.B.'*C.P;                 % nu x nx
Minv = inv(Cs*P.B);               % (B'PB)^{-1}, PD so always invertible
ctrl.step  = @ctrl_smc;
ctrl.state = struct('C',Cs,'Minv',Minv,'Ceq',Cs*P.A,'k',g(1:2),'phi',g(3));
end

% ======================================================================
function J = mean_itae(maker, W, P, CFG)
%MEAN_ITAE  PSO cost: mean ITAE over the tuning profiles, with a large
%   penalty for divergence so unstable gains are driven out of the swarm.
J = 0;
for p = 1:size(W,3)
    M = run_episode(maker(), W(:,:,p), P, struct());
    if M.diverged || ~isfinite(M.ITAE)
        J = J + 1e3;
    else
        J = J + M.ITAE;
    end
end
J = J/size(W,3);
end

function m = eval_set(maker, W, P, C)
np = size(W,3);
f = zeros(np,5);  ndiv = 0;
for p = 1:np
    M = run_episode(maker(), W(:,:,p), P, struct('C',C));
    if M.diverged, ndiv = ndiv + 1; end
    f(p,:) = [M.ITAE, M.ISE, M.nadir, M.rocof, M.settle];
end
m.ITAE = mean(f(:,1));  m.ISE = mean(f(:,2));
m.nadir = mean(f(:,3)); m.rocof = mean(f(:,4));
m.settle = mean(f(:,5)); m.ndiv = ndiv;  m.raw = f;
end

function s = pf_(b), if b, s='PASS'; else, s='CHECK'; end, end
