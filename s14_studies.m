function s14_studies()
%S14_STUDIES  Robustness, disturbance-intensity sensitivity, false-data
%   injection, and the Monte Carlo distribution. Produces Figs. 6, 9 and 10.
clc; rng(0);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Sc = load(fullfile(root,'results','clf.mat'));       C  = Sc.C;
Sp = load(fullfile(root,'results','profiles.mat'));  pr = Sp.profiles;
Sb = load(fullfile(root,'results','baselines.mat')); gains = Sb.gains;
St = load(fullfile(root,'results','trained.mat'));   res = St.res;
Se = load(fullfile(root,'results','evaluation.mat'));

labels = cellfun(@(r) r.cfg.label, res, 'UniformOutput', false);
best   = @(lab) pick_best(res, labels, lab);
o8 = best('C8');  o6 = best('C6');
c8 = agent_ctrl(o8,P);   op8 = eval_opts(o8.cfg,C);
fop = @() fopid_ctrl(gains.fopid, gains.pf);

te = pr.idx_test(1:20);  Wte = pr.W(:,:,te);  np = numel(te);

fprintf('\n########## PHASE 6 : STUDIES ##########\n');

% =====================================================================
% 1. Parameter robustness: +/-50% on H2, D, Tg, Tt
% =====================================================================
fprintf('\n--- 1. Parameter robustness (+/-50%%) ---\n');
fields = {'H2','D','Tg','Tt'};
facs   = [0.5 0.75 1.0 1.25 1.5];
ROB = zeros(numel(fields), numel(facs), 2);
fprintf('   %-5s %-8s %-12s %-12s\n','param','factor','C8 ITAE','FOPID ITAE');
for f = 1:numel(fields)
    for g = 1:numel(facs)
        Pv = P;  Pv.(fields{f}) = P.(fields{f})*facs(g);
        Pv = rebuild_AB(Pv);
        a = mean_metric(c8, Wte, Pv, op8, np);
        b = mean_metric(fop(), Wte, Pv, struct('C',C), np);
        ROB(f,g,:) = [a b];
        fprintf('   %-5s %-8.2f %-12.5f %-12.5f\n', fields{f}, facs(g), a, b);
    end
end

% =====================================================================
% 2. Disturbance-intensity sensitivity  (equivalent to varying alpha)
% =====================================================================
% sigma_s scales as (Ts/900)^alpha, so multiplying the fluctuation amplitude by
% kappa is EXACTLY equivalent to alpha' = alpha + ln(kappa)/ln(Ts/900).
fprintf('\n--- 2. Disturbance-intensity sensitivity ---\n');
lnr   = log(P.Ts/900);
kaps  = [0.38 1.0 2.66];
alphs = pr.CFG.alpha.wind + log(kaps)/lnr;
SENS = zeros(numel(kaps),2);
fprintf('   %-8s %-9s %-12s %-12s\n','kappa','alpha_eq','C8 ITAE','FOPID ITAE');
for i = 1:numel(kaps)
    Wk = regen_profiles(pr, P, kaps(i), np, 7000+i);
    SENS(i,:) = [mean_metric(c8, Wk, P, op8, np), ...
                 mean_metric(fop(), Wk, P, struct('C',C), np)];
    fprintf('   %-8.2f %-9.3f %-12.5f %-12.5f\n', kaps(i), alphs(i), SENS(i,1), SENS(i,2));
end

% =====================================================================
% 3. False data injection on the transmitted channel
% =====================================================================
fprintf('\n--- 3. False data injection ---\n');
mags = [0 0.05 0.10 0.20 0.40];
FDI = zeros(numel(mags),3);
fprintf('   %-9s %-14s %-14s %-14s\n','bias[Hz]','C8 (fid+filt)','C8 no filter','C6 (neither)');
for i = 1:numel(mags)
    atk = @(x,k) x + [mags(i)*sign(sin(k/23)); zeros(P.nx-1,1)];
    o_a = op8;              o_a.attack = atk;
    o_b = op8;              o_b.attack = atk;  o_b.filter = false;
    o_c = eval_opts(o6.cfg,C);  o_c.attack = atk;
    FDI(i,:) = [mean_metric(c8, Wte, P, o_a, np), ...
                mean_metric(c8, Wte, P, o_b, np), ...
                mean_metric(agent_ctrl(o6,P), Wte, P, o_c, np)];
    fprintf('   %-9.2f %-14.5f %-14.5f %-14.5f\n', mags(i), FDI(i,1), FDI(i,2), FDI(i,3));
end

% =====================================================================
% FIGURES
% =====================================================================
f9 = figure('Color','w','Position',[80 80 900 340],'Name','robustness');
subplot(1,3,1); hold on;
for f = 1:numel(fields)
    plot(facs, ROB(f,:,1),'o-','LineWidth',1.3,'DisplayName',fields{f});
end
grid on; xlabel('parameter factor'); ylabel('ITAE'); title('Proposed (C8)');
legend('Location','best'); legend boxoff;

subplot(1,3,2); hold on;
for f = 1:numel(fields)
    plot(facs, ROB(f,:,2),'s--','LineWidth',1.3,'DisplayName',fields{f});
end
grid on; xlabel('parameter factor'); ylabel('ITAE'); title('FOPID');
legend('Location','best'); legend boxoff;

subplot(1,3,3);
plot(mags, FDI(:,1),'o-','LineWidth',1.5); hold on;
plot(mags, FDI(:,2),'s--','LineWidth',1.5);
plot(mags, FDI(:,3),'^:','LineWidth',1.5);
grid on; xlabel('injected bias [Hz]'); ylabel('ITAE');
title('False data injection');
legend('fidelity+filter','no filter','neither','Location','northwest'); legend boxoff;
save_fig(f9, root, 'fig9_robustness');

% Monte Carlo distribution from s13
f6 = figure('Color','w','Position',[80 80 620 380],'Name','montecarlo');
D = []; G = [];
for i = 1:numel(Se.E)
    D = [D; Se.ALL{i}.m(:,1)];                         %#ok<AGROW>
    G = [G; repmat({Se.E{i}.name}, size(Se.ALL{i}.m,1), 1)]; %#ok<AGROW>
end
boxchart(categorical(G), D);
grid on; ylabel('ITAE'); title(sprintf('Distribution over %d held-out profiles', ...
        size(Se.ALL{1}.m,1)));
save_fig(f6, root, 'fig6_montecarlo');

save(fullfile(ensure_dir(root,'results'),'studies.mat'), ...
     'ROB','SENS','FDI','fields','facs','kaps','alphs','mags');
fprintf('\n   saved results/studies.mat\n');
fprintf('   figures: fig9_robustness, fig6_montecarlo\n');
fprintf('=======================================\n\n');
end

% ======================================================================
function o = pick_best(res, labels, lab)
idx = find(strcmp(labels,lab));
fr  = cellfun(@(k) mean(res{k}.curve(end-9:end)), num2cell(idx));
[~,ib] = max(fr);  o = res{idx(ib)};
end

function v = mean_metric(ctrl, W, P, opts, np)
a = zeros(np,1);
for p = 1:np
    c = ctrl;  c.state = [];
    M = run_episode(c, W(:,:,p), P, opts);
    a(p) = M.ITAE;
    if M.diverged, a(p) = 1e3; end
end
v = mean(a);
end

function P = rebuild_AB(P)
%REBUILD_AB  Recompute A,B,E after a parameter perturbation.
A = zeros(P.nx);  B = zeros(P.nx,P.nu);  E = zeros(P.nx,P.nw);
A(1,1) = -P.D/P.H2;
A(1,2)=1/P.H2; A(1,4)=1/P.H2; A(1,5)=1/P.H2; A(1,6)=1/P.H2;
E(1,1)=-1/P.H2; E(1,2)=1/P.H2; E(1,3)=1/P.H2;
A(2,2) = -1/P.Tt;  A(2,3) = 1/P.Tt;
A(3,1) = -1/(P.R*P.Tg);  A(3,3) = -1/P.Tg;  B(3,1) = 1/P.Tg;
A(4,4) = -1/P.Tfc;  B(4,2) = 1/P.Tfc;
A(5,5) = -1/P.Tbess; B(5,3) = 1/P.Tbess;
A(6,6) = -1/P.Tev;  B(6,4) = 1/P.Tev;
A(7,1) = 1;
P.A = A;  P.B = B;  P.E = E;
end

function W = regen_profiles(pr, P, kappa, np, seed)
%REGEN_PROFILES  Rebuild profiles with the OU fluctuation scaled by kappa.
N  = pr.N;  CFG = pr.CFG;
rs = RandStream('mt19937ar','Seed',seed);
W  = zeros(N,3,np);
sc = [CFG.load_nom, CFG.pv_rated, CFG.wt_rated];
ks = {'load','pv','wind'};
for p = 1:np
    for c = 1:3
        ou = pr.ou.(ks{c});  ou.sigma_s = ou.sigma_s*kappa;
        ou.b = ou.sigma_s*sqrt(1-ou.a^2);
        W(:,c,p) = sc(c)*ou_path(ou, N, rs);
    end
    mag = CFG.step_min + (CFG.step_max-CFG.step_min)*rand(rs);
    if rand(rs) < 0.5, mag = -mag; end
    kt = round((CFG.step_t(1) + diff(CFG.step_t)*rand(rs))/P.Ts);
    W(kt:end,1,p) = W(kt:end,1,p) + mag;
end
end

function ctrl = fopid_ctrl(g, pf)
ctrl.step = @ctrl_fopid;
ctrl.state = struct('g',g(1:3),'pf',pf,'fi',oustaloup(-g(4),1e-3,1e3,5), ...
                    'fd',oustaloup(g(5),1e-3,1e3,5));
end
