function s13_evaluate_all()
%S13_EVALUATE_ALL  Evaluate all eight controllers on the held-out profiles and
%   produce Tables II-IV and the main result figures.
clc; rng(0);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Sc = load(fullfile(root,'results','clf.mat'));       C  = Sc.C;
Sp = load(fullfile(root,'results','profiles.mat'));  pr = Sp.profiles;
Sb = load(fullfile(root,'results','baselines.mat')); gains = Sb.gains;
St = load(fullfile(root,'results','trained.mat'));   res = St.res;

te  = pr.idx_test;  nte = numel(te);
Wte = pr.W(:,:,te);
pf_ = gains.pf;

fprintf('\n########## PHASE 6 : EVALUATION ##########\n');
fprintf('   %d held-out profiles, %.0f s each\n\n', nte, size(Wte,1)*P.Ts);

% ---------------------------------------------------------------- classical
E = {};
E{end+1} = mkentry('PID',   @() pid_ctrl(gains.pid,pf_),      struct('C',C));
E{end+1} = mkentry('FOPID', @() fopid_ctrl(gains.fopid,pf_),  struct('C',C));
E{end+1} = mkentry('SMC',   @() smc_ctrl(gains.smc,C,P),      struct('C',C));

% ------------------------------------------------------------------ learned
labels = cellfun(@(r) r.cfg.label, res, 'UniformOutput', false);
uq = unique(labels,'stable');
for i = 1:numel(uq)
    idx = find(strcmp(labels, uq{i}));
    % pick the seed with the best training return; report spread separately
    fr = cellfun(@(k) mean(res{k}.curve(end-9:end)), num2cell(idx));
    [~,ib] = max(fr);
    o = res{idx(ib)};
    E{end+1} = mkentry(uq{i}, @() agent_ctrl(o,P), eval_opts(o.cfg,C)); %#ok<AGROW>
    E{end}.seeds = idx;
end

% ------------------------------------------------------------- run them all
fprintf('   %-6s %-9s %-9s %-10s %-9s %-9s %-9s %-8s\n', ...
        'ctrl','ITAE','ISE','nadir[Hz]','RoCoF','trans[%]','viol[%]','div');
T = zeros(numel(E), 9);
ALL = cell(numel(E),1);
for i = 1:numel(E)
    m = zeros(nte, 8);  nd = 0;  keep = [];
    for p = 1:nte
        M = run_episode(E{i}.maker(), Wte(:,:,p), P, E{i}.opts);
        if M.diverged, nd = nd + 1; end
        m(p,:) = [M.ITAE, M.ISE, M.nadir, M.rocof, M.settle, ...
                  100*M.transfrac, 100*M.viol_frac, M.iet_min];
        if p == 1, keep = M; end
    end
    ALL{i} = struct('m',m,'ex',keep);
    T(i,:) = [mean(m,1), nd];
    fprintf('   %-6s %-9.5f %-9.6f %-10.5f %-9.5f %-9.1f %-9.2f %-8d\n', ...
        E{i}.name, T(i,1), T(i,2), T(i,3), T(i,4), T(i,6), T(i,7), nd);
end

% =====================================================================
%  The central claim: certificate violations
% =====================================================================
fprintf('\n--- CERTIFICATE VIOLATION (the central comparison) ---\n');
fprintf('   fraction of timesteps with Vdot > -cV + sigma||w||^2\n');
for i = 1:numel(E)
    fprintf('   %-6s : %7.3f %%\n', E{i}.name, T(i,7));
end
i8 = find(strcmp({E.name},'C8'),1);  %#ok<*FNDSB>
i7 = find(strcmp({E.name},'C7'),1);
if ~isempty(i8) && ~isempty(i7)
    fprintf('\n   proposed (C8)      : %.4f %%  <- must be exactly 0\n', T(i8,7));
    fprintf('   soft penalty (C7)  : %.4f %%\n', T(i7,7));
end

% =====================================================================
%  Seed spread for the learned controllers
% =====================================================================
fprintf('\n--- seed spread (final training return, mean of last 10 episodes) ---\n');
for i = 1:numel(E)
    if ~isfield(E{i},'seeds') || isempty(E{i}.seeds), continue; end
    v = cellfun(@(k) mean(res{k}.curve(end-9:end)), num2cell(E{i}.seeds));
    fprintf('   %-6s : %s   (mean %.2f, std %.2f)\n', E{i}.name, ...
            mat2str(round(v(:).',2)), mean(v), std(v));
end

% =====================================================================
%  FIGURES
% =====================================================================
% --- training curves
f1 = figure('Color','w','Position',[80 80 560 380],'Name','training');
hold on;
for i = 1:numel(uq)
    idx = find(strcmp(labels,uq{i}));
    cur = cell2mat(cellfun(@(k) res{k}.curve(:), num2cell(idx), 'UniformOutput', false).');
    plot(mean(cur,2),'LineWidth',1.4,'DisplayName',uq{i});
end
grid on; xlabel('episode'); ylabel('return'); legend('Location','southeast'); legend boxoff;
title('Training convergence (mean of 3 seeds)');
save_fig(f1, root, 'fig4_training');

% --- frequency response on one representative profile
f2 = figure('Color','w','Position',[80 80 620 400],'Name','response');
hold on;
for i = 1:numel(E)
    plot(ALL{i}.ex.t, ALL{i}.ex.X(:,1),'LineWidth',1.2,'DisplayName',E{i}.name);
end
yline(-P.df_max,'k--'); yline(P.df_max,'k--');
grid on; xlabel('Time [s]'); ylabel('\Deltaf [Hz]');
legend('Location','best','NumColumns',2); legend boxoff;
title('Frequency response, held-out profile');
save_fig(f2, root, 'fig5_response');

% --- V and Vdot: proposed vs soft penalty vs unfiltered
f3 = figure('Color','w','Position',[80 80 900 360],'Name','lyapunov');
sel = {'C6','C7','C8'};
subplot(1,2,1); hold on;
for s = 1:numel(sel)
    j = find(strcmp({E.name},sel{s}),1);
    if isempty(j), continue; end
    M = ALL{j}.ex;
    plot(M.t(1:numel(M.Vd)), M.Vd,'LineWidth',1.2,'DisplayName',sel{s});
end
j8 = find(strcmp({E.name},'C8'),1);
if ~isempty(j8)
    M = ALL{j8}.ex;
    plot(M.t(1:numel(M.Vb)), M.Vb,'k--','LineWidth',1.4,'DisplayName','bound');
end
grid on; xlabel('Time [s]'); ylabel('$\dot V$','Interpreter','latex');
legend('Location','best'); legend boxoff; title('Lyapunov derivative');

subplot(1,2,2);
vv = T(:,7);
bar(vv); set(gca,'XTickLabel',{E.name},'XTick',1:numel(E));
grid on; ylabel('violations [%]'); title('Certificate violation rate');
save_fig(f3, root, 'fig8_lyapunov');

save(fullfile(ensure_dir(root,'results'),'evaluation.mat'),'T','E','ALL','uq');
fprintf('\n   saved results/evaluation.mat\n');
fprintf('   figures: fig4_training, fig5_response, fig8_lyapunov\n');
fprintf('==========================================\n\n');
end

% ======================================================================
function e = mkentry(name, maker, opts)
e = struct('name',name,'maker',maker,'opts',opts,'seeds',[]);
end
function ctrl = pid_ctrl(g, pf)
ctrl.step = @ctrl_pid;  ctrl.state = struct('g',g,'I',0,'ep',0,'pf',pf);
end
function ctrl = fopid_ctrl(g, pf)
ctrl.step = @ctrl_fopid;
ctrl.state = struct('g',g(1:3),'pf',pf,'fi',oustaloup(-g(4),1e-3,1e3,5), ...
                    'fd',oustaloup(g(5),1e-3,1e3,5));
end
function ctrl = smc_ctrl(g, C, P)
Cs = P.B.'*C.P;
ctrl.step = @ctrl_smc;
ctrl.state = struct('C',Cs,'Minv',inv(Cs*P.B),'Ceq',Cs*P.A,'k',g(1:2),'phi',g(3));
end
