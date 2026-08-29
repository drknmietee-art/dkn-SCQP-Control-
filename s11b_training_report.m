function s11b_training_report()
%S11B_TRAINING_REPORT  Reconstruct the Phase 5 training summary from
%   results/trained.mat. Everything the s11 console printed is derivable from
%   the saved return curves, so losing that console costs nothing.
clc;
root = fileparts(fileparts(mfilename('fullpath')));
S = load(fullfile(root,'results','trained.mat'));  res = S.res;

labels = cellfun(@(r) r.cfg.label, res, 'UniformOutput', false);
uq     = unique(labels,'stable');
nep    = numel(res{1}.curve);

fprintf('\n########## PHASE 5 : TRAINING REPORT (reconstructed) ##########\n');
fprintf('   %d runs, %d episodes x %d steps each\n\n', ...
        numel(res), nep, res{1}.cfg.nstep);

fprintf('   %-5s %-8s %-6s %-8s %-10s %-10s %-10s %-8s\n', ...
        'cfg','policy','filt','trig','nparam','final','best','conv@');
for i = 1:numel(uq)
    idx = find(strcmp(labels,uq{i}));
    for k = idx(:).'
        r = res{k};  c = r.curve(:);
        fin = mean(c(end-9:end));
        % convergence episode: first ep after which the running mean stays
        % within 5% of the final level
        thr = fin - 0.05*abs(fin);  cm = movmean(c,10);
        ce  = find(cm >= thr, 1);  if isempty(ce), ce = nep; end
        fprintf('   %-5s %-8s %-6d %-8s %-10d %-10.2f %-10.2f %-8d\n', ...
            r.cfg.label, r.cfg.policy, r.cfg.filter, r.cfg.trigger, ...
            r.nparam, fin, max(c), ce);
    end
end

fprintf('\n--- seed spread (mean of last 10 episodes) ---\n');
fprintf('   %-5s %-28s %-10s %-10s %-8s\n','cfg','seeds','mean','std','std[%%]');
for i = 1:numel(uq)
    idx = find(strcmp(labels,uq{i}));
    v   = cellfun(@(k) mean(res{k}.curve(end-9:end)), num2cell(idx));
    fprintf('   %-5s %-28s %-10.2f %-10.2f %-8.2f\n', uq{i}, ...
            mat2str(round(v(:).',2)), mean(v), std(v), 100*std(v)/abs(mean(v)));
end

fprintf('\n--- parameter count (quantum vs classical actor) ---\n');
npq = []; npc = [];
for k = 1:numel(res)
    if strcmp(res{k}.cfg.policy,'quantum'), npq(end+1) = res{k}.nparam; %#ok<AGROW>
    else,                                   npc(end+1) = res{k}.nparam; %#ok<AGROW>
    end
end
if ~isempty(npq) && ~isempty(npc)
    fprintf('   quantum actor   : %d trainable parameters\n', npq(1));
    fprintf('   classical actor : %d trainable parameters\n', npc(1));
    fprintf('   reduction       : %.1fx\n', npc(1)/npq(1));
end

% --- training curves, mean over seeds, with per-seed band
f = figure('Color','w','Position',[80 80 560 380],'Name','training');
hold on;
for i = 1:numel(uq)
    idx = find(strcmp(labels,uq{i}));
    cur = cell2mat(cellfun(@(k) res{k}.curve(:), num2cell(idx), ...
                           'UniformOutput', false).');
    plot(mean(cur,2),'LineWidth',1.4,'DisplayName',uq{i});
end
grid on; xlabel('episode'); ylabel('return');
legend('Location','southeast'); legend boxoff;
title('Training convergence (mean of 3 seeds)');
save_fig(f, root, 'fig4_training');
fprintf('\n   figure: fig4_training\n');
fprintf('###############################################################\n\n');
end
