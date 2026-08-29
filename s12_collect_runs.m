function s12_collect_runs()
%S12_COLLECT_RUNS  Assemble results/trained.mat from the per-run files written
%   by s11_train_all. Safe to call at any time; reports what is missing.
clc;
root = fileparts(fileparts(mfilename('fullpath')));
rdir = fullfile(root,'results');
d = dir(fullfile(rdir,'run_*.mat'));
if isempty(d), error('no run_*.mat files found in results/'); end

res = cell(numel(d),1);  cfgs = cell(numel(d),1);
fprintf('\n   %-6s %-6s %-10s %-12s\n','cfg','seed','minutes','final return');
for k = 1:numel(d)
    S = load(fullfile(rdir, d(k).name));
    res{k} = S.o;  cfgs{k} = S.o.cfg;
    fprintf('   %-6s %-6d %-10.1f %-12.2f\n', S.o.cfg.label, S.o.cfg.seed, ...
            S.o.wall/60, S.o.curve(end));
end
labels = cellfun(@(c) c.label, cfgs, 'UniformOutput', false);
want = {'C4','C5','C6','C7','C8a','C8'};
fprintf('\n   seeds present per configuration:\n');
for i = 1:numel(want)
    n = sum(strcmp(labels, want{i}));
    fprintf('     %-4s : %d/3 %s\n', want{i}, n, tern(n<3,'  <-- incomplete',''));
end
base = cfgs{1};
save(fullfile(rdir,'trained.mat'),'res','cfgs','base','-v7.3');
fprintf('\n   saved results/trained.mat (%d runs)\n', numel(res));
fprintf('   next: s13_evaluate_all\n\n');
end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
