function s11_train_all(nworkers, nep)
%S11_TRAIN_ALL  Train every learning-based controller in the study.
%
%   s11_train_all              4 workers, 150 episodes  (recommended defaults)
%   s11_train_all(8, 250)      original settings
%
%   WHY THE DEFAULTS CHANGED.  Eight MATLAB workers on a 12 GB machine sit right
%   at the memory ceiling: each worker process carries a ~1.5 GB baseline, so the
%   pool alone can consume the whole of RAM and push the machine into swap, at
%   which point everything crawls. Four workers usually finish sooner than eight
%   on this hardware despite running fewer jobs at once. Check Task Manager: if
%   memory is pinned near 100% with heavy disk activity, that is the cause.
%
%   Three further changes make a long run recoverable and observable:
%     * each run saves its own results/run_<label>_<seed>.mat the moment it
%       finishes, so a crash at run 17 does not discard the first 16;
%     * progress streams through a DataQueue, because fprintf inside parfor is
%       buffered and can make a working run look frozen;
%     * s12_collect_runs assembles trained.mat from the per-run files.

if nargin < 1 || isempty(nworkers), nworkers = 4;   end
if nargin < 2 || isempty(nep),      nep      = 150; end

clc;
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Sc   = load(fullfile(root,'results','clf.mat'));        C  = Sc.C;
Sp   = load(fullfile(root,'results','profiles.mat'));   pr = Sp.profiles;
rdir = ensure_dir(root,'results');

if exist(fullfile(root,'results','trigger_sweep.mat'),'file')
    St = load(fullfile(root,'results','trigger_sweep.mat'));
    delta = St.dsel;  normthr = St.nthr;
else
    warning('trigger_sweep.mat not found; run s08 first.');
    delta = 0.01;  normthr = 0.128;
end

base = struct('nep',nep,'nstep',600,'batch',64,'dpol',4, ...
              'lr_a',1e-3,'lr_c',1e-3,'gamma',0.99,'tau',0.005, ...
              'noise0',0.20,'noise_end',0.02, ...
              'rho1',100,'rho2',1,'rho3',0.1,'rho4',1000, ...
              'lam_pen',2.0,'delta',delta,'delta0',1e-4,'normthr',normthr, ...
              'policy','quantum','filter',false,'softpen',false,'trigger','none');

specs = { ...
  'C4' ,'classical',false,false,'none'     ; ...
  'C5' ,'classical',false,false,'norm'     ; ...
  'C6' ,'quantum'  ,false,false,'none'     ; ...
  'C7' ,'quantum'  ,false,true ,'none'     ; ...
  'C8a','quantum'  ,true ,false,'none'     ; ...
  'C8' ,'quantum'  ,true ,false,'fidelity' };
seeds = [1 2 3];

% ---- build the job list, skipping anything already finished --------------
cfgs = {};
for i = 1:size(specs,1)
    for sd = seeds
        f = fullfile(rdir, sprintf('run_%s_%d.mat', specs{i,1}, sd));
        if exist(f,'file')
            fprintf('   skipping %-4s seed %d (already done)\n', specs{i,1}, sd);
            continue;
        end
        c = base;
        c.label=specs{i,1}; c.policy=specs{i,2}; c.filter=specs{i,3};
        c.softpen=specs{i,4}; c.trigger=specs{i,5}; c.seed=sd;
        cfgs{end+1} = c; %#ok<AGROW>
    end
end
nrun = numel(cfgs);
if nrun == 0
    fprintf('\n   All runs already present. Run s12_collect_runs.\n\n'); return;
end

% ---- quantum runs first so the expensive jobs start immediately ----------
isq  = cellfun(@(c) strcmp(c.policy,'quantum'), cfgs);
cfgs = [cfgs(isq), cfgs(~isq)];

fprintf('\n########## PHASE 5 : TRAINING ##########\n');
fprintf('   %d runs to do, %d episodes x %d steps, actor update every %d\n', ...
        nrun, base.nep, base.nstep, base.dpol);
fprintf('   workers: %d   (physical cores: %d)\n', nworkers, feature('numcores'));
fprintf('   quantum jobs are dispatched first\n\n');

pool = gcp('nocreate');
if ~isempty(pool) && pool.NumWorkers ~= nworkers, delete(pool); pool = []; end
if isempty(pool), parpool('Processes', nworkers); end

q = parallel.pool.DataQueue;
afterEach(q, @(d) fprintf('   %-4s seed %d : episode %3d/%d   return %10.2f\n', ...
                          d.label, d.seed, d.ep, d.nep, d.ret));

tall = tic;
parfor r = 1:nrun
    t0 = tic;
    o = train_agent(cfgs{r}, P, C, pr, q);
    o.wall = toc(t0);
    parsave(fullfile(rdir, sprintf('run_%s_%d.mat', cfgs{r}.label, cfgs{r}.seed)), o);
    fprintf('   >>> FINISHED %-4s seed %d in %.1f min\n', ...
            cfgs{r}.label, cfgs{r}.seed, o.wall/60);
end
fprintf('\n   total wall clock: %.2f h\n', toc(tall)/3600);
fprintf('   next: s12_collect_runs\n');
fprintf('========================================\n\n');
end

function parsave(f, o) %#ok<INUSD>
save(f, 'o', '-v7.3');
end
