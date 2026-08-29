function s11a_smoke_test()
%S11A_SMOKE_TEST  Short run of every training configuration BEFORE committing
%   to the multi-hour sweep. Verifies that each config executes, that the
%   parameters actually move, that returns are finite, and measures the real
%   per-episode cost so the full run can be timed accurately.
%
%   Run this before s11_train_all. It takes a couple of minutes.

clc;
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Sc   = load(fullfile(root,'results','clf.mat'));      C  = Sc.C;
Sp   = load(fullfile(root,'results','profiles.mat')); pr = Sp.profiles;
if exist(fullfile(root,'results','trigger_sweep.mat'),'file')
    St = load(fullfile(root,'results','trigger_sweep.mat'));
    delta = St.dsel;  normthr = St.nthr;
else
    delta = 0.05;  normthr = 0.15;
end

base = struct('nep',4,'nstep',200,'batch',32,'dpol',4, ...
              'lr_a',1e-3,'lr_c',1e-3,'gamma',0.99,'tau',0.005, ...
              'noise0',0.20,'noise_end',0.02, ...
              'rho1',100,'rho2',1,'rho3',0.1,'rho4',1000, ...
              'lam_pen',2.0,'delta',delta,'delta0',1e-4,'normthr',normthr, ...
              'seed',1,'policy','quantum','filter',false,'softpen',false,'trigger','none');

specs = { ...
  'C4' ,'classical',false,false,'none'     ; ...
  'C5' ,'classical',false,false,'norm'     ; ...
  'C6' ,'quantum'  ,false,false,'none'     ; ...
  'C7' ,'quantum'  ,false,true ,'none'     ; ...
  'C8a','quantum'  ,true ,false,'none'     ; ...
  'C8' ,'quantum'  ,true ,false,'fidelity' };

fprintf('\n########## PHASE 5 : SMOKE TEST ##########\n');
fprintf('   %d episodes x %d steps per config (full run uses 250 x 600)\n\n', ...
        base.nep, base.nstep);
fprintf('   %-5s %-11s %-8s %-12s %-12s %-10s %-8s\n', ...
        'cfg','policy','nparam','return(1)','return(end)','moved','s/ep');

ok = true(size(specs,1),1);
tpe = zeros(size(specs,1),1);
for i = 1:size(specs,1)
    c = base;
    c.label=specs{i,1}; c.policy=specs{i,2}; c.filter=specs{i,3};
    c.softpen=specs{i,4}; c.trigger=specs{i,5};

    if strcmp(c.policy,'quantum')
        Q0 = qsim_init(P.nx,3);  A0 = init_policy_params(Q0,P.nu,c.seed);
        p0 = [A0.theta(:); A0.Wout(:); A0.b(:)];
    else
        n0 = mlp_init([P.nx 64 64 P.nu], c.seed);
        p0 = cell2mat(cellfun(@(m) m(:), [n0.W,n0.b], 'UniformOutput', false).');
    end

    t0 = tic;
    try
        o = train_agent(c, P, C, pr);
    catch ME
        fprintf('   %-5s *** ERROR: %s\n', c.label, ME.message);
        fprintf('        at %s line %d\n', ME.stack(1).name, ME.stack(1).line);
        ok(i) = false;  continue;
    end
    tpe(i) = toc(t0)/c.nep;

    if strcmp(c.policy,'quantum')
        p1 = [o.A.theta(:); o.A.Wout(:); o.A.b(:)];
    else
        p1 = cell2mat(cellfun(@(m) m(:), [o.actor.W,o.actor.b], 'UniformOutput', false).');
    end
    moved = norm(p1-p0)/max(norm(p0),eps);
    fin   = all(isfinite(o.curve));
    ok(i) = fin && moved > 1e-6;

    fprintf('   %-5s %-11s %-8d %-12.2f %-12.2f %-10.3e %-8.2f %s\n', ...
        c.label, c.policy, o.nparam, o.curve(1), o.curve(end), moved, tpe(i), ...
        tern(ok(i),'','<-- CHECK'));
end

% ---- projected cost of the full sweep ------------------------------------
scale = (250*600)/(base.nep*base.nstep) * (64/base.batch);
tq = mean(tpe(3:6))*base.nep*scale;      % per quantum run, seconds
tc = mean(tpe(1:2))*base.nep*scale;
nc = feature('numcores');
fprintf('\n--- projected cost of s11_train_all ---\n');
fprintf('   per quantum run   : %.2f h\n', tq/3600);
fprintf('   per classical run : %.2f h\n', tc/3600);
fprintf('   12 quantum + 6 classical on %d workers: %.2f h wall clock\n', ...
        nc, (12*tq + 6*tc)/nc/3600);
fprintf('   (scaled from the smoke settings; treat as an estimate)\n');

fprintf('\n==================== SMOKE TEST ====================\n');
if all(ok)
    fprintf('   ALL CONFIGS RUN AND LEARN. Safe to launch s11_train_all.\n');
else
    fprintf('   *** SOME CONFIGS FAILED - send me this output before the long run. ***\n');
end
fprintf('===================================================\n\n');
end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
