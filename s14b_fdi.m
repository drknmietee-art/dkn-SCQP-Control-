function s14b_fdi()
%S14B_FDI  Re-run ONLY the false-data-injection study and rebuild Fig. 9.
%
%   The first pass of s14_studies produced identical ITAE at every bias level
%   because the RUN_EPISODE on the path predated the injection hook, so
%   opts.attack was silently ignored. This script is SELF-CONTAINED: it carries
%   its own copy of the harness (local function EPISODE below, identical to
%   run_episode.m plus the injection hook), so nothing else has to be replaced.
%
%   Requires only: s01_microgrid_params, agent_ctrl, eval_opts, quantum_policy,
%   qsim_forward, fidelity_trigger, safety_filter, plant_step, save_fig, and
%   results/{clf,profiles,trained,studies}.mat
%
%   Runtime: 5 bias levels x 3 configurations x 20 profiles, a few minutes.
clc; rng(0);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
Sc = load(fullfile(root,'results','clf.mat'));       C  = Sc.C;
Sp = load(fullfile(root,'results','profiles.mat'));  pr = Sp.profiles;
St = load(fullfile(root,'results','trained.mat'));   res = St.res;
Ss = load(fullfile(root,'results','studies.mat'));

labels = cellfun(@(r) r.cfg.label, res, 'UniformOutput', false);
o8 = pick_best(res, labels, 'C8');
o6 = pick_best(res, labels, 'C6');
c8 = agent_ctrl(o8,P);  op8 = eval_opts(o8.cfg,C);
c6 = agent_ctrl(o6,P);  op6 = eval_opts(o6.cfg,C);

te = pr.idx_test(1:20);  Wte = pr.W(:,:,te);  np = numel(te);

fprintf('\n--- 3. False data injection (corrected) ---\n');
fprintf('   harness: local EPISODE inside s14b_fdi (injection hook active)\n\n');
mags = [0 0.05 0.10 0.20 0.40];
FDI  = zeros(numel(mags),3);
fprintf('   %-9s %-14s %-14s %-14s\n', ...
        'bias[Hz]','C8 (fid+filt)','C8 no filter','C6 (neither)');
for i = 1:numel(mags)
    atk  = @(x,k) x + [mags(i)*sign(sin(k/23)); zeros(P.nx-1,1)];
    o_a  = op8;  o_a.attack = atk;
    o_b  = op8;  o_b.attack = atk;  o_b.filter = false;
    o_c  = op6;  o_c.attack = atk;
    FDI(i,:) = [mean_metric(c8, Wte, P, o_a, np), ...
                mean_metric(c8, Wte, P, o_b, np), ...
                mean_metric(c6, Wte, P, o_c, np)];
    fprintf('   %-9.2f %-14.5f %-14.5f %-14.5f\n', mags(i), FDI(i,:));
end
if all(abs(FDI(:,1)-FDI(1,1)) < 1e-9) && all(abs(FDI(:,3)-FDI(1,3)) < 1e-9)
    warning(['Every column is still flat across bias levels. That should be ' ...
             'impossible with the local harness -- report this.']);
end

% ---- rebuild Fig. 9 with the corrected third panel -----------------------
ROB = Ss.ROB;  facs = Ss.facs;  fields = Ss.fields;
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
legend('fidelity+filter','no filter','neither','Location','northwest');
legend boxoff;
save_fig(f9, root, 'fig9_robustness');

S = Ss;  S.FDI = FDI;  S.mags = mags;
save(fullfile(root,'results','studies.mat'), '-struct', 'S');
fprintf('\n   updated results/studies.mat and fig9_robustness\n');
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
    M = episode(ctrl, W(:,:,p), P, opts);
    a(p) = M.ITAE;
    if M.diverged, a(p) = 1e3; end
end
v = mean(a);
end

% ======================================================================
function M = episode(ctrl, W, P, opts)
%EPISODE  Local copy of run_episode with the false-data-injection hook.
%   Kept identical to run_episode.m so the numbers stay comparable with s13.
g = @(f,d) getfielddef(opts,f,d);
trig   = g('trigger','none');
delta  = g('delta',0.01);   delta0 = g('delta0',1e-4);
normthr= g('normthr',0.05);
usefilt= g('filter',false);
use_w  = g('use_w',false);
attack = g('attack',[]);
nd     = g('delay_steps',0);
C      = g('C',[]);

N  = size(W,1);
X  = zeros(N+1,P.nx);  U = zeros(N,P.nu);
ev = false(N,1);       Vd = zeros(N,1);    Vb = zeros(N,1);

x  = zeros(P.nx,1);  xk = x;  aux = [];  cs = ctrl.state;
buf = zeros(P.nx, max(nd,1)+1);

for k = 1:N
    buf = [x, buf(:,1:end-1)];
    xm  = buf(:, min(nd+1, size(buf,2)));

    % ---- false-data injection on the transmitted channel ----------------
    if ~isempty(attack), xm = attack(xm, k); end

    switch trig
        case 'fidelity'
            fire = fidelity_trigger(xm, xk, delta, delta0, P);
        case 'norm'
            fire = norm((xm-xk)./P.xscale(:)) >= normthr;
        otherwise
            fire = true;
    end
    if fire || k == 1, xk = xm; ev(k) = true; end

    [a, cs] = ctrl.step(xk, cs, P);
    a = min(max(a(:), P.umin(:)), P.umax(:));

    w = W(k,:).';
    if usefilt && ~isempty(C)
        u = safety_filter(xk, a, w, C, P, use_w);
    else
        u = a;
    end
    U(k,:) = u.';

    if ~isempty(C)
        V  = x.'*C.P*x;
        Vd(k) = 2*x.'*C.P*(P.A*x + P.B*u + P.E*w);
        Vb(k) = -C.c*V + C.sigma*(w.'*w);
    end

    [x, aux] = plant_step(x, u, w, P, aux);
    X(k+1,:) = x.';
    if ~isfinite(x(1)) || abs(x(1)) > 5, break; end
end

n  = min(k, N);
df = X(1:n+1,1);
t  = (0:n).'*P.Ts;
M.diverged  = (n < N) || ~isfinite(df(end));
M.ITAE      = sum(t.*abs(df))*P.Ts;
M.nadir     = min(df);
M.transfrac = sum(ev(1:n))/n;
if ~isempty(C)
    M.viol_frac = mean(Vd(1:n) > Vb(1:n) + 1e-9);
else
    M.viol_frac = NaN;
end
end

function v = getfielddef(s,f,d)
if isfield(s,f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
