function s08_test_trigger()
%S08_TEST_TRIGGER  Phase-3 verification of Lemma 1, the fidelity trigger, and
%   the bandwidth/accuracy trade-off predicted by Theorem 3.
clc; rng(0);
P = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
S = load(fullfile(root,'results','clf.mat'));  C = S.C;
Sp = load(fullfile(root,'results','profiles.mat')); pr = Sp.profiles;

fprintf('\n########## PHASE 3 : FIDELITY EVENT TRIGGER ##########\n');
pass = true(1,6);
nq = P.nx;  a1 = 1/(4*nq);  a2 = pi^2/16;

% =====================================================================
% TEST 1 : Lemma 1 two-sided bound
% =====================================================================
N = 200000;
e = (2*rand(nq,N)-1) - (2*rand(nq,N)-1);
F = prod(cos((pi/4)*e).^2, 1);
omF = 1-F;  n2 = sum(e.^2,1);
lo_ok = all(omF >= a1*n2 - 1e-12);
hi_ok = all(omF <= a2*n2 + 1e-12);
pass(1) = lo_ok && hi_ok;
r = omF./max(n2,eps);
fprintf('\n--- TEST 1 : Lemma 1 ---\n');
fprintf('   a1 = %.6f   a2 = %.6f\n', a1, a2);
fprintf('   observed (1-F)/||e||^2 : min = %.6f  max = %.6f   [%s]\n', ...
        min(r), max(r), pf(pass(1)));

% =====================================================================
% TEST 2 : aliasing check
% =====================================================================
e_ext = zeros(nq,1); e_ext(1) = 2;
F_ok  = prod(cos((pi/4)*e_ext).^2);
F_bad = prod(cos((pi/2)*e_ext).^2);
pass(2) = F_ok < 1e-12 && F_bad > 1-1e-12;
fprintf('\n--- TEST 2 : aliasing ---\n');
fprintf('   half-angle, e_1 = 2 : F = %.3e  (visible)\n', F_ok);
fprintf('   full-angle, e_1 = 2 : F = %.3e  (BLIND)   [%s]\n', F_bad, pf(pass(2)));

% =====================================================================
% TEST 3 : saturation
% =====================================================================
sc = linspace(0,1,200);  e0 = 2*ones(nq,1)/sqrt(nq);
fs = arrayfun(@(a) 1-prod(cos((pi/4)*a*e0).^2), sc);
ns = arrayfun(@(a) norm(a*e0), sc);
pass(3) = fs(end) <= 1+1e-12 && all(diff(fs) >= -1e-12);
fprintf('\n--- TEST 3 : saturation ---\n');
fprintf('   bounded and monotone : %s   at ||e||=%.2f, 1-F = %.4f\n', ...
        pf(pass(3)), ns(end), fs(end));

% =====================================================================
% TEST 4 : delta sweep -- bandwidth versus accuracy (Theorem 3)
% =====================================================================
deltas = [0.002 0.005 0.01 0.02 0.05 0.10 0.20 0.35 0.50];
d0 = 1e-4;
np = 8;
Wte = pr.W(:,:,pr.idx_test(1:np));
SW = zeros(numel(deltas),6);

fprintf('\n--- TEST 4 : delta sweep (%d held-out profiles, %.0f s each) ---\n', ...
        np, size(Wte,1)*P.Ts);
fprintf('   %-8s %-9s %-11s %-11s %-11s %-11s\n', ...
        'delta','trans[%]','min IET[s]','tau_min[s]','ITAE','max|df|');
for i = 1:numel(deltas)
    acc = zeros(np,5);
    Mobs = 0;
    for p = 1:np
        ctrl.step  = @(x,cs,Pm) deal(-C.K*x, cs);      % certified backup law
        ctrl.state = [];
        o = struct('trigger','fidelity','delta',deltas(i),'delta0',d0,'C',C);
        Mm = run_episode(ctrl, Wte(:,:,p), P, o);
        acc(p,:) = [Mm.transfrac, Mm.iet_min, Mm.ITAE, max(abs(Mm.X(:,1))), Mm.ntrans];
        dX = diff(Mm.X,1,1)/P.Ts;
        Mobs = max(Mobs, max(vecnorm(dX./P.xscale(:).',2,2)));
    end
    tau_th = 4*sqrt(deltas(i)+d0)/(pi*max(Mobs,eps));
    SW(i,:) = [deltas(i), 100*mean(acc(:,1)), mean(acc(:,2)), tau_th, ...
               mean(acc(:,3)), mean(acc(:,4))];
    fprintf('   %-8.3f %-9.1f %-11.4f %-11.4f %-11.5f %-11.5f\n', SW(i,:));
end
% Theorem 2 must hold at every delta
pass(4) = all(SW(:,3) >= SW(:,4) - 1e-9);
fprintf('   observed min IET >= theoretical tau_min at every delta : %s\n', pf(pass(4)));
fprintf('   (M is estimated from the observed trajectories, not the\n');
fprintf('    worst-case bound, so tau_min here is the tight version)\n');

% pick the knee: largest delta whose max|df| stays within 1.5x the delta->0 value
ref = SW(1,6);
ok  = SW(:,6) <= 1.5*ref;
ibest = find(ok, 1, 'last');
dsel = SW(ibest,1);
fprintf('\n   recommended operating point: delta = %.3f\n', dsel);
fprintf('     transmissions = %.1f%% of periodic, max|df| = %.5f Hz\n', ...
        SW(ibest,2), SW(ibest,6));

% =====================================================================
% TEST 5 : fidelity versus norm trigger at MATCHED transmission rate
% =====================================================================
target = SW(ibest,2)/100;
lo = 1e-4; hi = 2;
for it = 1:40
    mid = sqrt(lo*hi);
    tf = 0;
    for p = 1:np
        ctrl.step = @(x,cs,Pm) deal(-C.K*x, cs);  ctrl.state = [];
        Mm = run_episode(ctrl, Wte(:,:,p), P, ...
             struct('trigger','norm','normthr',mid,'C',C));
        tf = tf + Mm.transfrac;
    end
    tf = tf/np;
    if tf > target, lo = mid; else, hi = mid; end
end
nthr = sqrt(lo*hi);
accF = zeros(np,2);  accN = zeros(np,2);
for p = 1:np
    ctrl.step = @(x,cs,Pm) deal(-C.K*x, cs);  ctrl.state = [];
    MF = run_episode(ctrl, Wte(:,:,p), P, ...
         struct('trigger','fidelity','delta',dsel,'delta0',d0,'C',C));
    MN = run_episode(ctrl, Wte(:,:,p), P, ...
         struct('trigger','norm','normthr',nthr,'C',C));
    accF(p,:) = [MF.ITAE, MF.transfrac];
    accN(p,:) = [MN.ITAE, MN.transfrac];
end
fprintf('\n--- TEST 5 : fidelity vs norm trigger at matched rate ---\n');
fprintf('   norm threshold matched to %.1f%% transmissions: %.5f\n', 100*target, nthr);
fprintf('   %-10s %-12s %-12s\n','trigger','ITAE','trans[%%]');
fprintf('   %-10s %-12.5f %-12.1f\n','fidelity', mean(accF(:,1)), 100*mean(accF(:,2)));
fprintf('   %-10s %-12.5f %-12.1f\n','norm',     mean(accN(:,1)), 100*mean(accN(:,2)));
pass(5) = true;
pass(6) = abs(mean(accF(:,2))-mean(accN(:,2))) < 0.05;

% =====================================================================
% FIGURE D
% =====================================================================
fig = figure('Color','w','Position',[100 100 950 640],'Name','Fig D: fidelity trigger');
sel = randperm(N,4000);
subplot(2,2,1);
loglog(n2(sel), omF(sel), '.','MarkerSize',3); hold on;
xx = logspace(log10(min(n2(sel))), log10(max(n2(sel))), 50);
loglog(xx, a1*xx,'r-','LineWidth',1.6); loglog(xx, a2*xx,'g-','LineWidth',1.6);
grid on; xlabel('||e||^2'); ylabel('1 - F'); title('Lemma 1: two-sided bound');
legend('samples','\alpha_1||e||^2','\alpha_2||e||^2','Location','northwest'); legend boxoff;

subplot(2,2,2);
plot(ns, fs,'LineWidth',1.6); hold on; plot(ns, ns/max(ns),'--','LineWidth',1.4);
grid on; xlabel('||e||'); ylabel('trigger signal');
title('1-F saturates; the norm does not');
legend('1 - F','||e|| (normalised)','Location','southeast'); legend boxoff;

subplot(2,2,3);
yyaxis left;  plot(SW(:,1), SW(:,2),'o-','LineWidth',1.5); ylabel('transmissions [%]');
yyaxis right; plot(SW(:,1), SW(:,6),'s-','LineWidth',1.5); ylabel('max |\Deltaf| [Hz]');
set(gca,'XScale','log'); grid on; xlabel('\delta');
title('Bandwidth vs accuracy');

subplot(2,2,4);
loglog(SW(:,1), SW(:,3),'o-','LineWidth',1.5); hold on;
loglog(SW(:,1), SW(:,4),'r--','LineWidth',1.5);
grid on; xlabel('\delta'); ylabel('inter-event time [s]');
title('Observed minimum vs Theorem 2');
legend('observed min IET','\tau_{min} bound','Location','northwest'); legend boxoff;

save_fig(fig, root, 'figD_trigger');
save(fullfile(ensure_dir(root,'results'),'trigger_sweep.mat'),'SW','dsel','nthr','accF','accN');

fprintf('\n==================== PHASE 3 : TRIGGER ====================\n');
nm = {'Lemma 1 bounds','no aliasing','saturation','Theorem 2 bound', ...
      'delta sweep ran','rates matched'};
for k=1:numel(pass), fprintf('   %-20s : %s\n', nm{k}, pf(pass(k))); end
fprintf('\n   %s\n', tern(all(pass),'FIDELITY TRIGGER VERIFIED.','*** CHECK - send output. ***'));
fprintf('==========================================================\n\n');
end
function s = pf(b), if b, s='PASS'; else, s='CHECK'; end, end
function o = tern(c,a,b), if c, o=a; else, o=b; end, end
