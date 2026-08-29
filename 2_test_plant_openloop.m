function s02_test_plant_openloop()
%S02_TEST_PLANT_OPENLOOP  Phase-1 verification of the microgrid plant model.
%
%   Runs four open-loop tests with NO secondary controller (u = 0, droop only)
%   and checks the simulation against closed-form analytic steady states.
%   Produces Fig. A and prints a PASS/FAIL block.
%
%   Usage:  >> s02_test_plant_openloop

clc;
P = s01_microgrid_params(true);
root = fileparts(fileparts(mfilename('fullpath')));

fprintf('\n########## PHASE 1 : OPEN-LOOP PLANT VERIFICATION ##########\n');

T  = 30;                      % [s] simulation horizon
N  = round(T/P.Ts);
tv = (0:N)'*P.Ts;
tol = 1e-3;                   % [Hz] agreement tolerance
pass = true(1,5);

% =====================================================================
% TEST 1 : load step +0.10 pu, droop only.  Analytic steady state:
%          df_ss = -(dPL + DB/R) / (1/R + D)
% =====================================================================
dPL1 = 0.10;
[X1,U1,W1,aux1] = run_open(P, N, @(t) [dPL1*(t>=1), 0, 0]);
df_ss_sim   = X1(end,1);
df_ss_ideal = -dPL1/(1/P.R + P.D);                      % without dead band
df_ss_db    = -(dPL1 + P.deadband/P.R)/(1/P.R + P.D);   % with dead band
err1 = abs(df_ss_sim - df_ss_db);
pass(1) = err1 < tol;

fprintf('\n--- TEST 1 : load step +%.2f pu (droop only) ---\n', dPL1);
fprintf('   df_ss  simulated              = %+.5f Hz\n', df_ss_sim);
fprintf('   df_ss  analytic (no deadband) = %+.5f Hz\n', df_ss_ideal);
fprintf('   df_ss  analytic (w/ deadband) = %+.5f Hz   <-- the correct target\n', df_ss_db);
fprintf('   |error| vs analytic           = %.2e Hz   [%s]\n', err1, pf(pass(1)));
fprintf('   dPg_ss simulated              = %+.5f pu\n', X1(end,2));
fprintf('   dPg_ss analytic  -df_db/R     = %+.5f pu\n', -(df_ss_db+P.deadband)/P.R);

% =====================================================================
% TEST 2 : large load step +0.30 pu -> generation rate constraint binds
% =====================================================================
dPL2 = 0.30;
[X2,~,~,~] = run_open(P, N, @(t) [dPL2*(t>=1), 0, 0]);
dPg_rate  = diff(X2(:,2))/P.Ts;
max_rate  = max(abs(dPg_rate));
pass(2)   = max_rate <= P.GRC*1.02;          % 2% numerical margin
df_ss_db2 = -(dPL2 + P.deadband/P.R)/(1/P.R + P.D);
err2      = abs(X2(end,1) - df_ss_db2);
pass(3)   = err2 < tol;

fprintf('\n--- TEST 2 : load step +%.2f pu (GRC stress) ---\n', dPL2);
fprintf('   max |d(dPg)/dt| observed      = %.5f pu/s\n', max_rate);
fprintf('   GRC limit                     = %.5f pu/s   [%s]\n', P.GRC, pf(pass(2)));
fprintf('   df_ss simulated / analytic    = %+.5f / %+.5f Hz\n', X2(end,1), df_ss_db2);
fprintf('   |error|                       = %.2e Hz   [%s]\n', err2, pf(pass(3)));
fprintf('   frequency nadir               = %+.5f Hz\n', min(X2(:,1)));
fprintf('   max |RoCoF|                   = %.5f Hz/s\n', max(abs(diff(X2(:,1))/P.Ts)));

% =====================================================================
% TEST 3 : renewable disturbance (PV +0.10 pu, wind +0.05 pu)
%          generation surplus must raise the frequency
% =====================================================================
[X3,~,~,~] = run_open(P, N, @(t) [0, 0.10*(t>=1), 0.05*(t>=1)]);
df_ss_3  = X3(end,1);
df_an_3  = (0.15 + P.deadband/P.R)/(1/P.R + P.D);
err3     = abs(df_ss_3 - df_an_3);
pass(4)  = err3 < tol;
fprintf('\n--- TEST 3 : renewable surplus +0.15 pu ---\n');
fprintf('   df_ss simulated / analytic    = %+.5f / %+.5f Hz\n', df_ss_3, df_an_3);
fprintf('   |error|                       = %.2e Hz   [%s]\n', err3, pf(pass(4)));
fprintf('   sign check (must be positive) : %s\n', pf(df_ss_3 > 0));

% =====================================================================
% TEST 4 : RK4 convergence — halving the step must change almost nothing
% =====================================================================
P2 = P;  P2.h = P.h/2;  P2.nsub = round(P2.Ts/P2.h);
[X4,~,~,~] = run_open(P2, N, @(t) [dPL1*(t>=1), 0, 0]);
conv_err = norm(X4(end,:) - X1(end,:)) / max(norm(X1(end,:)),eps);
pass(5)  = conv_err < 1e-6;
fprintf('\n--- TEST 4 : RK4 step-halving convergence ---\n');
fprintf('   relative difference h vs h/2  = %.3e   (tol 1e-6)  [%s]\n', conv_err, pf(pass(5)));
fprintf('   (tolerance is 1e-6 not 1e-8 because the GRC clamp makes the vector\n');
fprintf('    field non-smooth, so RK4 loses full 4th order at the switching instant)\n');

% =====================================================================
% Model mismatch magnitude (feeds the ISS disturbance bound in Theorem 1)
% =====================================================================
fprintf('\n--- MODEL MISMATCH (nonlinear plant vs nominal LTI) ---\n');
fprintf('   max ||f_nl - f_lti||  test 1  = %.5f\n', aux1.mismatch);
fprintf('   (this is the bounded term absorbed into w in the ISS analysis)\n');

% =====================================================================
% FIGURE A
% =====================================================================
fig = figure('Color','w','Position',[100 100 900 620],'Name','Fig A: open-loop plant');

subplot(2,2,1);
plot(tv,X1(:,1),'LineWidth',1.4); hold on;
plot(tv,X2(:,1),'LineWidth',1.4); plot(tv,X3(:,1),'LineWidth',1.4);
yline(df_ss_db,'--'); yline(df_ss_db2,'--'); yline(df_an_3,'--');
grid on; xlabel('Time [s]'); ylabel('\Deltaf [Hz]');
title('Frequency deviation (droop only)');
legend('+0.10 pu load','+0.30 pu load','+0.15 pu RES','Location','east'); legend boxoff;

subplot(2,2,2);
plot(tv,X1(:,2),'LineWidth',1.4); hold on; plot(tv,X2(:,2),'LineWidth',1.4);
grid on; xlabel('Time [s]'); ylabel('\DeltaP_g [pu]');
title('DEG output (GRC-limited ramp)');
legend('+0.10 pu','+0.30 pu','Location','southeast'); legend boxoff;

subplot(2,2,3);
plot(tv(2:end),diff(X2(:,2))/P.Ts,'LineWidth',1.4); hold on;
yline( P.GRC,'r--','LineWidth',1.2); yline(-P.GRC,'r--','LineWidth',1.2);
grid on; xlabel('Time [s]'); ylabel('d\DeltaP_g/dt [pu/s]');
title('Generation rate constraint active'); ylim([-1.2*P.GRC 1.2*P.GRC]);

subplot(2,2,4);
plot(tv,X2(:,1),'LineWidth',1.4); hold on;
yline(-P.df_max,'r--'); yline(P.df_max,'r--');
grid on; xlabel('Time [s]'); ylabel('\Deltaf [Hz]');
title('Nadir vs \pm0.5 Hz band (+0.30 pu step)');

save_fig(fig, root, 'figA_openloop');
save(fullfile(ensure_dir(root,'results'),'s02_openloop.mat'),'X1','X2','X3','tv','P');

% =====================================================================
fprintf('\n==================== PHASE 1 RESULT ====================\n');
names = {'T1 df_ss vs analytic','T2 GRC respected','T2 df_ss vs analytic', ...
         'T3 RES surplus df_ss','T4 RK4 convergence'};
for k = 1:numel(pass)
    fprintf('   %-26s : %s\n', names{k}, pf(pass(k)));
end
if all(pass)
    fprintf('\n   ALL CHECKS PASSED - plant model verified.\n');
else
    fprintf('\n   *** SOME CHECKS FAILED - send me this console output. ***\n');
end
fprintf('   Figure saved to  figs/figA_openloop.pdf\n');
fprintf('========================================================\n\n');
end

% ======================================================================
function [X,U,W,aux] = run_open(P, N, wfun)
% Open-loop run with u = 0 (primary droop only).
X = zeros(N+1,7);  U = zeros(N+1,4);  W = zeros(N+1,3);
x = zeros(7,1);  aux = [];
for k = 1:N
    t = (k-1)*P.Ts;
    w = wfun(t);
    u = zeros(4,1);
    W(k,:) = w;  U(k,:) = u';
    [x, aux] = plant_step(x, u, w, P, aux);
    X(k+1,:) = x';
end
W(end,:) = wfun(N*P.Ts);
end

function s = pf(b)
if b, s = 'PASS'; else, s = 'FAIL'; end
end
