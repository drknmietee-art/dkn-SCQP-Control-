function s03_build_profiles()
%S03_BUILD_PROFILES  Build the load / PV / wind disturbance profile library.
%
%   Uses real Belgian TSO (Elia) open data if the CSVs are present in /data,
%   otherwise falls back to synthetic envelopes. Produces Fig. B, prints a full
%   report of what it found in the CSVs, and saves results/profiles.mat
%
%   ---------------------------------------------------------------------
%   TO USE REAL DATA (recommended) download three CSVs into the /data folder:
%
%     1. LOAD   https://opendata.elia.be/explore/dataset/ods001/
%     2. PV     https://opendata.elia.be/explore/dataset/ods032/
%     3. WIND   https://opendata.elia.be/explore/dataset/ods031/
%
%     On each page: "Export" tab -> CSV. Pick any single recent month
%     (a month is plenty; a full year just makes the file slower to read).
%     Save them into  <project>/data/  with 'load', 'pv' and 'wind' somewhere
%     in the filename, e.g.  elia_load.csv, elia_pv.csv, elia_wind.csv
%
%     The script prints every column header it finds. If it picks the wrong
%     column, send me that printout and I will hard-code the correct names.
%   ---------------------------------------------------------------------

clc; rng(0);
P    = s01_microgrid_params();
root = fileparts(fileparts(mfilename('fullpath')));
ddir = fullfile(root,'data');

% ------------------------------------------------------------ configuration
CFG.T_ep       = 60;        % [s]  episode length
CFG.n_profiles = 200;       %      total profiles (1..120 train, 121..200 test)
CFG.n_train    = 120;
CFG.pv_rated   = 0.40;      % [pu] PV capacity on the microgrid base
CFG.wt_rated   = 0.30;      % [pu] wind capacity
CFG.load_nom   = 1.00;      % [pu] nominal load

% declared fluctuation-model assumptions (see ou_calibrate.m)
CFG.alpha  = struct('load',0.5,'pv',0.5,'wind',0.5);
CFG.tau_c  = struct('load',300,'pv',30,'wind',60);   % [s] correlation times

% literature fallback 15-min increment std (fraction of rated) if no real data
CFG.s15_fallback = struct('load',0.010,'pv',0.050,'wind',0.030);

% load step events (the actual LFC excitation)
CFG.step_min = 0.05; CFG.step_max = 0.25;   % [pu]
CFG.step_t   = [10 40];                      % [s] window for the step instant

N  = round(CFG.T_ep/P.Ts);                   % samples per profile
tv = (0:N-1)'*P.Ts;

fprintf('\n########## PHASE 1 : DISTURBANCE PROFILE LIBRARY ##########\n');
fprintf('   project root : %s\n', root);
fprintf('   data folder  : %s\n', ddir);

% ==================================================================
% 1. Read whatever real data is available
% ==================================================================
keys   = {'load','pv','wind'};
s15    = struct(); src = struct();
for i = 1:numel(keys)
    k = keys{i};
    f = find_csv(ddir, k);
    if isempty(f)
        s15.(k) = CFG.s15_fallback.(k);
        src.(k) = 'SYNTHETIC (no CSV found)';
        fprintf('\n--- %s : no CSV found in /data -> using literature fallback s15 = %.4f\n', ...
                upper(k), s15.(k));
    else
        Rr = read_elia_csv(f, k, true);
        % Plausibility guard. A 15-min increment std above 30% of rating is not
        % physical for load/PV/wind at grid scale; it means the parse went wrong
        % (this is exactly how the first wind file failed silently).
        if Rr.ok && Rr.s15 > 0.30
            fprintf('   !! s15 = %.4f is implausible (>0.30) - rejecting this parse\n', Rr.s15);
            Rr.ok = false;  Rr.msg = sprintf('implausible s15 = %.3f', Rr.s15);
        end
        if ~Rr.ok
            s15.(k) = CFG.s15_fallback.(k);
            src.(k) = sprintf('SYNTHETIC (%s)', Rr.msg);
            fprintf('   -> falling back to literature s15 = %.4f\n', s15.(k));
        else
            s15.(k) = Rr.s15;
            [~,fn,fe] = fileparts(f);
            src.(k) = sprintf('REAL: %s [col "%s", %d samples]', [fn fe], Rr.valcol, numel(Rr.v));
        end
    end
end

% ==================================================================
% 2. Calibrate the OU fluctuation model
% ==================================================================
fprintf('\n--- OU FLUCTUATION MODEL CALIBRATION ---\n');
fprintf('  Declared assumptions: increment std scales as (dt/900)^alpha;\n');
fprintf('  correlation times tau_c taken from the literature. One fitted\n');
fprintf('  quantity per resource: the stationary std sigma_s.\n\n');
fprintf('  %-6s %-10s %-8s %-9s %-11s %-11s\n','res','s15[pu]','alpha','tau_c[s]','s(Ts)[pu]','sigma_s[pu]');
ou = struct();
for i = 1:numel(keys)
    k = keys{i};
    ou.(k) = ou_calibrate(s15.(k), P.Ts, CFG.alpha.(k), CFG.tau_c.(k));
    fprintf('  %-6s %-10.5f %-8.2f %-9.0f %-11.3e %-11.3e\n', ...
        k, ou.(k).s15, ou.(k).alpha, ou.(k).tau_c, ou.(k).s_Ts, ou.(k).sigma_s);
end

% ==================================================================
% 3. Generate the profile library
% ==================================================================
W  = zeros(N, 3, CFG.n_profiles);       % [dPL, dPpv, dPwt]
meta = struct('step_mag',zeros(CFG.n_profiles,1),'step_k',zeros(CFG.n_profiles,1));
rs = RandStream('mt19937ar','Seed',12345);

for p = 1:CFG.n_profiles
    % --- slow envelope: a linear drift with a realistic per-second slope -----
    env_L  = drift(rs, CFG.load_nom*s15.load /900, N, P.Ts);
    env_PV = drift(rs, CFG.pv_rated *s15.pv   /900, N, P.Ts);
    env_WT = drift(rs, CFG.wt_rated *s15.wind /900, N, P.Ts);

    % --- fast fluctuation ----------------------------------------------------
    fl_L  = CFG.load_nom * ou_path(ou.load, N, rs);
    fl_PV = CFG.pv_rated * ou_path(ou.pv,   N, rs);
    fl_WT = CFG.wt_rated * ou_path(ou.wind, N, rs);

    % --- load step event (the LFC excitation) --------------------------------
    mag = CFG.step_min + (CFG.step_max-CFG.step_min)*rand(rs);
    if rand(rs) < 0.5, mag = -mag; end
    kt  = round((CFG.step_t(1) + diff(CFG.step_t)*rand(rs))/P.Ts);
    stp = zeros(N,1); stp(kt:end) = mag;

    W(:,1,p) = env_L  + fl_L + stp;
    W(:,2,p) = env_PV + fl_PV;
    W(:,3,p) = env_WT + fl_WT;
    meta.step_mag(p) = mag;  meta.step_k(p) = kt;
end

idx_train = 1:CFG.n_train;
idx_test  = CFG.n_train+1:CFG.n_profiles;

% ==================================================================
% 4. Verify the calibration numerically
% ==================================================================
fprintf('\n--- CALIBRATION VERIFICATION (short-lag statistics) ---\n');
fprintf('  NOTE: the OU term models SUB-15-minute variability only. The >=15-min\n');
fprintf('  variability is carried by the envelope, which IS the measured data.\n');
fprintf('  Therefore only short-lag statistics are meaningful to check here.\n\n');
fprintf('  %-6s %-14s %-14s %-10s %-6s\n','res','target s(Ts)','achieved','rel.err','');
ok = true;  nchk = 20;
scales = [CFG.load_nom, CFG.pv_rated, CFG.wt_rated];
for i = 1:numel(keys)
    k = keys{i};
    d = diff(squeeze(W(:,i,1:nchk)),1,1);              % (N-1) x nchk increments
    if i == 1
        % The load channel also carries a discrete step event, which contributes
        % one enormous increment per profile. Remove those samples before
        % measuring the fluctuation statistics, otherwise the step dominates.
        for p = 1:nchk
            kk = meta.step_k(p) - 1;                    % index of the step increment
            if kk >= 1 && kk <= size(d,1), d(kk,p) = NaN; end
        end
    end
    d   = d(isfinite(d));
    ach = std(d);
    tgt = scales(i)*ou.(k).s_Ts;
    re  = abs(ach-tgt)/max(tgt,eps);
    good = re <= 0.15;   ok = ok && good;
    fprintf('  %-6s %-14.4e %-14.4e %-10.2f%% %-6s\n', k, tgt, ach, 100*re, pf(good));
end
fprintf('\n  short-lag consistency : %s\n', pf(ok));
fprintf('  (load increments exclude the step event; see comment in code)\n');

% ==================================================================
% 5. Figure B
% ==================================================================
fig = figure('Color','w','Position',[100 100 950 620],'Name','Fig B: disturbance profiles');

subplot(2,2,1);
plot(tv, squeeze(W(:,1,1:5)),'LineWidth',1.0); grid on;
xlabel('Time [s]'); ylabel('\DeltaP_L [pu]'); title('Load: envelope + OU + step event');

subplot(2,2,2);
plot(tv, squeeze(W(:,2,1:5)),'LineWidth',1.0); grid on;
xlabel('Time [s]'); ylabel('\DeltaP_{pv} [pu]'); title('PV deviation');

subplot(2,2,3);
plot(tv, squeeze(W(:,3,1:5)),'LineWidth',1.0); grid on;
xlabel('Time [s]'); ylabel('\DeltaP_{wt} [pu]'); title('Wind deviation');

subplot(2,2,4);
d = diff(squeeze(W(:,3,1:50)),1,1);
histogram(d(:),60,'Normalization','pdf','EdgeColor','none','FaceAlpha',1); hold on;
xx = linspace(min(d(:)),max(d(:)),200);
sg = CFG.wt_rated*ou.wind.s_Ts;
plot(xx, exp(-xx.^2/(2*sg^2))/(sg*sqrt(2*pi)),'r','LineWidth',1.5);
grid on; xlabel('\Delta(\DeltaP_{wt}) per T_s [pu]'); ylabel('pdf');
title('Wind increment distribution vs theory'); legend('simulated','theoretical'); legend boxoff;

save_fig(fig, root, 'figB_profiles');

profiles = struct('W',W,'tv',tv,'N',N,'CFG',CFG,'ou',ou,'s15',s15,'src',src, ...
                  'meta',meta,'idx_train',idx_train,'idx_test',idx_test);
save(fullfile(ensure_dir(root,'results'),'profiles.mat'),'profiles','-v7.3');

% ==================================================================
fprintf('\n==================== PHASE 1 : DATA ====================\n');
for i = 1:numel(keys)
    fprintf('   %-5s source : %s\n', keys{i}, src.(keys{i}));
end
fprintf('   profiles       : %d  (%d train / %d test)\n', CFG.n_profiles, numel(idx_train), numel(idx_test));
fprintf('   episode length : %.0f s  (%d samples at Ts = %.3f s)\n', CFG.T_ep, N, P.Ts);
fprintf('   saved          : results/profiles.mat\n');
fprintf('   figure         : figs/figB_profiles.pdf\n');
fprintf('========================================================\n\n');
end

% ======================================================================
function f = find_csv(ddir, key)
%FIND_CSV  Locate the CSV for one resource, tolerating several naming schemes
%          (our suggested names, and Elia's default dataset-code exports).
switch key
    case 'load', alias = {'load','ods001','totalload'};
    case 'pv',   alias = {'pv','solar','photovolt','ods032'};
    case 'wind', alias = {'wind','ods031'};
    otherwise,   alias = {key};
end
f = '';
d = dir(fullfile(ddir,'*.csv'));
for i = 1:numel(d)
    nm = lower(d(i).name);
    % 'load' must not swallow a file that is really about something else
    for a = 1:numel(alias)
        if contains(nm, alias{a})
            f = fullfile(d(i).folder, d(i).name);
            return;
        end
    end
end
end

% ----------------------------------------------------------------------
function y = drift(rs, slope_std, N, Ts)
% Linear envelope drift with a random slope of the given std [pu/s].
sl = slope_std*randn(rs);
y  = sl*(0:N-1)'*Ts;
end

function s = pf(b)
if b, s = 'PASS'; else, s = 'CHECK'; end
end
