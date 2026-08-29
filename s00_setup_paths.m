function s00_setup_paths()
%S00_SETUP_PATHS  Folder scaffold, environment report, and STALE-FILE CHECK.
%
%   Run this at the start of every MATLAB session:
%       >> s00_setup_paths
%
%   Base MATLAB R2024b. The project core uses no toolboxes; toolboxes are used
%   only as independent cross-checks in later phases.

here = fileparts(mfilename('fullpath'));
root = fileparts(here);

for f = {'figs','results','data'}
    p = fullfile(root, f{1});
    if ~exist(p,'dir'), mkdir(p); fprintf('  created  %s\n', p); end
end
addpath(here);

fprintf('\n=================== ENVIRONMENT ===================\n');
fprintf('  MATLAB version : %s\n', version);
fprintf('  Computer       : %s\n', computer);
fprintf('  Physical cores : %d\n', feature('numcores'));
fprintf('  Code folder    : %s\n', here);
fprintf('  Project root   : %s\n', root);

v = ver;
fprintf('  Installed products : %d\n', numel(v));
key = {'Parallel Computing Toolbox','Control System Toolbox','Optimization Toolbox', ...
       'Statistics and Machine Learning Toolbox','Symbolic Math Toolbox'};
for k = 1:numel(key)
    fprintf('      %-42s : %s\n', key{k}, tern(any(strcmp({v.Name},key{k})),'yes','no'));
end

% ==================================================================
%  FILE MANIFEST + STALENESS CHECK
%  This exists because the code is edited here and copied to the Windows
%  machine. A partially-copied set produces confusing downstream errors
%  (e.g. "Unrecognized field name 'xscale'"), so we catch it up front.
% ==================================================================
fprintf('\n=================== FILE CHECK ====================\n');

req = {'s01_microgrid_params','plant_deriv','plant_step','ou_calibrate','ou_path', ...
       'read_elia_csv','save_fig','ensure_dir','qsim_init','qsim_forward', ...
       'quantum_policy','param_shift_grad','init_policy_params', ...
       'solve_care','build_clf','safety_filter','fidelity_trigger', ...
       'mlp_init','mlp_forward','mlp_backward','adam_init','adam_step', ...
       'replay_init','replay_add','replay_sample','oustaloup','frac_step', ...
       'ctrl_pid','ctrl_fopid','ctrl_smc','pso','run_episode', ...
       'train_agent','qsl_reward','agent_ctrl','eval_opts'};

missing = {};  shadow = {};
for k = 1:numel(req)
    w = which(req{k});
    if isempty(w)
        missing{end+1} = req{k};                                     %#ok<AGROW>
    else
        wdir = fileparts(w);
        if ~strcmp(wdir, here)
            shadow{end+1} = sprintf('%s  ->  %s', req{k}, w);        %#ok<AGROW>
        end
    end
end

if isempty(missing)
    fprintf('  all %d required functions found\n', numel(req));
else
    fprintf('  *** MISSING FILES (%d) ***\n', numel(missing));
    for k = 1:numel(missing), fprintf('      %s.m\n', missing{k}); end
end

if ~isempty(shadow)
    fprintf('  *** SHADOWED - MATLAB is resolving these OUTSIDE the code folder ***\n');
    for k = 1:numel(shadow), fprintf('      %s\n', shadow{k}); end
    fprintf('  This usually means a duplicate copy of the project is on the path.\n');
end

% ---- structural check on the parameter struct -----------------------------
needed = {'A','B','E','nx','nu','nw','xscale','umin','umax','Ts','h','nsub', ...
          'ix','H2','D','R','GRC','deadband','df_max'};
stale = {};
try
    P = s01_microgrid_params();
    stale = needed(~isfield(P, needed));
catch ME
    fprintf('  *** s01_microgrid_params failed to run: %s\n', ME.message);
    stale = needed;
end

if isempty(stale)
    fprintf('  s01_microgrid_params returns all %d expected fields\n', numel(needed));
else
    fprintf('\n  *** STALE FILE DETECTED ***\n');
    fprintf('  s01_microgrid_params.m is missing these fields: %s\n', strjoin(stale,', '));
    fprintf('  You are running an OLD copy. Re-copy s01_microgrid_params.m\n');
    fprintf('  (and any other file listed as missing above) from the code folder,\n');
    fprintf('  then run s00_setup_paths again.\n');
end
fprintf('===================================================\n');

if isempty(missing) && isempty(stale)
    fprintf('\nReady. Next: s02_test_plant_openloop, s03_build_profiles,\n');
    fprintf('            s04_test_qsim, s05_test_gradcheck\n\n');
else
    fprintf('\nFIX THE FILE PROBLEMS ABOVE BEFORE RUNNING ANYTHING ELSE.\n\n');
end
end

function out = tern(c,a,b)
if c, out = a; else, out = b; end
end
