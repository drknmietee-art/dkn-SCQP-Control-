function P = s01_microgrid_params(verbose)
%S01_MICROGRID_PARAMS  Parameters of the islanded renewable microgrid (paper Table I).
%
%   P = s01_microgrid_params()      returns the parameter struct
%   P = s01_microgrid_params(true)  also prints Table I to the console
%
%   UNIT CONVENTION  (this is the convention used throughout the LFC microgrid
%   literature, e.g. Lee & Wang, and matches reference papers 19/23/25):
%       df   : frequency deviation           [Hz]
%       dP   : power deviations              [pu on Sbase]
%       D    : damping coefficient           [pu/Hz]
%       2H   : inertia constant              [pu*s/Hz]
%       R    : governor droop                [Hz/pu]
%   With this convention the swing equation is
%       d(df)/dt = ( sum(dP) - dPL - D*df ) / (2H)
%
%   STATE VECTOR (7 states, used for the LTI control-design model):
%       x(1) = df      frequency deviation                    [Hz]
%       x(2) = dPg     DEG turbine mechanical power           [pu]
%       x(3) = dXg     DEG governor valve position            [pu]
%       x(4) = dPfc    fuel cell output                       [pu]
%       x(5) = dPbess  BESS output                            [pu]
%       x(6) = dPev    EV aggregator output                   [pu]
%       x(7) = xi      integral of df   (zero steady-state error)
%
%   CONTROL VECTOR (4 channels):
%       u(1) DEG setpoint, u(2) FC, u(3) BESS, u(4) EV        [pu]
%
%   DISTURBANCE VECTOR:
%       w(1) = dPL     load deviation                         [pu]
%       w(2) = dPpv    PV generation deviation                [pu]
%       w(3) = dPwt    wind generation deviation              [pu]

if nargin < 1, verbose = false; end

% ------------------------------------------------------------------ ratings
P.Sbase   = 1.0e6;      % [W]      microgrid base power (1 MW)
P.fnom    = 50.0;       % [Hz]     nominal frequency

% -------------------------------------------------- power system / swing eq
P.H2      = 0.1667;     % [pu*s/Hz] 2H, low-inertia islanded microgrid
P.D       = 0.0150;     % [pu/Hz]   load damping

% ----------------------------------------------- diesel engine generator DEG
P.Tg      = 0.08;       % [s]      governor time constant
P.Tt      = 0.40;       % [s]      turbine time constant
P.R       = 3.00;       % [Hz/pu]  droop

% ------------------------------------------------------------- fuel cell FC
P.Tfc     = 0.26;       % [s]

% ------------------------------------------------------------------- BESS
P.Tbess   = 0.10;       % [s]

% ---------------------------------------------------------- EV aggregator
P.Tev     = 0.28;       % [s]

% ------------------------------------- renewable source lags (disturbances)
P.Tpv     = 1.80;       % [s]
P.Twt     = 1.50;       % [s]

% --------------------------------------------------------- actuator limits
%                    DEG      FC     BESS      EV
P.umin    = [-0.30, -0.20, -0.25, -0.15];   % [pu]
P.umax    = [ 0.30,  0.20,  0.25,  0.15];   % [pu]

% ------------------------------------------------------------ nonlinearities
P.GRC     = 0.10;       % [pu/s]   DEG generation rate constraint (symmetric)
P.deadband= 0.010;      % [Hz]     governor dead band
P.tau     = 0.10;       % [s]      communication delay on the feedback channel

% -------------------------------------------- storage state of charge limits
P.SOC0_b  = 0.60;       P.SOCmin_b = 0.20;  P.SOCmax_b = 0.90;
P.SOC0_e  = 0.60;       P.SOCmin_e = 0.20;  P.SOCmax_e = 0.90;
P.Eb      = 0.25;       % [pu*h] BESS energy capacity
P.Ee      = 0.40;       % [pu*h] aggregated EV fleet energy capacity

% ------------------------------------------------------------ timing
P.Ts      = 0.05;       % [s]  controller sampling period (secondary control)
P.h       = 0.005;      % [s]  RK4 integration step
P.nsub    = round(P.Ts/P.h);
assert(abs(P.nsub*P.h - P.Ts) < 1e-12, 'Ts must be an integer multiple of h.');

% ---------------------------------------------- performance / safety limits
P.df_max  = 0.50;       % [Hz]   allowable frequency deviation band
P.rocof_max = 1.00;     % [Hz/s] allowable RoCoF

% ------------------------------------ state normalisation for qubit encoding
% Nominal operating range of each state. Used by QUANTUM_POLICY to map the
% microgrid state onto single-qubit rotation angles in [-pi,pi].
%            df    dPg   dXg   dPfc  dPbess dPev   xi
P.xscale = [0.50, 0.30, 0.30, 0.20, 0.25, 0.15, 2.00]';

% ---------------------------------------------------------- index constants
P.ix = struct('df',1,'dPg',2,'dXg',3,'dPfc',4,'dPbess',5,'dPev',6,'xi',7);
P.nx = 7;  P.nu = 4;  P.nw = 3;

% ==================================================================
%  Nominal LTI matrices  xdot = A x + B u + E w
%  (used for CLF design; the simulation plant adds the nonlinearities)
% ==================================================================
A = zeros(P.nx);  B = zeros(P.nx,P.nu);  E = zeros(P.nx,P.nw);

% d(df)/dt = ( dPg + dPfc + dPbess + dPev + dPpv + dPwt - dPL - D*df ) / 2H
A(1,1) = -P.D/P.H2;
A(1,2) =  1/P.H2;   A(1,4) = 1/P.H2;   A(1,5) = 1/P.H2;   A(1,6) = 1/P.H2;
E(1,1) = -1/P.H2;   E(1,2) = 1/P.H2;   E(1,3) = 1/P.H2;

% d(dPg)/dt = ( dXg - dPg ) / Tt
A(2,2) = -1/P.Tt;   A(2,3) =  1/P.Tt;

% d(dXg)/dt = ( u1 - df/R - dXg ) / Tg
A(3,1) = -1/(P.R*P.Tg);   A(3,3) = -1/P.Tg;   B(3,1) = 1/P.Tg;

% d(dPfc)/dt = ( u2 - dPfc ) / Tfc
A(4,4) = -1/P.Tfc;  B(4,2) = 1/P.Tfc;

% d(dPbess)/dt = ( u3 - dPbess ) / Tbess
A(5,5) = -1/P.Tbess; B(5,3) = 1/P.Tbess;

% d(dPev)/dt = ( u4 - dPev ) / Tev
A(6,6) = -1/P.Tev;  B(6,4) = 1/P.Tev;

% d(xi)/dt = df
A(7,1) = 1;

P.A = A;  P.B = B;  P.E = E;

% ------------------------------------------------------- quick sanity checks
P.eigA        = eig(A);
P.open_stable = all(real(P.eigA) < 1e-9);
% controllability rank (base MATLAB: build Krylov matrix by hand)
C = B;  M = B;
for k = 1:P.nx-1
    M = A*M;  C = [C, M];  %#ok<AGROW>
end
P.ctrb_rank = rank(C);

if verbose
    print_table(P);
end
end

% ======================================================================
function print_table(P)
fprintf('\n============ TABLE I : MICROGRID PARAMETERS ============\n');
fprintf('  Base power                 Sbase   = %.2f MW\n', P.Sbase/1e6);
fprintf('  Nominal frequency          fnom    = %.1f Hz\n', P.fnom);
fprintf('  Inertia constant           2H      = %.4f pu*s/Hz\n', P.H2);
fprintf('  Damping coefficient        D       = %.4f pu/Hz\n', P.D);
fprintf('  DEG governor               Tg      = %.3f s\n', P.Tg);
fprintf('  DEG turbine                Tt      = %.3f s\n', P.Tt);
fprintf('  DEG droop                  R       = %.2f Hz/pu\n', P.R);
fprintf('  Fuel cell                  Tfc     = %.3f s\n', P.Tfc);
fprintf('  BESS                       Tbess   = %.3f s\n', P.Tbess);
fprintf('  EV aggregator              Tev     = %.3f s\n', P.Tev);
fprintf('  PV lag                     Tpv     = %.3f s\n', P.Tpv);
fprintf('  Wind lag                   Twt     = %.3f s\n', P.Twt);
fprintf('  DEG rate constraint        GRC     = %.3f pu/s\n', P.GRC);
fprintf('  Governor dead band         DB      = %.3f Hz\n', P.deadband);
fprintf('  Communication delay        tau     = %.3f s\n', P.tau);
fprintf('  Control period             Ts      = %.3f s\n', P.Ts);
fprintf('  Integration step           h       = %.4f s  (%d substeps)\n', P.h, P.nsub);
fprintf('  Actuator limits [pu]  DEG=[%+.2f %+.2f]  FC=[%+.2f %+.2f]\n', ...
        P.umin(1),P.umax(1),P.umin(2),P.umax(2));
fprintf('                        BES=[%+.2f %+.2f]  EV =[%+.2f %+.2f]\n', ...
        P.umin(3),P.umax(3),P.umin(4),P.umax(4));
fprintf('--------------------------------------------------------\n');
fprintf('  eig(A) real parts : ');  fprintf('%+.4f ', real(P.eigA));  fprintf('\n');
fprintf('  Open-loop stable  : %s   (integrator at 0 is expected)\n', mat2str(P.open_stable));
fprintf('  Controllability rank(ctrb) = %d  of  n = %d  -> %s\n', ...
        P.ctrb_rank, P.nx, ternary(P.ctrb_rank==P.nx,'CONTROLLABLE','NOT controllable'));
fprintf('  Steady-state df for 0.1 pu load step, droop only:\n');
Deff = P.D + 1/P.R;
fprintf('      df_ss = -0.1/(D + 1/R) = %.4f Hz\n', -0.1/Deff);
fprintf('========================================================\n\n');
end

function out = ternary(c,a,b)
if c, out = a; else, out = b; end
end
