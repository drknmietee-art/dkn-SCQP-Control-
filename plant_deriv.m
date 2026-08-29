function dx = plant_deriv(x, u, w, P)
%PLANT_DERIV  Nonlinear state derivative of the islanded microgrid.
%
%   dx = plant_deriv(x,u,w,P)
%
%   This is the SIMULATION plant. It differs from the nominal LTI pair (P.A,P.B)
%   used for control design by three nonlinearities:
%       (i)   governor dead band on the droop feedback path
%       (ii)  generation rate constraint (GRC) on the DEG turbine
%       (iii) actuator saturation (applied by PLANT_STEP before this is called)
%   The resulting model mismatch is treated as part of the bounded disturbance in
%   the ISS analysis, and PLANT_STEP logs its magnitude so the paper can bound it
%   empirically rather than assume it.

df    = x(1);  dPg  = x(2);  dXg   = x(3);
dPfc  = x(4);  dPbe = x(5);  dPev  = x(6);

dPL   = w(1);  dPpv = w(2);  dPwt  = w(3);

% (i) governor dead band: droop ignores deviations inside +/- P.deadband
if abs(df) <= P.deadband
    df_db = 0;
else
    df_db = df - sign(df)*P.deadband;
end

dx = zeros(7,1);

% swing equation                     [Hz/s]
dx(1) = ( dPg + dPfc + dPbe + dPev + dPpv + dPwt - dPL - P.D*df ) / P.H2;

% DEG turbine, with (ii) generation rate constraint
rate  = ( dXg - dPg ) / P.Tt;
dx(2) = min(max(rate, -P.GRC), P.GRC);

% DEG governor with droop on the dead-banded frequency
dx(3) = ( u(1) - df_db/P.R - dXg ) / P.Tg;

% fuel cell / BESS / EV aggregator
dx(4) = ( u(2) - dPfc ) / P.Tfc;
dx(5) = ( u(3) - dPbe ) / P.Tbess;
dx(6) = ( u(4) - dPev ) / P.Tev;

% integral of frequency deviation
dx(7) = df;
end
