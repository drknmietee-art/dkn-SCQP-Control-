function r = qsl_reward(x, x2, u, P, cfg)
%QSL_REWARD  Frequency deviation, its rate, and control effort, with a band
%   penalty outside +/- df_max.
df    = x2(1);
rocof = (x2(1)-x(1))/P.Ts;
r = -( cfg.rho1*df^2 + cfg.rho2*rocof^2 + cfg.rho3*(u.'*u) ) ...
    - cfg.rho4*max(0, abs(df) - P.df_max)^2;
end
