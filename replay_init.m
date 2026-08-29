function R = replay_init(cap, nx, nu)
%REPLAY_INIT  Preallocated circular replay buffer.
R.cap = cap;  R.n = 0;  R.i = 0;
R.x  = zeros(nx,cap);  R.a = zeros(nu,cap);
R.r  = zeros(1,cap);   R.x2 = zeros(nx,cap);  R.d = zeros(1,cap);
end
