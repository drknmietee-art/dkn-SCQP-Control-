function R = replay_add(R, x, a, r, x2, done)
R.i = mod(R.i, R.cap) + 1;
R.x(:,R.i) = x;  R.a(:,R.i) = a;  R.r(R.i) = r;
R.x2(:,R.i) = x2; R.d(R.i) = done;
R.n = min(R.n+1, R.cap);
end
