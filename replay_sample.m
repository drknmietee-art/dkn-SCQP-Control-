function [x,a,r,x2,d] = replay_sample(R, B)
idx = randi(R.n, 1, B);
x = R.x(:,idx);  a = R.a(:,idx);  r = R.r(idx);
x2 = R.x2(:,idx); d = R.d(idx);
end
