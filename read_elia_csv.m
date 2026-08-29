function R = read_elia_csv(file, key, verbose)
%READ_ELIA_CSV  Robust reader for an Elia open-data CSV export.
%
%   R = read_elia_csv(file, key, verbose)
%
%   Returns a struct with fields:
%       R.ok       true if a usable series was extracted
%       R.t        datetime vector (sorted, PT15M rows only)
%       R.v        value vector matching R.t
%       R.rating   normalisation base [same units as v]
%       R.s15      std of 15-min increments, per unit of rating
%       R.valcol   name of the chosen value column
%       R.msg      diagnostic message
%
%   WHY THIS IS NOT A ONE-LINER.  The first version of this reader produced a
%   silently wrong answer on the wind export: detectImportOptions split the file
%   on the ':' inside the ISO-8601 timestamp, so the "value" column it selected
%   was actually the MINUTES field of the clock (0/15/30/45). This version
%   therefore:
%     (1) tries several delimiters and scores the resulting parse;
%     (2) rejects columns that look like clock fields;
%     (3) parses timestamps, keeps only PT15M rows, and SORTS by time;
%     (4) forms increments only across pairs that are exactly 15 min apart;
%     (5) normalises by monitored capacity when the export provides it.

if nargin < 3, verbose = true; end
R = struct('ok',false,'t',[],'v',[],'rating',NaN,'s15',NaN,'valcol','','msg','');

[~,nm,ext] = fileparts(file);
if verbose, fprintf('\n--- %s : reading %s ---\n', upper(key), [nm ext]); end

% ================================================================
% 1. Try several delimiters and keep the best-scoring parse
% ================================================================
delims = {';', ',', '\t', '|'};
bestT = []; bestScore = -Inf; bestDelim = '';
for d = 1:numel(delims)
    try
        opts = detectImportOptions(file,'Delimiter',delims{d}, ...
                                   'VariableNamingRule','preserve');
        T = readtable(file, opts);
    catch
        continue;
    end
    vn = T.Properties.VariableNames;
    score = numel(vn);
    if any(contains(lower(vn),'datetime')) || any(contains(lower(vn),'date'))
        score = score + 20;
    end
    % generic Var1..VarN headers mean the header row was not recognised
    score = score - 5*sum(~cellfun(@isempty, regexp(vn,'^Var\d+$')));
    if score > bestScore
        bestScore = score; bestT = T; bestDelim = delims{d};
    end
end
if isempty(bestT)
    R.msg = 'no delimiter produced a readable table'; 
    if verbose, fprintf('   !! %s\n', R.msg); end
    return;
end
T = bestT;  vn = T.Properties.VariableNames;
if verbose
    fprintf('   delimiter "%s" -> %d rows, %d columns\n', bestDelim, height(T), numel(vn));
    for i = 1:numel(vn)
        c = T.(vn{i});
        if isnumeric(c)
            fprintf('     [%2d] %-42s numeric  min=%.4g max=%.4g\n', i, vn{i}, min(c), max(c));
        else
            ex = string(c(1)); if strlength(ex)>26, ex = extractBefore(ex,27)+"..."; end
            fprintf('     [%2d] %-42s %-7s e.g. %s\n', i, vn{i}, class(c), ex);
        end
    end
end

% ================================================================
% 2. Timestamps
% ================================================================
tcol = 0;
for i = 1:numel(vn)
    if contains(lower(vn{i}),'datetime') || contains(lower(vn{i}),'date')
        tcol = i; break;
    end
end
t = [];
if tcol > 0
    raw = T.(vn{tcol});
    if isdatetime(raw)
        t = raw;
    else
        raw = string(raw);
        fmts = {'uuuu-MM-dd''T''HH:mm:ssXXX','uuuu-MM-dd''T''HH:mm:ss.SSSXXX', ...
                'uuuu-MM-dd HH:mm:ss','dd/MM/uuuu HH:mm'};
        for f = 1:numel(fmts)
            try
                t = datetime(raw,'InputFormat',fmts{f},'TimeZone','UTC');
                if sum(~isnat(t)) > 0.5*numel(t), break; else, t = []; end
            catch
                t = [];
            end
        end
        if isempty(t)
            try, t = datetime(raw,'TimeZone','UTC'); catch, t = []; end
        end
    end
end
if isempty(t) || all(isnat(t))
    R.msg = 'could not parse a timestamp column';
    if verbose, fprintf('   !! %s\n', R.msg); end
    return;
end

% ================================================================
% 3. Keep only 15-minute-resolution rows if the export says so
% ================================================================
keep = true(height(T),1);
for i = 1:numel(vn)
    if contains(lower(vn{i}),'resolution')
        rc = string(T.(vn{i}));
        if any(strcmpi(rc,'PT15M'))
            keep = keep & strcmpi(rc,'PT15M');
            if verbose, fprintf('   filtered to PT15M rows: %d of %d\n', sum(keep), numel(keep)); end
        end
        break;
    end
end

% ---- filter to a single region if the export is region-split -------------
% ods032 (PV) is published per region, so consecutive rows are DIFFERENT
% regions at the same timestamp. Differencing across them is meaningless, and
% the monitored-capacity column then mixes regions of very different size.
for i = 1:numel(vn)
    if strcmpi(strtrim(vn{i}),'Region')
        reg = string(T.(vn{i}));
        u   = unique(reg(keep));
        if numel(u) > 1
            pick = "";
            j = find(strcmpi(u,"Belgium"),1);
            if ~isempty(j)
                pick = u(j);                       % national aggregate
            else
                cnt = zeros(numel(u),1);
                for m = 1:numel(u), cnt(m) = sum(keep & reg==u(m)); end
                [~,mm] = max(cnt);  pick = u(mm);  % most-populated region
            end
            keep = keep & (reg == pick);
            if verbose
                fprintf('   region column: %d regions -> keeping "%s" (%d rows)\n', ...
                        numel(u), pick, sum(keep));
            end
        end
        break;
    end
end

% ================================================================
% 4. Choose the value column (with clock-field and resource guards)
% ================================================================
best = 0; bestscore = -Inf;
for i = 1:numel(vn)
    c = T.(vn{i});
    if ~isnumeric(c), continue; end
    L = lower(vn{i});
    if contains(L,'capacit')||contains(L,'forecast')||contains(L,'factor')|| ...
       contains(L,'index')||contains(L,'p10')||contains(L,'p90'), continue; end
    % --- resource guard: a generation series must not be a LOAD series -----
    % This is how the first wind file slipped through: the export actually
    % contained "Elia Grid Load", which is demand, not wind generation.
    if (strcmp(key,'wind') || strcmp(key,'pv')) && contains(L,'load')
        continue;
    end
    v = c(keep); v = v(isfinite(v));
    if numel(v) < 200 || std(v)==0, continue; end
    % --- clock-field guard: reject minute/hour/second-looking columns -------
    u = unique(v);
    if numel(u) <= 8 && all(u==round(u)) && max(u) <= 59, continue; end
    if all(v==round(v)) && max(v) <= 59 && min(v) >= 0, continue; end
    sc = 0;
    if contains(L,'measured'),  sc = sc + 4; end
    if contains(L,'upscaled'),  sc = sc + 3; end
    if contains(L,'realtime')||contains(L,'real-time'), sc = sc + 3; end
    if contains(L,'total'),     sc = sc + 2; end
    if contains(L,key),         sc = sc + 1; end
    sc = sc + numel(v)/height(T);
    if sc > bestscore, bestscore = sc; best = i; end
end
if best == 0
    R.msg = 'no usable numeric value column (all rejected)';
    if verbose, fprintf('   !! %s\n', R.msg); end
    return;
end

% ================================================================
% 5. Assemble, sort, and compute s15 on true 15-min pairs only
% ================================================================
v = T.(vn{best})(keep);
tt = t(keep);
ok = isfinite(v) & ~isnat(tt);
v = v(ok); tt = tt(ok);
[tt, ord] = sort(tt);  v = v(ord);

if numel(v) < 200
    R.msg = sprintf('too few finite samples (%d)', numel(v));
    if verbose, fprintf('   !! %s\n', R.msg); end
    return;
end

% rating: prefer monitored capacity, else a robust high quantile
rating = NaN;
for i = 1:numel(vn)
    if contains(lower(vn{i}),'capacit') && isnumeric(T.(vn{i}))
        cc = T.(vn{i})(keep); cc = cc(isfinite(cc) & cc>0);
        if ~isempty(cc), rating = median(cc); end
        break;
    end
end
usedcap = ~isnan(rating);
if ~usedcap, rating = qtile(v, 0.995); end

% increments across exactly-15-minute pairs
dtm  = minutes(diff(tt));
pair = abs(dtm - 15) < 1e-6;
dv   = diff(v);

% for PV, restrict to daylight so night-time zeros do not deflate the statistic
if strcmp(key,'pv')
    day  = v > 0.05*rating;
    pair = pair & day(1:end-1) & day(2:end);
    if verbose, fprintf('   PV: restricted to daylight samples (%d increments)\n', sum(pair)); end
end

dv = dv(pair);
dv = dv(isfinite(dv));
if numel(dv) < 100
    R.msg = sprintf('too few valid 15-min increments (%d)', numel(dv));
    if verbose, fprintf('   !! %s\n', R.msg); end
    return;
end

% resource plausibility: a PV/wind export should look like generation
if (strcmp(key,'wind') || strcmp(key,'pv'))
    Lc = lower(vn{best});
    if ~(contains(Lc,'measured') || contains(Lc,'upscaled') || contains(Lc,'generation'))
        fprintf(['   !! WARNING: column "%s" does not look like a generation\n' ...
                 '      series for %s. Check you downloaded the right dataset.\n'], vn{best}, key);
    end
end

R.ok     = true;
R.t      = tt;  R.v = v;
R.rating = rating;
R.s15    = std(dv)/rating;
R.valcol = vn{best};
R.msg    = 'ok';

if verbose
    fprintf('   -> value column  : [%d] "%s"\n', best, vn{best});
    fprintf('   -> span          : %s  to  %s\n', string(tt(1)), string(tt(end)));
    fprintf('   -> samples       : %d   valid 15-min increments: %d\n', numel(v), numel(dv));
    if usedcap
        fprintf('   -> rating        : %.4g (monitored capacity)\n', rating);
    else
        fprintf('   -> rating        : %.4g (99.5th percentile of series)\n', rating);
    end
    fprintf('   -> s15           : %.5f pu\n', R.s15);
end
end

% ----------------------------------------------------------------------
function q = qtile(v, p)
%QTILE  Quantile without Statistics Toolbox (linear interpolation).
s = sort(v(isfinite(v)));
n = numel(s);
if n == 0, q = NaN; return; end
idx = 1 + (n-1)*p;
lo = floor(idx); hi = ceil(idx);
if lo == hi, q = s(lo); else, q = s(lo) + (idx-lo)*(s(hi)-s(lo)); end
end
