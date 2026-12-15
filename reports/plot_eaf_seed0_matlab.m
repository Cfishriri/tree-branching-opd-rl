%% E / A / F ALFWorld Compact Validation (Seed 0) - Publication Figures (MATLAB)
% Reads:  reports/eaf_seed0_data_20261210.json
% Writes: reports/figures_eaf_seed0_20261210/fig{1..4}_*.png & .pdf
% Tested for MATLAB R2020b+ (uses jsondecode, tiledlayout, exportgraphics).

clear; clc; close all;
scriptDir = fileparts(mfilename('fullpath'));
dataPath  = fullfile(scriptDir, 'eaf_seed0_data_20261210.json');
outDir    = fullfile(scriptDir, 'figures_eaf_seed0_20261210');
if ~exist(outDir, 'dir'), mkdir(outDir); end

D = jsondecode(fileread(dataPath));

% Classic MATLAB academic palette
cGray   = [0.45 0.45 0.45];
cBlue   = [0.00 0.45 0.74];   % E_s0 (Pure GRPO)
cOrange = [0.85 0.33 0.10];   % A_s0 (Blind Fork + OPD)
cGreen  = [0.13 0.55 0.13];   % F_s0 (2v2 Teacher Intervention)
cPurple = [0.49 0.18 0.56];   % F_s0 Teacher Branch L2/L3
cAmber  = [0.93 0.69 0.13];   % Smoke 5e-5

set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
set(0, 'DefaultTextFontName', 'Microsoft YaHei');
set(0, 'DefaultAxesFontSize', 11);
set(0, 'DefaultLineLineWidth', 2.0);

%% ---------------- Figure 1: 274-Task Blind Eval (All / Seen / Unseen) ----------------
fig1 = figure('Color', 'w', 'Position', [100 100 960 440]);
arms = {'x0k', 'E_s0_128', 'A_s0_128', 'F_s0_128'};
labels = {'0k 基线', 'E@128 (纯GRPO)', 'A@128 (盲分叉+OPD)', 'F@128 (2v2教师干预)'};
es = D.eval_summary;
% Note: jsondecode turns '0k' -> 'x0k', 'E_s0@128' -> 'E_s0_128'
vals = zeros(4, 3);
for i = 1:4
    s = es.(arms{i});
    vals(i, 1) = 100 * s.all_won    / s.all_n;
    vals(i, 2) = 100 * s.seen_won   / s.seen_n;
    vals(i, 3) = 100 * s.unseen_won / s.unseen_n;
end
b = bar(vals, 'grouped');
b(1).FaceColor = [0.20 0.40 0.68];
b(2).FaceColor = [0.40 0.68 0.85];
b(3).FaceColor = [0.85 0.33 0.10];
grid on; box on;
set(gca, 'XTickLabel', labels, 'YLim', [0 80]);
ylabel('贪心盲评胜率 (%)');
title('ALFWorld 274 题确定性盲评对比 (Seed 0, N = 128 森林, lr = 1e-4)', 'FontWeight', 'bold');
legend({'总集 All (274题)', 'valid\_seen (140题)', 'valid\_unseen OOD (134题)'}, 'Location', 'northwest');
for k = 1:3
    xt = b(k).XEndPoints;
    yt = b(k).YEndPoints;
    for j = 1:numel(xt)
        text(xt(j), yt(j) + 1.0, sprintf('%.1f%%', yt(j)), ...
            'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    end
end
text(4.42, 77.5, {'配对 McNemar (274题):', ...
    'A vs E: +10.22pp (p=3.1e-4)', ...
    'F vs E: +19.71pp (p<1e-9)', ...
    'F vs A: +9.49pp (p=8.6e-4)', ...
    'Unseen F vs A: +14.93pp (p=3.2e-4)'}, ...
    'HorizontalAlignment', 'right', 'VerticalAlignment', 'top', ...
    'EdgeColor', [0.7 0.7 0.7], 'BackgroundColor', [0.98 0.98 0.98], 'FontSize', 9);
exportgraphics(fig1, fullfile(outDir, 'fig1_blind_eval_274_seen_unseen.png'), 'Resolution', 300);
exportgraphics(fig1, fullfile(outDir, 'fig1_blind_eval_274_seen_unseen.pdf'), 'ContentType', 'vector');

%% ---------------- Figure 2: Training Win-Rate & Rescue/Fork Curves ----------------
fig2 = figure('Color', 'w', 'Position', [100 100 1120 460]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% Helper: 4-quarter (8-update = 32-forest) aggregation
xQ = [16, 48, 80, 112];
eUps = D.E_s0.updates(1:32);
aUps = D.A_s0.updates;
fUps = D.F_s0.updates;

eLeafQ = zeros(1,4); aTrunkQ = zeros(1,4); fTrunkQ = zeros(1,4); fTLeafQ = zeros(1,4);
aResQ  = zeros(1,4); fResQ   = zeros(1,4); aMixQ   = zeros(1,4); fMixQ   = zeros(1,4);
for q = 1:4
    idx = (q-1)*8 + (1:8);
    eLeafQ(q) = 100 * mean([eUps(idx).leaf_success_rate]);
    aT = []; fT = []; fL23 = []; aMix = []; fMix = [];
    aq = 0; ar = 0; fq = 0; fr = 0;
    for u = idx
        afm = aUps(u).forest_metrics;
        for j = 1:numel(afm)
            rw = afm(j).rewards;
            aT(end+1) = rw(1); %#ok<AGROW>
            aMix(end+1) = (numel(unique(rw)) > 1); %#ok<AGROW>
            aq = aq + afm(j).qualifying; ar = ar + afm(j).rescued;
        end
        ffm = fUps(u).forest_metrics;
        for j = 1:numel(ffm)
            rw = ffm(j).rewards;
            fT(end+1) = rw(1); %#ok<AGROW>
            fL23(end+1) = mean(rw(3:4)); %#ok<AGROW>
            fMix(end+1) = (numel(unique(rw)) > 1); %#ok<AGROW>
            fq = fq + ffm(j).qualifying; fr = fr + ffm(j).rescued;
        end
    end
    aTrunkQ(q) = 100 * mean(aT);
    fTrunkQ(q) = 100 * mean(fT);
    fTLeafQ(q) = 100 * mean(fL23);
    aMixQ(q)   = 100 * mean(aMix);
    fMixQ(q)   = 100 * mean(fMix);
    aResQ(q)   = 100 * ar / max(1, aq);
    fResQ(q)   = 100 * fr / max(1, fq);
end

nexttile; hold on; grid on; box on;
plot(xQ, eLeafQ,  '-s', 'Color', cBlue,   'MarkerFaceColor', cBlue,   'DisplayName', 'E\_s0 盲叶胜率 (纯GRPO)');
plot(xQ, aTrunkQ, '-^', 'Color', cOrange, 'MarkerFaceColor', cOrange, 'DisplayName', 'A\_s0 盲主干胜率 (盲分叉+OPD)');
plot(xQ, fTrunkQ, '-o', 'Color', cGreen,  'MarkerFaceColor', cGreen,  'DisplayName', 'F\_s0 盲主干胜率 (2v2干预)');
plot(xQ, fTLeafQ, '--d','Color', cPurple, 'MarkerFaceColor', cPurple, 'DisplayName', 'F\_s0 教师干预叶 L2/L3 胜率');
xticks(xQ); xticklabels({'F 1-32', 'F 33-64', 'F 65-96', 'F 97-128'});
ylim([20 75]); xlabel('训练阶段（每段 32 森林 / 8 Updates）'); ylabel('On-Policy 胜率 (%)');
title('(a) 同任务流训练胜率爬坡曲线', 'FontWeight', 'bold');
legend('Location', 'northwest');

nexttile; hold on; grid on; box on;
plot(xQ, fResQ, '-o',  'Color', cGreen,  'MarkerFaceColor', cGreen,  'DisplayName', 'F\_s0 全输救回率 K\_S=0->mixed');
plot(xQ, aResQ, '-^',  'Color', cOrange, 'MarkerFaceColor', cOrange, 'DisplayName', 'A\_s0 全输救回率 (盲对照)');
plot(xQ, fMixQ, '--s', 'Color', cPurple, 'DisplayName', 'F\_s0 4叶混合森林率');
plot(xQ, aMixQ, ':d',  'Color', cGray,   'DisplayName', 'A\_s0 4叶混合森林率');
yline(25, '--r', '25% 救回率门槛', 'LineWidth', 1.3, 'LabelHorizontalAlignment', 'left');
for q = 1:4
    dy = 2.0;
    if q >= 3, dy = -3.2; end
    text(xQ(q), fResQ(q) + dy, sprintf('%.1f%%', fResQ(q)), ...
        'HorizontalAlignment', 'center', 'Color', cGreen, 'FontSize', 9, 'FontWeight', 'bold');
end
for q = 3:4
    text(xQ(q), fMixQ(q) + 2.2, sprintf('%.1f%%', fMixQ(q)), ...
        'HorizontalAlignment', 'center', 'Color', cPurple, 'FontSize', 9, 'FontWeight', 'bold');
end
xticks(xQ); xticklabels({'F 1-32', 'F 33-64', 'F 65-96', 'F 97-128'});
ylim([-3 52]); xlabel('训练阶段（每段 32 森林 / 8 Updates）'); ylabel('比例 (%)');
title('(b) 全输森林救回率与 4 叶混合率轨迹', 'FontWeight', 'bold');
legend('Location', 'northwest');

exportgraphics(fig2, fullfile(outDir, 'fig2_training_and_rescue_curves.png'), 'Resolution', 300);
exportgraphics(fig2, fullfile(outDir, 'fig2_training_and_rescue_curves.pdf'), 'ContentType', 'vector');

%% ---------------- Figure 3: Probe KL & Action Entropy Dynamics ----------------
fig3 = figure('Color', 'w', 'Position', [100 100 1120 450]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ePm = D.E_s0.probe(1:9); % updates 0..32
aPm = D.A_s0.probe;
fPm = D.F_s0.probe;
s5Pm = D.smoke_lr_5e5.probe;

nexttile; hold on; grid on; box on;
plot([ePm.forests],  [ePm.kl_from_init],  '-s', 'Color', cBlue,   'MarkerFaceColor', cBlue,   'DisplayName', 'E\_s0 (1e-4 纯GRPO)');
plot([s5Pm.forests], [s5Pm.kl_from_init], ':v', 'Color', cAmber,  'MarkerFaceColor', cAmber,  'DisplayName', 'Smoke 5e-5 (纯GRPO)');
plot([aPm.forests],  [aPm.kl_from_init],  '-^', 'Color', cOrange, 'MarkerFaceColor', cOrange, 'DisplayName', 'A\_s0 (盲分叉+OPD)');
plot([fPm.forests],  [fPm.kl_from_init],  '-o', 'Color', cGreen,  'MarkerFaceColor', cGreen,  'DisplayName', 'F\_s0 (2v2教师干预)');
xlabel('累计训练森林数 (Forests)'); ylabel('Probe KL(\pi_\theta || \pi_0)');
title('(a) 固定探针集策略移动幅度 KL 轨迹', 'FontWeight', 'bold');
legend('Location', 'northwest');

nexttile; hold on; grid on; box on;
semilogy([ePm.forests],  [ePm.action_entropy],  '-s', 'Color', cBlue,   'MarkerFaceColor', cBlue,   'DisplayName', 'E\_s0 (1e-4 纯GRPO)');
semilogy([aPm.forests],  [aPm.action_entropy],  '-^', 'Color', cOrange, 'MarkerFaceColor', cOrange, 'DisplayName', 'A\_s0 (纯反向KL: 熵坍塌至7.6e-6)');
semilogy([fPm.forests],  [fPm.action_entropy],  '-o', 'Color', cGreen,  'MarkerFaceColor', cGreen,  'DisplayName', 'F\_s0 (前向+反向KL: 2.77e-4, 36.4x A)');
yline(ePm(1).action_entropy, '--k', '0k 初始熵', 'LineWidth', 1.1);
set(gca, 'YScale', 'log');
ylim([3e-6 1e-2]);
xlabel('累计训练森林数 (Forests)'); ylabel('Probe Action 熵 H(\pi_\theta) [对数坐标]');
title('(b) 固定探针集动作策略熵轨迹（抗模式坍塌）', 'FontWeight', 'bold');
legend('Location', 'southwest');

exportgraphics(fig3, fullfile(outDir, 'fig3_probe_kl_and_entropy_dynamics.png'), 'Resolution', 300);
exportgraphics(fig3, fullfile(outDir, 'fig3_probe_kl_and_entropy_dynamics.pdf'), 'ContentType', 'vector');

%% ---------------- Figure 4: 6-Family Breakdown (All 274 vs Unseen 134) ----------------
fig4 = figure('Color', 'w', 'Position', [100 100 1160 470]);
tiledlayout(1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
shortFam = {'look\_in\_light', 'pick\_simple', 'pick\_clean', 'pick\_cool', 'pick\_heat', 'pick\_two'};

for spIdx = 1:2
    spKey = {'all', 'valid_unseen'};
    spTit = {'(a) 总集 274 题六大任务族胜率 (%)', '(b) valid\_unseen 134 题 OOD 六大任务族胜率 (%)'};
    fr = D.family_rates.(spKey{spIdx});
    M = [fr.x0k(:), fr.E_s0_128(:), fr.A_s0_128(:), fr.F_s0_128(:)];
    nexttile;
    hb = bar(M, 'grouped');
    hb(1).FaceColor = cGray;
    hb(2).FaceColor = cBlue;
    hb(3).FaceColor = cOrange;
    hb(4).FaceColor = cGreen;
    grid on; box on;
    set(gca, 'XTickLabel', shortFam, 'XTickLabelRotation', 20, 'YLim', [0 105]);
    ylabel('胜率 (%)'); title(spTit{spIdx}, 'FontWeight', 'bold');
    if spIdx == 1
        legend({'0k', 'E@128', 'A@128', 'F@128'}, 'Location', 'northeast');
    end
end
exportgraphics(fig4, fullfile(outDir, 'fig4_family_breakdown_unseen_and_all.png'), 'Resolution', 300);
exportgraphics(fig4, fullfile(outDir, 'fig4_family_breakdown_unseen_and_all.pdf'), 'ContentType', 'vector');
fprintf('All 4 MATLAB figures saved to %s\n', outDir);
