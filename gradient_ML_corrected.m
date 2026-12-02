
clear; clc; close all;

%% GLOBAL STYLE
set(groot,'defaultAxesFontSize',26);
set(groot,'defaultAxesFontWeight','bold');
set(groot,'defaultLineLineWidth',3);
set(groot,'defaultLineMarkerSize',8);

%% SAVE PATH
base_path = 'F:\PhD matlab\MATLAB\my research\improved code protease\1to 8 equation 3d hydrodynamics atpes\1-8 equan along with my fermentation interaction\ML';
save_path_all = fullfile(base_path, 'combined_figures_gradient');

if ~exist(save_path_all,'dir')
    try
        mkdir(save_path_all);
    catch ME
        warning('Could not create "%s" (%s). Saving figures to a local folder instead.', ...
            save_path_all, ME.message);
        save_path_all = fullfile(pwd, 'combined_figures_gradient');
        if ~exist(save_path_all,'dir')
            mkdir(save_path_all);
        end
    end
end
fprintf('Figures will be saved to: %s\n', save_path_all);

%% ========================================================================
% MULTI-RUN SETTINGS
% ========================================================================
%
% To address the reviewer comment on single-run reporting, the entire
% split -> normalize -> train -> evaluate pipeline below is repeated
% n_runs times, each with an independent random train/val/test split
% and independent weight initialization (rng(seed) reseeds everything,
% including the SGD/MBGD stochastic sampling and Adam-family updates).
% Performance is reported as mean +/- std across runs.
%
% NOTE ON RUNTIME: each run repeats the full alpha-grid search
% (length(alphas) candidates) for all 9 methods x 4 outputs, up to
% 10,000 epochs each. n_runs = 10 will therefore take roughly 10x as
% long as a single run. Reduce n_runs (e.g. to 3-5) for a quick check,
% or reduce `epochs`/`alphas` length for the multi-run study and use
% the full grid only for the final reported model.
% ========================================================================

n_runs = 10;
seeds  = 0:(n_runs-1);

%% 1. LOAD DATA
data_file = fullfile(base_path, 'process_data.xlsx');
if ~isfile(data_file)
    error(['Could not find "%s".\n' ...
           'Move/copy process_data.xlsx into that folder, or update ' ...
           '"base_path" at the top of the script to wherever the file ' ...
           'actually lives.'], data_file);
end
data = readtable(data_file);

X_raw = table2array(data(:, {'x2','x4','x5'}));
Y_raw = table2array(data(:, {'y_fermentation','y_interaction','y_top_phase','y_bottom_phase'}));

n_obs = size(X_raw,1);

%% 3. SETTINGS
methods = {'GD','SGD','MBGD','Momentum','NAG','Adagrad','RMSProp','Adadelta','Adamax'};
alphas = logspace(-5,-3.2,10);

epochs = 10000;
batch_size = 32;
patience = 500;

n_methods = length(methods);
n_out = size(Y_raw,2);

datasets = {'Training','Validation','Test'};
output_names = {'y_fermentation','y_interaction',...
                'y_top_phase','y_bottom_phase'};
input_names = {'x2','x4','x5'};

%% ========================================================================
% CROSS-RUN STORAGE
% ========================================================================
% metrics_allruns(run, method, output, dataset, metric)
%   dataset: 1=Train, 2=Val, 3=Test
%   metric : 1=R2, 2=RMSE, 3=MAE
metrics_allruns = zeros(n_runs, n_methods, n_out, 3, 3);

convergence_epoch_allruns = zeros(n_runs, n_out, n_methods);
convergence_mse_allruns   = zeros(n_runs, n_out, n_methods);

% Rank of each method per output, per run, based on TEST R2
% (rank 1 = best / highest R2)
rank_testR2_allruns = zeros(n_runs, n_out, n_methods);

% Final weights/bias per run (for mean +/- std reporting)
% dims: (run, weight_index[1:3], output, method)
final_w_allruns = zeros(n_runs, 3, n_out, n_methods);
final_b_allruns = zeros(n_runs, n_out, n_methods);

% Data + results from run 1 are retained for the diagnostic plots below
% (plotting every run separately would produce n_runs x as many figures).
run1_saved = struct();

%% ========================================================================
% MULTI-RUN LOOP
% ========================================================================

for run = 1:n_runs

    seed = seeds(run);
    rng(seed);

    fprintf('\n\n############################################################\n');
    fprintf('RUN %d/%d (seed = %d)\n', run, n_runs, seed);
    fprintf('############################################################\n');

    %% ---- 2. SPLIT RAW DATA FIRST (no leakage into normalization) ----
    idx = randperm(n_obs);

    n_train = floor(0.7*n_obs);
    n_val   = floor(0.15*n_obs);

    train_idx = idx(1:n_train);
    val_idx   = idx(n_train+1:n_train+n_val);
    test_idx  = idx(n_train+n_val+1:end);

    X_train_raw = X_raw(train_idx,:);
    Y_train_raw = Y_raw(train_idx,:);

    X_val_raw = X_raw(val_idx,:);
    Y_val_raw = Y_raw(val_idx,:);

    X_test_raw = X_raw(test_idx,:);
    Y_test_raw = Y_raw(test_idx,:);

    %% ---- NORMALIZE USING TRAINING-SET STATISTICS ONLY ----
    X_min = min(X_train_raw,[],1);
    X_max = max(X_train_raw,[],1);
    X_range = X_max - X_min;
    X_range(X_range==0) = 1;

    Y_min = min(Y_train_raw,[],1);
    Y_max = max(Y_train_raw,[],1);
    Y_range = Y_max - Y_min;
    Y_range(Y_range==0) = 1;

    X_train = (X_train_raw - X_min) ./ X_range;
    X_val   = (X_val_raw   - X_min) ./ X_range;
    X_test  = (X_test_raw  - X_min) ./ X_range;

    Y_train = (Y_train_raw - Y_min) ./ Y_range;
    Y_val   = (Y_val_raw   - Y_min) ./ Y_range;
    Y_test  = (Y_test_raw  - Y_min) ./ Y_range;

    %% ---- STORAGE FOR THIS RUN ----
    y_pred_train_all = zeros(size(X_train,1), n_out, n_methods);
    y_pred_val_all   = zeros(size(X_val,1), n_out, n_methods);
    y_pred_test_all  = zeros(size(X_test,1), n_out, n_methods);

    mse_train_hist_best = cell(n_out,n_methods);
    mse_val_hist_best   = cell(n_out,n_methods);
    mse_test_hist_best  = cell(n_out,n_methods);

    w_hist_best = cell(n_out,n_methods);
    b_hist_best = cell(n_out,n_methods);

    final_w = zeros(3,n_out,n_methods);
    final_b = zeros(n_out,n_methods);

    convergence_epoch = zeros(n_out,n_methods);
    convergence_mse   = zeros(n_out,n_methods);

    %% ---- 4. TRAINING ----
    for m = 1:n_methods
        method = methods{m};
        fprintf('\nTraining %s...\n', method);

        for out = 1:n_out

            y_tr = Y_train(:,out);
            y_v  = Y_val(:,out);
            y_te = Y_test(:,out);

            best_val_global = inf;

            for a = 1:length(alphas)
                alpha = alphas(a);

                w = zeros(3,1); b = 0;
                m_w = zeros(3,1); v_w = zeros(3,1);
                m_b = 0; v_b = 0;

                mse_tr = zeros(epochs,1);
                mse_va = zeros(epochs,1);
                mse_te = zeros(epochs,1);
                w_hist = zeros(3,epochs);
                b_hist = zeros(1,epochs);

                best_val_local = inf;
                patience_cnt = 0;

                for ep = 1:epochs

                    y_hat = X_train*w + b;
                    err = y_hat - y_tr;

                    grad_w = (2/length(y_tr))*(X_train'*err);
                    grad_b = (2/length(y_tr))*sum(err);

                    switch method
                        case 'GD'
                            w = w - alpha*grad_w; b = b - alpha*grad_b;
                        case 'SGD'
                            i = randi(length(y_tr));
                            xi = X_train(i,:)';
                            ei = (xi'*w+b)-y_tr(i);
                            w = w - alpha*(2*ei*xi); b = b - alpha*(2*ei);
                        case 'MBGD'
                            id = randperm(length(y_tr), batch_size);
                            Xb = X_train(id,:); yb = y_tr(id);
                            errb = Xb*w+b-yb;
                            w = w - alpha*(2/batch_size)*(Xb'*errb);
                            b = b - alpha*(2/batch_size)*sum(errb);
                        case 'Momentum'
                            m_w = 0.9*m_w + grad_w; m_b = 0.9*m_b + grad_b;
                            w = w - alpha*m_w; b = b - alpha*m_b;
                        case 'NAG'
                            look_w = w - 0.9*m_w; look_b = b - 0.9*m_b;
                            err_l = X_train*look_w+look_b-y_tr;
                            g_w = (2/length(y_tr))*(X_train'*err_l);
                            g_b = (2/length(y_tr))*sum(err_l);
                            m_w = 0.9*m_w + g_w; m_b = 0.9*m_b + g_b;
                            w = w - alpha*m_w; b = b - alpha*m_b;
                        case 'Adagrad'
                            v_w = v_w + grad_w.^2; v_b = v_b + grad_b.^2;
                            w = w - alpha*grad_w./(sqrt(v_w)+1e-8);
                            b = b - alpha*grad_b./(sqrt(v_b)+1e-8);
                        case 'RMSProp'
                            v_w = 0.9*v_w + 0.1*grad_w.^2;
                            v_b = 0.9*v_b + 0.1*grad_b.^2;
                            w = w - alpha*grad_w./(sqrt(v_w)+1e-8);
                            b = b - alpha*grad_b./(sqrt(v_b)+1e-8);
                        case 'Adadelta'
                            v_w = 0.95*v_w + 0.05*grad_w.^2;
                            v_b = 0.95*v_b + 0.05*grad_b.^2;
                            w = w - grad_w./(sqrt(v_w)+1e-8);
                            b = b - grad_b./(sqrt(v_b)+1e-8);
                        case 'Adamax'
                            m_w = 0.9*m_w + 0.1*grad_w;
                            m_b = 0.9*m_b + 0.1*grad_b;
                            v_w = max(0.999*v_w, abs(grad_w));
                            v_b = max(0.999*v_b, abs(grad_b));
                            w = w - alpha*m_w./(v_w+1e-8);
                            b = b - alpha*m_b./(v_b+1e-8);
                    end

                    mse_tr(ep) = mean((X_train*w+b - y_tr).^2);
                    mse_va(ep) = mean((X_val*w+b - y_v).^2);
                    mse_te(ep) = mean((X_test*w+b - y_te).^2);

                    w_hist(:,ep) = w;
                    b_hist(ep) = b;

                    if mse_va(ep) < best_val_local
                        best_val_local = mse_va(ep);
                        best_w = w; best_b = b;
                        best_ep = ep;
                        best_w_hist = w_hist(:,1:ep);
                        best_b_hist = b_hist(1:ep);
                        best_hist_tr = mse_tr(1:ep);
                        best_hist_va = mse_va(1:ep);
                        best_hist_te = mse_te(1:ep);
                        patience_cnt = 0;
                    else
                        patience_cnt = patience_cnt + 1;
                        if patience_cnt > patience, break; end
                    end
                end

                if best_val_local < best_val_global
                    best_val_global = best_val_local;

                    best_w_final = best_w;
                    best_b_final = best_b;

                    final_wh = best_w_hist;
                    final_bh = best_b_hist;
                    final_tr = best_hist_tr;
                    final_va = best_hist_va;
                    final_te = best_hist_te;
                    final_ep = best_ep;
                end
            end

            final_w(:,out,m) = best_w_final;
            final_b(out,m) = best_b_final;

            convergence_epoch(out,m) = final_ep;
            convergence_mse(out,m) = best_val_global;

            w_hist_best{out,m} = final_wh;
            b_hist_best{out,m} = final_bh;
            mse_train_hist_best{out,m} = final_tr;
            mse_val_hist_best{out,m}   = final_va;
            mse_test_hist_best{out,m}  = final_te;

            y_pred_train_all(:,out,m) = X_train*best_w_final + best_b_final;
            y_pred_val_all(:,out,m)   = X_val*best_w_final + best_b_final;
            y_pred_test_all(:,out,m)  = X_test*best_w_final + best_b_final;
        end

    end

    %% ---- METRICS FOR THIS RUN ----
    for m = 1:n_methods
        for out = 1:n_out

            % TRAIN
            y = Y_train(:,out);
            yhat = y_pred_train_all(:,out,m);
            R2 = 1 - sum((y-yhat).^2)/sum((y-mean(y)).^2);
            RMSE = sqrt(mean((y-yhat).^2));
            MAE = mean(abs(y-yhat));
            metrics_allruns(run,m,out,1,:) = [R2 RMSE MAE];

            % VALIDATION
            y = Y_val(:,out);
            yhat = y_pred_val_all(:,out,m);
            R2 = 1 - sum((y-yhat).^2)/sum((y-mean(y)).^2);
            RMSE = sqrt(mean((y-yhat).^2));
            MAE = mean(abs(y-yhat));
            metrics_allruns(run,m,out,2,:) = [R2 RMSE MAE];

            % TEST
            y = Y_test(:,out);
            yhat = y_pred_test_all(:,out,m);
            R2 = 1 - sum((y-yhat).^2)/sum((y-mean(y)).^2);
            RMSE = sqrt(mean((y-yhat).^2));
            MAE = mean(abs(y-yhat));
            metrics_allruns(run,m,out,3,:) = [R2 RMSE MAE];

        end
    end

    convergence_epoch_allruns(run,:,:) = convergence_epoch;
    convergence_mse_allruns(run,:,:)   = convergence_mse;

    final_w_allruns(run,:,:,:) = final_w;
    final_b_allruns(run,:,:)   = final_b;

    % Rank methods per output by TEST R2 (1 = best)
    for out = 1:n_out
        test_R2_this_run = squeeze(metrics_allruns(run,:,out,3,1));
        [~,order] = sort(test_R2_this_run,'descend');
        ranks = zeros(1,n_methods);
        ranks(order) = 1:n_methods;
        rank_testR2_allruns(run,out,:) = ranks;
    end

    if run == 1
        run1_saved.X_train = X_train;
        run1_saved.X_val   = X_val;
        run1_saved.X_test  = X_test;
        run1_saved.Y_train = Y_train;
        run1_saved.Y_val   = Y_val;
        run1_saved.Y_test  = Y_test;
        run1_saved.y_pred_train_all = y_pred_train_all;
        run1_saved.y_pred_val_all   = y_pred_val_all;
        run1_saved.y_pred_test_all  = y_pred_test_all;
        run1_saved.mse_train_hist_best = mse_train_hist_best;
        run1_saved.mse_val_hist_best   = mse_val_hist_best;
        run1_saved.mse_test_hist_best  = mse_test_hist_best;
        run1_saved.w_hist_best = w_hist_best;
        run1_saved.b_hist_best = b_hist_best;
        run1_saved.final_w = final_w;
        run1_saved.final_b = final_b;
        run1_saved.convergence_epoch = convergence_epoch;
        run1_saved.convergence_mse = convergence_mse;
    end

end

%% ========================================================================
% AGGREGATE ACROSS RUNS: MEAN +/- STD
% ========================================================================

metrics_mean = squeeze(mean(metrics_allruns,1));  % (method, output, dataset, metric)
metrics_std  = squeeze(std(metrics_allruns,0,1));

metric_names = {'R2','RMSE','MAE'};

fprintf('\n\n============================================================\n');
fprintf(' PERFORMANCE ACROSS %d INDEPENDENT RUNS (MEAN +/- STD)\n', n_runs);
fprintf('============================================================\n');

MultiRunTable = table;

for m = 1:n_methods
    for out = 1:n_out
        for d = 1:3

            R2_mean = metrics_mean(m,out,d,1); R2_std = metrics_std(m,out,d,1);
            RMSE_mean = metrics_mean(m,out,d,2); RMSE_std = metrics_std(m,out,d,2);
            MAE_mean = metrics_mean(m,out,d,3); MAE_std = metrics_std(m,out,d,3);

            MultiRunTable = [MultiRunTable;
                table({methods{m}}, output_names(out), datasets(d), ...
                R2_mean, R2_std, RMSE_mean, RMSE_std, MAE_mean, MAE_std, ...
                'VariableNames',{'Method','Output','Dataset', ...
                'R2_mean','R2_std','RMSE_mean','RMSE_std','MAE_mean','MAE_std'})]; %#ok<AGROW>

        end
    end
end

disp(MultiRunTable);

fprintf('\nTest-set summary (mean +/- std over %d runs):\n', n_runs);
for out = 1:n_out
    fprintf('\n--- Output: %s ---\n', output_names{out});
    for m = 1:n_methods
        fprintf('  %-10s : R2 = %.4f +/- %.4f | RMSE = %.4f +/- %.4f | MAE = %.4f +/- %.4f\n', ...
            methods{m}, ...
            metrics_mean(m,out,3,1), metrics_std(m,out,3,1), ...
            metrics_mean(m,out,3,2), metrics_std(m,out,3,2), ...
            metrics_mean(m,out,3,3), metrics_std(m,out,3,3));
    end
end

%% ========================================================================
% RANKING STABILITY (TEST R2)
% ========================================================================
% Demonstrates whether the relative ordering of methods is consistent
% across independent runs -- rank 1 = best (highest test R2) in a given
% run. A low std of rank indicates a stable/robust ranking; a high std
% indicates the ranking is sensitive to the particular train/val/test
% split and initialization.

rank_mean = squeeze(mean(rank_testR2_allruns,1)); % (output, method)
rank_std  = squeeze(std(rank_testR2_allruns,0,1));

fprintf('\n\n============================================================\n');
fprintf(' RANKING STABILITY ACROSS %d RUNS (based on Test R2, 1 = best)\n', n_runs);
fprintf('============================================================\n');

RankingTable = table;

for out = 1:n_out
    fprintf('\n--- Output: %s ---\n', output_names{out});

    [~,order] = sort(rank_mean(out,:),'ascend');

    for k = 1:n_methods
        m = order(k);
        fprintf('  %-10s : mean rank = %.2f +/- %.2f\n', ...
            methods{m}, rank_mean(out,m), rank_std(out,m));

        RankingTable = [RankingTable;
            table({methods{m}}, output_names(out), ...
            rank_mean(out,m), rank_std(out,m), ...
            'VariableNames',{'Method','Output','MeanRank','StdRank'})]; %#ok<AGROW>
    end
end

fprintf(['\nNOTE: mean/std rank is computed within each output across the ' ...
    '%d runs; a std near 0 indicates that method consistently occupies ' ...
    'the same relative position regardless of the random split/seed.\n'], n_runs);

%% ========================================================================
% CONVERGENCE (AGGREGATED)
% ========================================================================

fprintf('\n==== CONVERGENCE (MEAN +/- STD OVER %d RUNS) ====\n', n_runs);

conv_epoch_mean = squeeze(mean(convergence_epoch_allruns,1));
conv_epoch_std  = squeeze(std(convergence_epoch_allruns,0,1));
conv_mse_mean   = squeeze(mean(convergence_mse_allruns,1));
conv_mse_std    = squeeze(std(convergence_mse_allruns,0,1));

conv_table = table;

for m = 1:n_methods
    for out = 1:n_out

        conv_table = [conv_table;
            table({methods{m}}, output_names(out), ...
            conv_epoch_mean(out,m), conv_epoch_std(out,m), ...
            conv_mse_mean(out,m), conv_mse_std(out,m), ...
            'VariableNames',{'Method','Output','Epoch_mean','Epoch_std', ...
            'Best_MSE_mean','Best_MSE_std'})]; %#ok<AGROW>
    end
end

disp(conv_table);

%% ================= FINAL WEIGHTS & BIAS (MEAN +/- STD OVER ALL RUNS) =================
fprintf('\n==== FINAL WEIGHTS & BIAS (MEAN +/- STD OVER %d RUNS) ====\n', n_runs);

w_mean = squeeze(mean(final_w_allruns,1));  % (3, output, method)
w_std  = squeeze(std(final_w_allruns,0,1));
b_mean = squeeze(mean(final_b_allruns,1));  % (output, method)
b_std  = squeeze(std(final_b_allruns,0,1));

wb_table = table;

for m = 1:n_methods
    for out = 1:n_out

        w1_mean = w_mean(1,out,m); w1_std = w_std(1,out,m);
        w2_mean = w_mean(2,out,m); w2_std = w_std(2,out,m);
        w3_mean = w_mean(3,out,m); w3_std = w_std(3,out,m);
        bias_mean = b_mean(out,m); bias_std = b_std(out,m);

        wb_table = [wb_table;
            table({methods{m}}, output_names(out), ...
            w1_mean, w1_std, w2_mean, w2_std, w3_mean, w3_std, bias_mean, bias_std, ...
            'VariableNames',{'Method','Output', ...
            'w1_mean','w1_std','w2_mean','w2_std','w3_mean','w3_std', ...
            'Bias_mean','Bias_std'})]; %#ok<AGROW>
    end
end

disp(wb_table);

fprintf('\nFinal weights/bias (mean +/- std over %d runs):\n', n_runs);
for out = 1:n_out
    fprintf('\n--- Output: %s ---\n', output_names{out});
    for m = 1:n_methods
        fprintf('  %-10s : w1 = %8.4f +/- %.4f | w2 = %8.4f +/- %.4f | w3 = %8.4f +/- %.4f | b = %8.4f +/- %.4f\n', ...
            methods{m}, ...
            w_mean(1,out,m), w_std(1,out,m), ...
            w_mean(2,out,m), w_std(2,out,m), ...
            w_mean(3,out,m), w_std(3,out,m), ...
            b_mean(out,m), b_std(out,m));
    end
end

%% ================= PLOTTING (REPRESENTATIVE: RUN 1) =================
fprintf(['\nNOTE: The figures below are generated from Run 1 (seed = %d) only, ' ...
    'as a representative diagnostic. Reported numeric performance above ' ...
    '(mean +/- std) reflects all %d independent runs.\n'], seeds(1), n_runs);

X_train = run1_saved.X_train;
X_val   = run1_saved.X_val;
X_test  = run1_saved.X_test;
Y_train = run1_saved.Y_train;
Y_val   = run1_saved.Y_val;
Y_test  = run1_saved.Y_test;

y_pred_train_all = run1_saved.y_pred_train_all;
y_pred_val_all   = run1_saved.y_pred_val_all;
y_pred_test_all  = run1_saved.y_pred_test_all;

mse_train_hist_best = run1_saved.mse_train_hist_best;
mse_val_hist_best   = run1_saved.mse_val_hist_best;
mse_test_hist_best  = run1_saved.mse_test_hist_best;

w_hist_best = run1_saved.w_hist_best;
b_hist_best = run1_saved.b_hist_best;

colors = lines(n_methods);
markers = {'o','s','d','^','v','>','<','p','h'};

Y_sets = {Y_train, Y_val, Y_test};
Y_pred_sets = {y_pred_train_all, y_pred_val_all, y_pred_test_all};
X_sets = {X_train, X_val, X_test};

% MSE PLOTS
for d = 1:3
    figure; hold on;
    for m = 1:n_methods
        mse = mse_train_hist_best{1,m};
        if d==2, mse = mse_val_hist_best{1,m}; end
        if d==3, mse = mse_test_hist_best{1,m}; end
        if isempty(mse), continue; end

        plot(mse,'Color',colors(m,:),'Marker',markers{m},...
            'MarkerIndices',round(linspace(1,length(mse),10)),...
            'DisplayName',methods{m});
    end
    set(gca,'YScale','log','LineWidth',3); box on;
    xlabel('Epoch'); ylabel('MSE'); title(datasets{d});
    legend show;
    % SAVE
    save_myfig(save_path_all, sprintf('MSE_%s', datasets{d}));
end

for d = 1:3
    for out = 1:n_out

        figure; hold on;

        for m = 1:n_methods

            scatter(Y_sets{d}(:,out), ...
                    Y_pred_sets{d}(:,out,m), ...
                    64, ...
                    markers{m}, ...
                    'MarkerEdgeColor', colors(m,:), ...
                    'LineWidth', 1.5, ...
                    'DisplayName', methods{m});
        end

        % Ideal line
        plot([0 1],[0 1], 'k--', 'LineWidth', 3, 'DisplayName','Ideal');

        % Styling
        set(gca, 'LineWidth', 3);
        box on;

        xlabel('Actual');
        ylabel('Predicted');

        title(sprintf('%s - %s (Run 1)', datasets{d}, output_names{out}));

        legend show;

        % Save
        save_myfig(save_path_all, ...
            sprintf('Actual_vs_Predicted_%s_%s', datasets{d}, output_names{out}));
    end
end
%% ================= INPUT vs OUTPUT =================
for d = 1:3
    for in = 1:3
        for out = 1:4

            figure; hold on;

            Xd = X_sets{d};
            Yd = Y_sets{d};
            Ypd = Y_pred_sets{d};

            % Sort to avoid zig-zag
            [xs, idxs] = sort(Xd(:,in));

            % Actual
            scatter(xs, Yd(idxs,out), 60, 'k', 'filled', ...
                'DisplayName','Actual');

            % Predictions
            for m = 1:n_methods
                yp = Ypd(:,out,m);

                plot(xs, yp(idxs), ...
                    'Color', colors(m,:), ...
                    'LineWidth',3, ...
                    'DisplayName', methods{m});
            end

            set(gca,'LineWidth',3);
            box on;
            xlabel(input_names{in});
            ylabel(output_names{out});
            title(sprintf('%s: %s vs %s (Run 1)', ...
                datasets{d}, input_names{in}, output_names{out}));

            legend show;
             save_myfig(save_path_all,...
                sprintf('Input_%s_vs_%s_%s',input_names{in},output_names{out},datasets{d}));
        end
    end

end
%% ================= 3D FINAL PLOTS =================
colors_out = lines(n_out);

for m = 1:n_methods

    figure; hold on;

    for out = 1:n_out

        wh = w_hist_best{out,m};
        bh = b_hist_best{out,m};
        mse = mse_train_hist_best{out,m};

        if isempty(wh), continue; end

        ep = 1:length(mse);

        mse_n = mse / max(mse);
        w1 = wh(1,:) / max(abs(wh(1,:)));
        w2 = wh(2,:) / max(abs(wh(2,:)));
        w3 = wh(3,:) / max(abs(wh(3,:)));
        b  = bh / max(abs(bh));

        c = colors_out(out,:);

        plot3(mse_n, ep, w1, '-',  'Color',c,'DisplayName',sprintf('Out%d-w1',out));
        plot3( mse_n, ep, w2, '--', 'Color',c,'DisplayName',sprintf('Out%d-w2',out));
        plot3( mse_n, ep, w3, ':',  'Color',c,'DisplayName',sprintf('Out%d-w3',out));
        plot3(mse_n, ep, b, '-.', 'Color',c,'DisplayName',sprintf('Out%d-b',out));
    end

    set(gca,'LineWidth',3);
    box on;
    view(135,25);

    ylabel('Epoch');
    zlabel('Weights / Bias');
    xlabel('MSE');

    title(sprintf('%s (Run 1)', methods{m}));
    legend('Location','bestoutside');

    % SAVE
    save_myfig(save_path_all, sprintf('MSE_Run1_%s', methods{m}));
end

%% ========================================================================
% LOCAL FUNCTIONS
% ========================================================================

function save_myfig(save_path, name)
    savefig(gcf, fullfile(save_path, [name '.fig']));
    saveas(gcf, fullfile(save_path, [name '.png']));
end
