function [W, objectives, W_cell] = MSFS_wk(X, Y, g_features_cell, g_labels_cell, lambda, beta, gamma, max_iter, tol, L)
%
% 目标函数: 
%   min_W ||XW - Y||_F^2 + λ ∑_{k=1}^K ||W - W_k||_F^2 + γ ||W||_1 + α Tr(W L W^T)
%   其中 W_k 是基于第k个层级特征和标签计算得到的特征权重
%
% 输入参数:
%   X: 原始特征矩阵 (M x n)
%   Y: 原始标签矩阵 (M x c)
%   g_features_cell: 细胞数组 {X1, X2, ..., XK}，每个X_k是(M_k x n)特征矩阵
%   g_labels_cell: 细胞数组 {Y1, Y2, ..., YK}，每个Y_k是(M_k x c)标签分布矩阵
%   lambda: 多层级粒度一致性正则化参数
%   beta: L1正则化参数
%   gamma: 标签相关性正则化参数
%   max_iter: 最大迭代次数 (默认: 100)
%   tol: 收敛容差 (默认: 1e-6)
%   L: 标签相关性矩阵 (c x c)
%
% 输出参数:
%   W: 优化后的特征权重矩阵 (n x c)
%   objectives: 目标函数值历史
%   W_cell: 各层级的特征权重矩阵 {W1, W2, ..., WK}

% 参数默认值处理
if nargin < 7, gamma = 0.1; end
if nargin < 8, max_iter = 100; end
if nargin < 9, tol = 1e-6; end
if nargin < 10, L = []; end
rng(42);
% 确保数据为双精度
X = double(X);
Y = double(Y);
[M, n] = size(X);
c = size(Y, 2);
K = length(g_features_cell); % 层级数量

if isempty(L)
    Y_norm = Y ./ (sqrt(sum(Y.^2, 1)) + eps); 
    S = Y_norm' * Y_norm; 
    S = abs(S); 
    L = diag(sum(S, 2)) - S; 
end

W_cell = cell(1, K);
W_k_sum = zeros(n, c);

for k = 1:K
    X_k = g_features_cell{k};
    Y_k = g_labels_cell{k};   
    L_k = compute_label_correlation_gaussian(Y_k);
    W_k = compute_g_weights_graph(X_k, Y_k, L_k, gamma);
    W_cell{k} = W_k;
    W_k_sum = W_k_sum + W_k;
end

% ====================================================================
% 主优化过程
% ====================================================================
W = randn(n, c) * 0.01;
objectives = zeros(max_iter, 1); 

XtX = X' * X;  % n x n
XtY = X' * Y;  % n x c

% 设置线搜索参数
step_size = 0.01; 
max_ls_iter = 20; 
armijo_const = 1e-4; 

% 主优化循环
for iter = 1:max_iter
    W_old = W;
    grad = 2 * (XtX * W - XtY) + 2 * lambda * (K * W - W_k_sum) + 2 * gamma * (W * L);
    ls_success = false;
    current_obj_smooth = compute_smooth_objective(X, Y, W, W_cell, lambda, gamma, L);
    
    for ls_iter = 1:max_ls_iter
        W_temp = W - step_size * grad;
        
        W_new = sign(W_temp) .* max(abs(W_temp) - beta * step_size, 0);
        
        grad_diff = W_new - W;
        smooth_upper_bound = current_obj_smooth + sum(sum(grad .* grad_diff))...
                             + (1/(2*step_size)) * norm(grad_diff, 'fro')^2;

        new_obj_smooth = compute_smooth_objective(X, Y, W_new, W_cell, lambda, gamma, L);

        if new_obj_smooth <= smooth_upper_bound + armijo_const * norm(grad_diff, 'fro')^2
            W = W_new;
            ls_success = true;
            break;
        else
            step_size = step_size * 0.5;
        end
    end
    
    objectives(iter) = compute_full_objective(X, Y, W, W_cell, lambda, beta, gamma, L);

    if iter > 1
        obj_change = abs(objectives(iter) - objectives(iter-1)) / ...
                     max(1, abs(objectives(iter-1)));
        W_change = norm(W - W_old, 'fro') / norm(W_old, 'fro');
        
        if obj_change < tol && W_change < tol
            objectives = objectives(1:iter);
            break;
        end
    end

    if ls_success
        step_size = step_size * 1.1;
    else
        step_size = max(step_size * 0.5, 1e-10);
    end
end

if iter == max_iter
    objectives = objectives(1:iter);
end

end

function L = compute_label_correlation_gaussian(Y)

    [M, c] = size(Y);
    Y_t = Y'; 

    S = zeros(c, c);

    distances = [];
    for i = 1:c
        for j = i+1:c
            dist_ij = norm(Y_t(i,:) - Y_t(j,:), 2);
            distances = [distances, dist_ij];
        end
    end
    
    if isempty(distances)
        sigma = 1; 
    else
        sigma = median(distances);
        if sigma == 0
            sigma = 1; 
        end
    end

    for i = 1:c
        for j = 1:c
            if i == j
                S(i,j) = 1; 
            else
                dist_ij = norm(Y_t(i,:) - Y_t(j,:), 2);
                S(i,j) = exp(-dist_ij^2 / (2 * sigma^2));
            end
        end
    end

    S = (S + S') / 2;

    D = diag(sum(S, 2));
    L = D - S;
    
end

function W_k = compute_g_weights_graph(X_k, Y_k, L_k, alpha)

XtX = X_k' * X_k;
XtY = X_k' * Y_k;

W_k = sylvester(XtX, alpha * L_k, XtY);

end

function f = compute_smooth_objective(X, Y, W, W_cell, lambda, alpha, L)

f = norm(X * W - Y, 'fro')^2;

K = length(W_cell);
for k = 1:K
    f = f + lambda * norm(W - W_cell{k}, 'fro')^2;
end

f = f + alpha * trace(W * L* W' );
end

function obj = compute_full_objective(X, Y, W, W_cell, lambda, gamma, alpha, L)
f_smooth = compute_smooth_objective(X, Y, W, W_cell, lambda, alpha, L);
g = gamma * sum(abs(W(:)));
obj = f_smooth + g;
end