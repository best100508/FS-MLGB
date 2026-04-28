function [granular_ball_list, center_list, label_list] = gen_balls(data, distri, purity)
    times = 0;
    num_gb = 0;
    tic;
    % 所有数据作为一个球输入
    granular_ball_list = {data};
    
    % 粒球划分循环
    while true
        ball_number_1 = length(granular_ball_list);  
        granular_ball_list = splits(granular_ball_list, distri, purity);                
        ball_number_2 = length(granular_ball_list);
        if ball_number_1 == ball_number_2
            break;
        end
    end

    elapsed_time = toc;
    times = times + elapsed_time;
    num_gb = num_gb + length(granular_ball_list);
    
    feature_dim = size(data, 2) - 1;  % 减去索引列
    label_dim = size(distri, 2);
    num_balls = length(granular_ball_list);
    
    % 预分配矩阵
    center_list = zeros(num_balls, feature_dim);
    label_list = zeros(num_balls, label_dim);
    for i = 1:length(granular_ball_list)
        granular_ball = granular_ball_list{i};
        data_no_in = granular_ball(:, 1:end-1);
        idx_features = granular_ball(:, end);
        lab = distri(idx_features,:);
        % 计算中心
        center = mean(data_no_in, 1);
        center_list(i,:) = center;
        
        % 计算标签
        granular_ball_label = mean(lab, 1);
        label_list(i,:) = granular_ball_label;
    end
    
    fprintf('Average number of granular balls: %.0f\n', num_gb);
    fprintf('Average time: %.0f ms\n', times * 1000);
end

function dist = distances(data, p)
    dist = sqrt(sum((data - p).^2, 2));
end

function [granular_ball_label, purity] = get_label_and_purity(label)
    % 计算粒球标签（多标签的均值）
    granular_ball_label = mean(label, 1);
    
    % 计算DIF
    dif = DIF(label);
    
    % 计算纯度P
    purity = 1/(1 + dif);

end

function dif = DIF(label)
    n = size(label, 1);
    if n < 2
        dif = 0;
        return;
    end

    % 使用KL散度计算样本间差异
    total_KL = 0;
    count = 0;
    
    for i = 1:n
        for j = i+1:n
            % 计算两个分布之间的对称KL散度
            kl_ij = symmetric_kl_divergence(label(i,:), label(j,:));
            total_KL = total_KL + kl_ij;
            count = count + 1;
        end
    end
    
    % 计算平均KL散度作为差异度
    if count > 0
        dif = total_KL / count;
    else
        dif = 0;
    end
end

function kl_sym = symmetric_kl_divergence(p, q)
    epsilon = 1e-10;
    p_smooth = p + epsilon;
    q_smooth = q + epsilon;
    p_smooth = p_smooth / sum(p_smooth);
    q_smooth = q_smooth / sum(q_smooth);
    
    kl_pq = sum(p_smooth .* log(p_smooth ./ q_smooth));
    
    kl_qp = sum(q_smooth .* log(q_smooth ./ p_smooth));

    kl_sym = (kl_pq + kl_qp) / 2;
end

function split_balls = split_ball(data, lab)
    data_no_index = data(:, 1:end-1);
    n = size(data_no_index, 1);
    
    % 计算样本间差异
    distMatrix = zeros(n, n);
    for i = 1:n
        for j = 1:n
            if i ~= j
                distMatrix(i,j) = symmetric_kl_divergence(lab(i,:), lab(j,:));
            end
        end
    end
    
    % 找到差异最大的两个点
    [~, max_idx] = max(distMatrix(:));
    [i, j] = ind2sub(size(distMatrix), max_idx);
    p_left = data_no_index(i, :);
    p_right = data_no_index(j, :);
    
    % 计算每个数据点到两个中心点的距离
    dist_left = distances(data_no_index, p_left);
    dist_right = distances(data_no_index, p_right);
    relative_dist = dist_left - dist_right;
    
    % 生成聚类标签
    label_cluster = zeros(n, 1);
    label_cluster(relative_dist > 0) = 1;
    
    % 根据聚类标签划分数据
    ball1 = data(label_cluster == 0, :);
    ball2 = data(label_cluster == 1, :);
    
    split_balls = {}; 
    if size(ball1, 1) > 0       
        split_balls{end+1} = ball1;
    end
    if size(ball2, 1) > 0
        split_balls{end+1} = ball2;
    end
end

function granular_ball_list_new = splits(granular_ball_list, distribution, purity)
    granular_ball_list_new = {};
    
    for i = 1:length(granular_ball_list)
        granular_ball = granular_ball_list{i};
        idx_features = granular_ball(:, end);
        lab = distribution(idx_features,:);
        [~, p] = get_label_and_purity(lab);     
        if p >= purity
            granular_ball_list_new{end+1} = granular_ball;
        else
            split_balls = split_ball(granular_ball, lab);
            for j = 1:length(split_balls)
                if size(split_balls{j}, 1) > 0
                    granular_ball_list_new{end+1} = split_balls{j};
                end
            end
        end
    end
end