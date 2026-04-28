function RankingLoss = Ranking_loss(Outputs, test_target)
    % Computing the ranking loss
    % Outputs: the predicted outputs of the classifier, the output of the ith instance for the jth class is stored in Outputs(j,i)
    % test_target: the actual labels of the test instances, if the ith instance belong to the jth class, test_target(j,i)=1, otherwise test_target(j,i)=-1

    [num_class, num_instance] = size(Outputs);
    temp_Outputs = [];
    temp_test_target = [];
    
    % Filter instances that are not all positive or all negative
    for i = 1:num_instance
        temp = test_target(:,i);
        if ~(all(temp==0) || all(temp==1))   % 不是全 0 且不是全 1
            temp_Outputs      = [temp_Outputs,      Outputs(:,i)];
            temp_test_target  = [temp_test_target,  temp];
        end
    end
    
    Outputs = temp_Outputs;
    test_target = temp_test_target;     
    [num_class, num_instance] = size(Outputs);
    
    % Precompute label information
    Label = cell(num_instance, 1);
    not_Label = cell(num_instance, 1);
    Label_size = zeros(1, num_instance);
    
    for i = 1:num_instance
        temp = test_target(:, i);
        Label_size(1, i) = sum(temp == 1);  % Count positive labels
        
        for j = 1:num_class
            if temp(j) == 1
                Label{i,1}     = [Label{i,1}, j];
            else                % 此时 temp(j)==0
                not_Label{i,1} = [not_Label{i,1}, j];
            end
        end
    end
    
    % Calculate ranking loss
    rankloss = 0;
    rl_binary = zeros(1, num_instance);
    
    for i = 1:num_instance
        m = Label_size(i);  % Number of relevant labels
        n = num_class - m;  % Number of irrelevant labels
        
        % Skip if no relevant or irrelevant labels
        if m == 0 || n == 0
            rl_binary(i) = 0;
            continue;
        end
        
        temp = 0;
        for j = 1:m
            for k = 1:n
                if Outputs(Label{i, 1}(j), i) <= Outputs(not_Label{i, 1}(k), i)
                    temp = temp + 1;
                end
            end
        end
        
        % Use the correct m and n (not the loop variables)
        rl_binary(i) = temp / (m * n);
        rankloss = rankloss + rl_binary(i);
    end
    
    RankingLoss = rankloss / num_instance;
end