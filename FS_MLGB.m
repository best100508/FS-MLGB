clc; clear;
addpath(genpath(pwd));
folderPath = 'E:\Code\datasets\multi-label\datasets'; 
addpath(genpath(folderPath));

% Set up the Python environment
terminate(pyenv);

pyenv( ...
    'Version', 'E:\Anaconda3\envs\py3.10\python.exe', ...
    'ExecutionMode', 'OutOfProcess' ...
);

python_module_path = 'E:\Code\4';
if count(py.sys.path, python_module_path) == 0
    insert(py.sys.path, int32(0), python_module_path);
end

datalist = {'emotion'};
purity_values = [0.9995,0.9999,0.99995,0.99999];  
Num = 10;

lambda_values = [0.001,0.01,0.1,1,10,100];
beta_values = [0.01,0.1,1,10];
gamma_values = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0];

max_iter_inner = 100;
tol = 1e-5;

resultFolder = ' ';
mkdir(resultFolder);

py.torch.cuda.init();
py.torch.cuda.empty_cache();

min_vals = min(train_data_fold, [], 1);
max_vals = max(train_data_fold, [], 1);
range = max_vals - min_vals;
range(range == 0) = 1;

norm_datatrain = (train_data_fold - min_vals) ./ range;

py_train_data = py.numpy.array(double(norm_datatrain));
py_train_labels = py.numpy.array(double(train_targets_fold));
py_seed = int32(42);

preds_py = py.label_enhancement.logical_to_distribution(...
    py_train_data, py_train_labels, ...
    pyargs('device', 'cuda:0', 'seed', py_seed));

distri_train = double(preds_py);

data_index_train = [norm_datatrain, (1:size(norm_datatrain,1))'];

Center_list = cell(1, length(purity_values));
Label_list = cell(1, length(purity_values));
for i_purity = 1:length(purity_values)
    purity = purity_values(i_purity);
    [~, center_list, label_list] = gen_balls(...
        data_index_train, distri_train, purity);
    Center_list{i_purity} = center_list;
    Label_list{i_purity} = label_list;
end
        
% Store the results
distri_train_cell{fold} = distri_train;
Center_list_cell{fold} = Center_list;
Label_list_cell{fold} = Label_list;
norm_info_cell{fold} = struct('min_vals', min_vals, 'range', range, ...
                             'trainIdx', trainIdx, 'testIdx', testIdx); 

[W, ~, ~] = MSFS_wk(norm_datatrain, train_targets_fold, Center_list, Label_list, ...
                      lambda, beta, gamma, ...
                      max_iter_inner, tol);
                
% Calculate the importance of features and select the features
feature_importance = sum(abs(W), 2);
[~, subset] = sort(feature_importance, 'descend');
                    