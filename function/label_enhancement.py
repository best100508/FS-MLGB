import torch
import torch.optim as optim
from tools.model import LabelEnhanceNet, GapEstimationNet, LIB_Encoder, LIB_Decoder
from tools.datasets import GetDataset
from sklearn.preprocessing import scale
from tools.measures import *
import torch.nn.functional as F
import numpy as np
import math
import warnings
import traceback

warnings.filterwarnings("ignore")


def setup_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def softmax(d, t=1):
    d = d * t
    max_vals = np.max(d, axis=1, keepdims=True)
    exp_d = np.exp(d - max_vals)
    return exp_d / np.sum(exp_d, axis=1, keepdims=True)


def logical_to_distribution(features, logical_labels, device="cuda:0", seed=100):
    """
    """
    try:
        setup_seed(int(seed))

        use_cuda = torch.cuda.is_available() and str(device).startswith("cuda")
        run_device = torch.device(device if use_cuda else "cpu")

        class Args:
            def __init__(self):
                self.h_dim = 256
                self.para_hyper = [10, 1]
                self.batch_size = 512
                self.epochs = [200, 100]
                self.log_interval = 10
                self.lr = [5e-3, 1e-3]
                self.device = run_device
                self.seed = int(seed)
                self.num_workers = 0   
        args = Args()

        num_sample = int(features.shape[0])
        f_dim = int(features.shape[1])
        d_dim = int(logical_labels.shape[1])

        # -------- 数据预处理 --------
        features_tmp = scale(np.asarray(features))
        x_data = torch.from_numpy(features_tmp.astype(np.float32)).float()   
        log_label = torch.from_numpy(np.asarray(logical_labels).astype(np.float32)).float()  

        # -------- 模型初始化 --------
        dvib_enc = LIB_Encoder(f_dim, args.h_dim).to(args.device)
        dvib_dec = LIB_Decoder(args.h_dim, d_dim).to(args.device)
        LE_Net = LabelEnhanceNet(args.h_dim, d_dim).to(args.device)
        Gap_Net = GapEstimationNet(args.h_dim).to(args.device)

        dataset = GetDataset(x_data, log_label)
        train_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=False
        )

        op_pre = optim.Adam(
            list(dvib_enc.parameters()) + list(dvib_dec.parameters()),
            lr=args.lr[0]
        )
        op = optim.Adam(
            list(LE_Net.parameters()) + list(Gap_Net.parameters()) +
            list(dvib_enc.parameters()) + list(dvib_dec.parameters()),
            lr=args.lr[1]
        )
        lr_s = torch.optim.lr_scheduler.CosineAnnealingLR(op, T_max=args.epochs[1])

        amp_enabled = args.device.type == "cuda"
        scaler_pre = torch.cuda.amp.GradScaler(enabled=amp_enabled)
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

        # -------- 预训练 --------
        for epoch_pre in range(int(args.epochs[0])):
            dvib_enc.train()
            dvib_dec.train()

            for batch_idx, (batch, log_l, idx) in enumerate(train_loader):
                batch = batch.to(args.device, non_blocking=False)
                log_l = log_l.to(args.device, non_blocking=False)

                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    mu_d, std_d = dvib_enc(batch)
                    eps = torch.randn_like(mu_d)
                    z = mu_d + std_d * eps
                    batch_hat = dvib_dec(z)

                    pre_loss_rec = F.cross_entropy(batch_hat, log_l).div(math.log(2))
                    pre_info_loss = -0.5 * (
                        1 + 2 * torch.log(std_d + 1e-12)
                        - torch.pow(mu_d, 2)
                        - torch.pow(std_d, 2)
                    ).sum(1).mean().div(math.log(2))
                    pre_loss_dvib = pre_loss_rec + args.para_hyper[0] * pre_info_loss

                op_pre.zero_grad()
                scaler_pre.scale(pre_loss_dvib).backward()
                scaler_pre.step(op_pre)
                scaler_pre.update()

            if epoch_pre % 50 == 0:
                print(f"预训练 Epoch [{epoch_pre}/{args.epochs[0]}]")

        # -------- 正式训练 --------
        for epoch in range(int(args.epochs[1])):
            dvib_enc.train()
            dvib_dec.train()
            LE_Net.train()
            Gap_Net.train()

            for batch_idx, (batch, log_l, idx) in enumerate(train_loader):
                batch = batch.to(args.device, non_blocking=False)
                log_l = log_l.to(args.device, non_blocking=False)

                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    mu_d, std_d = dvib_enc(batch)
                    eps = torch.randn_like(mu_d)
                    z = mu_d + std_d * eps
                    batch_hat = dvib_dec(z)

                    loss_rec = F.cross_entropy(batch_hat, log_l).div(math.log(2))
                    info_loss = -0.5 * (
                        1 + 2 * torch.log(std_d + 1e-12)
                        - torch.pow(mu_d, 2)
                        - torch.pow(std_d, 2)
                    ).sum(1).mean().div(math.log(2))
                    loss_dvib = loss_rec + args.para_hyper[0] * info_loss

                    d_pre = LE_Net(z)
                    gap = Gap_Net(z)
                    gap = torch.clamp(torch.abs(gap), min=1e-6)

                    lost_obj = (log_l - d_pre) ** 2
                    lost_obj = torch.mul(lost_obj, 0.5 * torch.pow(gap, -2)) + torch.log(gap)
                    lost_obj = lost_obj.mean(1, keepdim=True)

                    loss_all = loss_dvib + args.para_hyper[1] * lost_obj.mean()

                op.zero_grad()
                scaler.scale(loss_all).backward()
                scaler.step(op)
                scaler.update()

            lr_s.step()

        # -------- 推理 --------
        dvib_enc.eval()
        LE_Net.eval()

        inference_batch_size = 1024
        preds_list = []

        with torch.no_grad():
            for i in range(0, len(x_data), inference_batch_size):
                end_idx = min(i + inference_batch_size, len(x_data))
                batch_x = x_data[i:end_idx].to(args.device, non_blocking=False)

                mu_d, std_d = dvib_enc(batch_x)
                eps = torch.randn_like(mu_d)
                z = mu_d + std_d * eps
                distri_pre = LE_Net(z)
                preds_list.append(distri_pre.detach().cpu().numpy())

        distri_pre_tmp = np.concatenate(preds_list, axis=0)
        preds = softmax(distri_pre_tmp)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return np.array(preds)

    except Exception as e:
        print("logical_to_distribution 运行失败:")
        print(str(e))
        print(traceback.format_exc())
        raise