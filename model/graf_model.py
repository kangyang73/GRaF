import torch
import os
from model.transformer import GRAF
from model.feature_net import ResUNet


class GRAFModel(object):
    def __init__(
        self,
        args,
        out_folder,
        load_opt=True,
        load_scheduler=True,
    ):
        self.args = args
        device = torch.device("cuda:{}".format(args.gpu))

        embed_size = 3 + 3 * 2 * args.num_freqs
        self.net_coarse = GRAF(
            args,
            in_feat_ch=self.args.coarse_feat_dim,
            posenc_dim=embed_size,
            viewenc_dim=embed_size,
            txenc_dim=embed_size,
            ret_alpha=args.num_importance > 0,
        ).to(device)

        if args.single_net or args.num_importance == 0:
            self.net_fine = None
        else:
            self.net_fine = GRAF(
                args,
                in_feat_ch=self.args.fine_feat_dim,
                posenc_dim=embed_size,
                viewenc_dim=embed_size,
                txenc_dim=embed_size,
                ret_alpha=True,
            ).to(device)

        self.feature_net = ResUNet(
            coarse_out_ch=self.args.coarse_feat_dim,
            fine_out_ch=self.args.fine_feat_dim,
            single_net=self.args.single_net,
        ).to(device)

        if self.net_fine is not None:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.net_coarse.parameters()},
                    {"params": self.net_fine.parameters()},
                    {"params": self.feature_net.parameters(), "lr": args.lrate_feature},
                ],
                lr=args.lrate_graf,
            )
        else:
            self.optimizer = torch.optim.Adam(
                [
                    {"params": self.net_coarse.parameters()},
                    {"params": self.feature_net.parameters(), "lr": args.lrate_feature},
                ],
                lr=args.lrate_graf,
            )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.num_iters,
            eta_min=1e-6,
        )

        self.start_step = self.load_from_ckpt(
            out_folder,
            load_opt=load_opt,
            load_scheduler=load_scheduler,
        )

    def switch_to_eval(self):
        self.net_coarse.eval()
        self.feature_net.eval()
        if self.net_fine is not None:
            self.net_fine.eval()

    def switch_to_train(self):
        self.net_coarse.train()
        self.feature_net.train()
        if self.net_fine is not None:
            self.net_fine.train()

    def save_model(self, filename):
        to_save = {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "net_coarse": self.net_coarse.state_dict(),
            "feature_net": self.feature_net.state_dict(),
        }
        if self.net_fine is not None:
            to_save["net_fine"] = self.net_fine.state_dict()
        torch.save(to_save, filename)

    def load_model(self, filename, load_opt=True, load_scheduler=True):
        to_load = torch.load(
            filename,
            map_location="cuda:{}".format(self.args.gpu),
        )
        if load_opt:
            self.optimizer.load_state_dict(to_load["optimizer"])
        if load_scheduler:
            self.scheduler.load_state_dict(to_load["scheduler"])
        self.net_coarse.load_state_dict(to_load["net_coarse"])
        self.feature_net.load_state_dict(to_load["feature_net"])
        if self.net_fine is not None and "net_fine" in to_load.keys():
            self.net_fine.load_state_dict(to_load["net_fine"])

    def load_from_ckpt(
        self,
        out_folder,
        load_opt=True,
        load_scheduler=True,
        force_latest_ckpt=False,
    ):
        ckpts = []
        if os.path.exists(out_folder):
            ckpts = [
                os.path.join(out_folder, f)
                for f in sorted(os.listdir(out_folder))
                if f.endswith(".pth") and f != "model_best.pth"
            ]

        best_path = os.path.join(out_folder, "model_best.pth")
        if self.args.mode == "test" and os.path.isfile(best_path) and not force_latest_ckpt:
            ckpts = [best_path]

        if self.args.resume_from and not force_latest_ckpt:
            if os.path.isfile(self.args.resume_from):
                ckpts = [self.args.resume_from]

        if len(ckpts) > 0 and self.args.resume:
            fpath = ckpts[-1]
            self.load_model(fpath, load_opt, load_scheduler)
            if "model_best" in fpath:
                step = 0
                print("Reloading best model from {}".format(fpath))
            else:
                step = int(fpath[-10:-4])
                print("Reloading from {}, starting at step={}".format(fpath, step))
        else:
            print("No ckpts found, training from scratch...")
            step = 0

        return step
