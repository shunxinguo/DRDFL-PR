import torch
import torch.nn as nn
import torch.optim as optim
import os
from utils.modelsel import modelsel,train_modelsel

from alg.core.comm import communication
from utils.AdamW import AdamW
# from utils.traineval_lg import *
from utils.traineval_lg_domain import *
from utils.test import *
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from alg.fully_connect import *
from alg.partially_connect import *

class fedlearn(torch.nn.Module):
    def __init__(self, args):
        super(fedlearn, self).__init__()
        self.online_model, self.client_model, self.client_weight = modelsel(args, args.device)
        print(self.online_model)
        self.loss_fun = nn.CrossEntropyLoss()
        self.args = args
        self.vaeloaders = {}
        # self.vae_optimizers = [optim.SGD([{'params': self.client_model[idx].parameters()}], lr=args.lr, betas=(0.9, 0.999), weight_decay=1.e-6) for idx in range(args.n_domains)]
        self.vae_optimizers = [optim.SGD([{'params': self.client_model[idx].parameters()}], lr=args.lr, weight_decay=1.e-6) for idx in range(args.n_domains)]
        
        args.sort = ''
        for i in range(args.n_domains):
            args.sort += '%d-' % i
        args.sort = args.sort[:-1]
        self.args = args
        self.csort = [int(item) for item in args.sort.split('-')]
        self.local_traindata_property={}
        self.pre_local = Pre_Vae(self.args)
        self.y_dim = args.n_class
        self.folder_path = './point_save/'
        # self.reshape_zs = []
        # self.reshape_zp = []
        os.makedirs(self.folder_path, exist_ok=True)
        
    def init_model_flag(self, train_loaders, train_data_global_num):
        domain_num = self.args.n_domains

        for client_idx in range(domain_num):
            # train_cls_counts_dict = train_cls_local_counts_dict[client_idx]
            model, train_loader, vae_optimizer = self.client_model[client_idx],train_loaders[client_idx],self.vae_optimizers[client_idx]
            # local_sample_number = train_data_local_num_dict[client_idx]
            for epoch in range(1):
                self.client_model[client_idx]= self.pre_local.ib_vae_train(client_idx, model,
                        train_loader, vae_optimizer, epoch, train_data_global_num)

    def server_aggre(self):
        self.online_model, self.client_model = communication(
            self.args, self.online_model, self.client_model, self.client_weight)
    
    def reset_csort(self, n_domains):
        if self.args.select:
            num_subclients = self.args.num_subclients  
        else:
            num_subclients = self.args.n_domains
       
        if not hasattr(self, 'client_ptr'):
            self.client_ptr = 0

        # 
        all_clients = list(range(n_domains))

        #
        start = self.client_ptr
        end = start + num_subclients
        selected_clients = [all_clients[i % n_domains] for i in range(start, end)]

       
        self.client_ptr = (self.client_ptr + num_subclients) % n_domains

   
        self.args.sort = '-'.join(str(i) for i in selected_clients)
        self.csort = selected_clients
        print(self.csort)
        self.client_weight = [1 / num_subclients for _ in range(num_subclients)]
        return self.csort

    # #ring
    def client_train(self, client_idx, dataloader, round):
 
        if round == 0 and client_idx == 0:
            tvae_model = None
            tbn_model = None
        tidx = client_idx - 1  
        # print(tidx)
        vae_model, train_loader, vae_optimizer, tvae_model = self.client_model[client_idx], dataloader ,self.vae_optimizers[client_idx], self.client_model[tidx]
  
        train_loss, train_acc, self.client_model[client_idx], num_comm_params = self.pre_local.ib_fea_train(client_idx, 
            vae_model, train_loader, vae_optimizer, tvae_model, self.loss_fun, self.args, self.args.device, round)
        if (round+1)%20==0:

            checkpoint = {
                'dataset':  self.args.dataset,
                'niid': self.args.partition_method,
                'alpha': self.args.non_iid_alpha,
                'round': round,  
                'client_idx': client_idx,
                'mean_c': self.pre_local.mean_c,
                'covariance_c': self.pre_local.covariance_c,
                'model_state_dict': self.client_model[client_idx].state_dict(),
                'optimizer_state_dict': self.vae_optimizers[client_idx].state_dict(),
                'loss': train_loss  
            }
    
            filename = f'model_ckpt_{self.args.dataset}_{self.args.partition_method}_{self.args.non_iid_alpha}_{round}_{client_idx}.ckpt'
            file_path = os.path.join(self.folder_path, filename)
          
            torch.save(checkpoint, file_path)
        return num_comm_params
    #fully
    def train_one_client_fully_connected(self, c_idx, dataloader, round):
        device = self.args.device
     
        client_idx = self.csort[c_idx]          
        
        vae_model      = self.client_model[client_idx]
        vae_optimizer  = self.vae_optimizers[client_idx]
        train_loader   = dataloader
     
        if round == 0:
            tvae_model = None
        else:
           
            neighbor_state_dicts = []
            for other_idx in range(len(self.client_model)):
                if other_idx == client_idx:
                    continue
                neighbor_state_dicts.append(self.client_model[other_idx].state_dict())
            if len(neighbor_state_dicts) == 0:
                tvae_model = None
            else:
            
                tvae_model, _ = build_fully_connected_teacher(self, client_idx, submod_path='Mv_img_to_features.1')
                for p in tvae_model.parameters():
                    p.requires_grad_(False)


        train_loss, train_acc, new_model, num_comm_params = self.pre_local.ib_fea_train(
            c_idx,
            vae_model,
            train_loader,
            vae_optimizer,
            tvae_model,            
            self.loss_fun,
            self.args,
            self.args.device,
            round
        )

      
        self.client_model[client_idx] = new_model
        return num_comm_params

    
    def train_one_client_partial(self, c_idx, dataloader, round_):
        device       = self.args.device
        client_idx   = self.csort[c_idx]
        vae_model    = self.client_model[client_idx]
        vae_optimizer= self.vae_optimizers[client_idx]

        
        if getattr(self.args, 'fix_partial_seed', False):
            random.seed(1234 + round_ * 997 + client_idx)

        
        if round_ == 0 and c_idx == 0:
            tvae_model = None
            inher_sd   = {}
        else:
           
            tvae_model, inher_sd = build_partial_connected_teacher(
                self,
                client_idx,
                round_=round_,
                submod_path='Mv_img_to_features.1',
                mode=getattr(self.args, 'partial_mode', 'k'),  # 'k' or 'p'
                k=getattr(self.args, 'partial_k', 3),
                p=getattr(self.args, 'partial_p', 0.3),
                static_graph=getattr(self.args, 'partial_static', False)
            )

 
        train_loss, train_acc, new_model, num_comm_params = self.pre_local.ib_fea_train(
            c_idx,
            vae_model,
            dataloader,
            vae_optimizer,
            tvae_model,
            self.loss_fun,
            self.args,
            device,
            round_
        )

       
        if inher_sd:
            num_comm_params = count_communication_params(inher_sd)

        self.client_model[client_idx] = new_model
        return num_comm_params


    def client_eval(self, c_idx, dataloader, flag):
        if flag:
            train_loss, train_acc, bal_acc = test(
                self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        else:
            train_loss, train_acc, bal_acc = global_test(
            self.client_model[c_idx], dataloader, self.loss_fun, self.args.device)
        return train_loss, train_acc, bal_acc

