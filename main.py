# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from genericpath import exists
import os
import numpy as np
import torch
import argparse
from options import args_parser
from utils.config import img_param_init, set_random_seed
from utils.evalandprint import evalandprint
from alg import algs
from utils.log import Logger
import openpyxl
import torch.nn as nn
import copy
from dataset.build import load_data, aug_dataset,get_global_dataset
import time
import config
from torch.utils.data import ConcatDataset, DataLoader
# from data_preprocessing.utils import aug_dataset

if __name__ == '__main__':
    args = args_parser()
    if args.dataset in ['vlcs', 'pacs', 'officehome']:
        dataset_config = getattr(config, args.dataset)
        args_dict = args.__dict__
        args_dict['data_dir'] = '{}{}'.format(args.data_dir, dataset_config['data_dir'])

        for key in dataset_config.keys():
            if key in args_dict.keys():
                continue
            else:
                args_dict[key] = dataset_config[key]
        args = argparse.Namespace(**args_dict)
    args.device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    
    torch.cuda.set_device(args.gpu) ## Setting cuda on GPU 
    args.random_state = np.random.RandomState(1)
    set_random_seed(args.seed)

    logger = Logger('../pr/'+str(args.seed) + '_' +args.dataset + '_' + args.alg+'_'+args.partition_method+'_'+ args.tmodel + '_' + str(args.batch) + '_' + str(args.iters) + '_'  + \
                    str(args.n_domains) + '_' + str(args.n_domains) + '_' + str(args.non_iid_alpha)+ '_' +
                    str(args.threshold)+'_' + str(args.imb_factor)+'_'+ str(args.train_size)+'_'+str(args.localtrain)+'_'+ str(args.flag)+'_'+ str(args.inherit)
                    +'_'+ str(args.distance)+'_'+ str(args.lr)+'_'+ str(args.t_kl)+'_'+ args.inherit+'_'+str(args.train_gene)+'_'+str(args.with_classifier) 
                    +'_'+ str(args.gm)+'_'+ str(args.VAE_x_ce)+'_'+ str(args.adv)+'_'+ str(args.adv_u)+'_'+ str(args.resnet_lr)+'_'+\
                    args.noise_type+'_'+str(args.VAE_std1)+'_'+str(args.inher_b)+'_'+str(args.parti)+'_'+'.txt')
   
    train_data_global_num = 0
    print("alg, dataset, tmodel: {}, {}, {}".format(args.alg, args.dataset, args.tmodel))
    print("batch, iters, localtrain,  n_domains, n_domains: {},{},{},{}".format(args.batch, args.iters, args.localtrain, args.n_domains, args.n_domains))
    print("non_iid_alpha, lr, imb_factor, distance: {},{},{},{}".format(args.non_iid_alpha, args.lr, args.imb_factor, args.distance))
    print("train,valid,test: {},{},{}".format(args.train_size, args.valid_size, args.test_size))
    train_loaders, aug_vae_dataloader = {}, {}

    if args.dataset in ['vlcs', 'pacs', 'officehome']:
        client_test_per = {}
        args = img_param_init(args)
        args.n_domains = 4
        datasets = []
        dataset_train_loader, dataset_train_len, dataset_test_loader, dataset_test_len = get_global_dataset(args)
        
        for domain_name, domain_idx in enumerate(args.domains):
            train_loaders[domain_name] = dataset_train_loader[domain_idx][0]
            client_test_per[domain_name] = dataset_test_loader[domain_idx][0]
            train_data_global_num += dataset_train_len[domain_idx][0]
            datasets.append(dataset_test_loader[domain_idx][0].dataset)


        combined_dataset = ConcatDataset(datasets)
        data_global_test = DataLoader(combined_dataset, batch_size=32, shuffle=True)
            
    exp_folder = f'fed_{args.dataset}_{args.alg}_{args.datapercent}_{args.non_iid_alpha}_{args.mu}_{args.model_momentum}_{args.plan}_{args.lam}_{args.threshold}_{args.iters}_{args.wk_iters}'
    if args.nosharebn:
        exp_folder += '_nosharebn'
    args.save_path = os.path.join(args.save_path, exp_folder)
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    SAVE_PATH = os.path.join(args.save_path, args.alg)

    if args.dataset not in ['vlcs', 'pacs', 'officehome']:
        train_data_global_num, test_data_global_num, train_data_global_dl, data_global_test, train_data_local_num_dict, \
        test_data_local_num_dict, test_loaders, train_data_local_ori_dict, train_targets_local_ori_dict, class_num, \
        client_test_per, other_params = load_data(load_as="training", args=args, process_id=0, mode="standalone", task="federated", data_efficient_load=True,
                                 dirichlet_balance=False, dirichlet_min_p=None,dataset=args.dataset, datadir=args.root_dir,
                                 partition_method=args.partition_method, partition_alpha=args.non_iid_alpha,
                                 client_number=args.n_domains, batch_size=args.batch, num_workers=args.data_load_num_workers,
                                 data_sampler=args.data_sampler,resize=args.dataset_load_image_size, augmentation=args.dataset_aug)

        train_cls_local_counts_dict = other_params['train_cls_local_counts_dict']
        client_dataidx_map = other_params['client_dataidx_map'] 
        print(client_dataidx_map[10][250:499])
        print(train_cls_local_counts_dict)

        for client_index in range(args.n_domains):
            train_loaders[client_index], aug_vae_dataloader[client_index] = aug_dataset(args, train_data_local_ori_dict[client_index], train_targets_local_ori_dict[client_index])
    start_iter = 0
    algclass = algs.get_algorithm_class(args.alg)(args)

    print('Model Initialization Training Stage')
    al_test, al_baltest, al_globals_test, al_glo_bal_acc = [],[],[],[]
    all_epoch_time = 0
    
    for a_iter in range(start_iter, args.iters):
        select_clients = algclass.reset_csort(args.n_domains)
        sum_comm_params = 0
        start_time = time.time()
        print(f"============ Train round {a_iter} ============")

        for client_idx in algclass.csort:
            if args.alg == 'fedwsl':
                sum_comm_params += algclass.client_train(client_idx,train_cls_local_counts_dict[client_idx], train_loaders[client_idx], a_iter)
            else:
                sum_comm_params += algclass.client_train(client_idx, train_loaders[client_idx], a_iter)
    
        
        print('&&&&&&&&&&&&&&&&&&&&&&&&')

        if args.alg == 'fednova':
            algclass.server_aggre(train_loaders)
        elif args.alg == 'fedavg':
            algclass.server_aggre()
        elif args.alg != 'fedib' and args.alg != 'fedwsl' and args.alg != 'fedfed' and args.alg != 'base' and args.alg != 'dispfl'and args.alg != 'fedme_no'and args.alg != 'fed_cvae'and args.alg != 'FedPGP' and args.alg != 'fedlearn'and args.alg != 'fed_causal':
            algclass.server_aggre()
        end_time = time.time()  
        epoch_time = end_time - start_time
        
        print(f"****************** Train round {epoch_time} *****************")
        all_epoch_time += epoch_time  
        if args.dataset in ['vlcs', 'pacs', 'officehome']:
            test, baltest, globals_test, glo_bal_acc = evalandprint(args, algclass, client_test_per, a_iter, data_global_test)
        else:
            test, baltest, globals_test, glo_bal_acc = evalandprint(args, algclass, client_test_per, a_iter, data_global_test)
        print(test)
        print(baltest)
        print(globals_test)
        al_test.append(test)
        al_baltest.append(baltest)
        al_globals_test.append(globals_test)
        al_glo_bal_acc.append(glo_bal_acc) 
        com_param = sum_comm_params / (1024 * 1024)
        print(com_param)
        
    
    mean_test = np.mean(al_test[-10:])
    mean_baltest = np.mean(al_baltest[-10:])
    mean_globals_test = np.mean(al_globals_test[-10:])
    mean_glo_bal_acc = np.mean(al_glo_bal_acc[-10:])

    print("al_test:", al_test)
    print("al_baltest:", al_baltest)
    print("al_globals_test:", al_globals_test)
    print("al_glo_bal_acc:", al_glo_bal_acc)
    print(f"mean_test: {mean_test}, mean_baltest: {mean_baltest}, mean_globals_test: {mean_globals_test}, mean_glo_bal_acc: {mean_glo_bal_acc}")
    logger.reset()

if isinstance(com_param, torch.Tensor):
    com_param = com_param.item()

file_path = './icml_re/'+str(args.localtrain)+'_'+str(args.iters)+'_'+str(args.n_domains)+'_'+str(args.dataset)+'_'+str(args.imb_factor)+'_'+ args.partition_method+'.xlsx'
if os.path.exists(file_path):
    workbook = openpyxl.load_workbook(file_path)
    sheet = workbook.active
    last_row = sheet.max_row
    new_row = last_row + 1
    sheet.insert_rows(new_row)
    insert = [args.alg, str(mean_test*100.0), str(mean_baltest*100.0),
    str(mean_globals_test), str(mean_glo_bal_acc),str(epoch_time), str(all_epoch_time), str(args.lr),
    args.partition_method, str(args.flag), str(args.t_kl), str(args.non_iid_alpha), str(com_param),
    str(args.localtrain),str(args.with_classifier),str(args.gm),str(args.VAE_x_ce), str(args.adv)]

    for i in range(len(insert)):
        sheet.cell(row = new_row, column = i+1).value = insert[i]
    
    workbook.save(file_path)
else:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet['A1'] = 'Methods'
    sheet['B1'] = 'mean_test'
    sheet['C1'] = 'mean_baltest'
    sheet['D1'] = 'mean_globals_test'
    sheet['E1'] = 'mean_glo_bal_acc'
    sheet['F1'] = 'last_epoch_time'
    sheet['G1'] = 'all_epoch_time'
    sheet['H1'] = 'lr'
    sheet['I1'] = 'Non-iid'
    sheet['J1'] = 'inheri'
    sheet['K1'] = 'kd'
    sheet['L1'] = 'non_iid_alpha'
    sheet['M1'] = 'com_param'
    sheet['N1'] = 'localtrain'
    sheet['O1'] = 'classifier'
    sheet['P1'] = 'gm_loss'
    sheet['Q1'] = 'noise'
    sheet['R1'] = 'adv_loss'


    sheet.append([args.alg, str(mean_test*100.0), str(mean_baltest*100.0),
    str(mean_globals_test), str(mean_glo_bal_acc),str(epoch_time), str(all_epoch_time), str(args.lr),
    args.partition_method, str(args.flag), str(args.t_kl), str(args.non_iid_alpha), str(com_param), 
    str(args.localtrain),str(args.with_classifier),str(args.gm), str(args.VAE_x_ce), str(args.adv)])
    workbook.save(file_path)

