import argparse
import os
import numpy as np


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch_image_classification', type=int, default=0, help="test pasnr")
    parser.add_argument('--parti', type=int, default=1)
    parser.add_argument('--data_dir', type=str, default='../Data/', help="direction of dataset")
    parser.add_argument('--alg', type=str, default='fedlearn',
                        help='Algorithm to choose: [fedlearn| fed_cvae|fedme_no| fedfed| base |fednova| fedavg | fedbn | fedprox | fedap | metafed |expert | fedgrab]')
    parser.add_argument('--backbone_type', type=str, default='resnet18', help='learngene|cvae|no| resnet18| fedme | resnet32 | bbn_res32_cifar | resnet|AlexNet|expert')
    parser.add_argument('--datapercent', type=float,
                        default=1e-1, help='data percent to use')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        help='[SVHN| vlcs | pacs | officehome | pamap | covid | medmnist | cifar10 | cifar100 |Tiny-ImageNet-200')
    parser.add_argument('--n_class', type=int, default=10, help='number of classes')
    parser.add_argument('--select', type=int, default=1, help='SELECT CLIENTS ON PER ROUND')
    

    parser.add_argument('--topo', type=str, default='ring', help='fully | parti , inherit the encoder')
    
    parser.add_argument('--flag', type=int, default=1, help='flag')
    parser.add_argument('--inherit', type=str, default='fc', help='fc | enc , inherit the encoder')
    parser.add_argument('--inher_b', type=float, default=0.5, help='inherit the encoder beta')
    parser.add_argument('--imgadpy', type=int, default=1, help='imgadpy')
    
    parser.add_argument('--root_dir', type=str, default='/root/data1/sec/data/', help='data path')
    parser.add_argument('--save_path', type=str, default='./cks/', help='path to save the checkpoint')
    # parser.add_argument('--device', type=str, default='cuda', help='[cuda | cpu]')
    parser.add_argument('--gpu', type=int, default=1, help="GPU ID, -1 for CPU")
    parser.add_argument('--batch', type=int, default=16, help='batch size')
    parser.add_argument('--iters', type=int, default=5, help='iterations for communication')
    parser.add_argument('--un_iters', type=int, default=1, help='untrained iterations for communication')
    
    parser.add_argument('--localtrain', type=int, default=1, help='iterations for local train')
    parser.add_argument('--train_gene', type=int, default=1, help='iterations for local train')

    parser.add_argument('--VAE_d', type=int, default=32, help='')
    parser.add_argument('--VAE_z', type=int, default=2048, help='')
    parser.add_argument('--VAE_alpha', type=float, default=2.0, help='')
    
    parser.add_argument('--VAE_std1', type=float, default=0.15, help='')
    parser.add_argument('--VAE_std2', type=float, default=0.25, help='')
    parser.add_argument('--VAE_x_ce', type=float, default=0.4, help='')
    parser.add_argument('--VAE_mean', type=float, default=0, help='')
    
    
    parser.add_argument('--VAE_aug_batch_size', type=int, default=16, help='')
    parser.add_argument('--model_input_channels', type=int, default=3, help='')
    parser.add_argument('--model_output_dim', type=int, default=10, help='')
    parser.add_argument('--noise_type', type=str, default='Gaussian', help='Gaussian or Laplace')
    parser.add_argument('--VAE_re', type=float, default=5.0, help='')
    parser.add_argument('--VAE_ce', type=float, default=2.0, help='')
    parser.add_argument('--VAE_kl', type=float, default=0.005, help='')
    parser.add_argument('--t_kl', type=float, default=0.005, help='')
    parser.add_argument('--VAE_mi', type=float, default=0.5, help='')
    parser.add_argument('--gm', type=float, default=0.5, help='')
    parser.add_argument('--adv', type=float, default=1, help='')
    parser.add_argument('--adv_u', type=float, default=1, help='')

    parser.add_argument('--with_classifier', type=int, default=1, help='classifier resnet18 / latent')
    parser.add_argument('--VAE_adaptive', action='store_false', help='Disable VAE adaptive mode')
    parser.add_argument('--VAE_curriculum', action='store_false', help='Disable VAE curriculum mode')
    parser.add_argument('--training_type', type=str, default='bn_resnet', help='')
    parser.add_argument('--model_name', type=str, default='resnet18', help='classifier resnet18 / latent')
    
    parser.add_argument('--partition_method', type=str, default='noniid-#label10', help='"noniid-#label4"|hetero')
    parser.add_argument('--data_load_num_workers', type=int, default=8, help='')
    parser.add_argument('--data_sampler', type=str, default='random', help='')
    parser.add_argument('--dataset_load_image_size', type=int, default=32, help='')
    parser.add_argument('--dataset_aug', type=str, default='default', help='')

    parser.add_argument('--alpha', type=float, default=0., help='')

    parser.add_argument('--lr', type=float, default=0.0001, help='learning rate')
    parser.add_argument('--resnet_lr', type=float, default=0.01, help='learning rate')
    parser.add_argument('--n_clients', type=int, default=20, help='number of clients')
    parser.add_argument('--n_domains', type=int, default=20, help='number of clients')
    parser.add_argument('--num_subclients', type=int, default=10)
    parser.add_argument('--non_iid_alpha', type=float, default=0.1, help='data split for label shift')
    parser.add_argument('--partition_data', type=str, default='non_iid_dirichlet', help='partition data way')
    parser.add_argument('--plan', type=int, default=1, help='choose the feature type')
    parser.add_argument('--pretrained_iters', type=int, default=150, help='iterations for pretrained models')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--wk_iters', type=int, default=1, help='optimization iters in local worker between communication')
    parser.add_argument('--nosharebn', action='store_true', help='not share bn')
    parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
    parser.add_argument('--imb_factor', default=1, type=float, help='IF, imbalance factor')
    parser.add_argument('--train_size', default=0.6, type=float, help='dataset trainsize')
    parser.add_argument('--valid_size', default=0.2, type=float, help='dataset validsize')
    parser.add_argument('--test_size', default=0.2, type=float, help='dataset testsize')
    parser.add_argument('--distance', default='MSE', type=str, help='KL | MSE')
    parser.add_argument('--add_extra_info', default='true', type=str)
    parser.add_argument('--return_expert_losses', default='true', type=str)
    
    parser.add_argument('--tau', type=float, default='1', help='fedntd')
    parser.add_argument('--beta', type=float, default='1', help='fedntd')
    
    path_dir = os.path.dirname(__file__)
    parser.add_argument('--path_cifar10', type=str, default=os.path.join(path_dir, 'data/CIFAR10/'))
    parser.add_argument('--path_cifar100', type=str, default=os.path.join(path_dir, 'data/CIFAR100/'))
    
    # model parameter
    
    parser.add_argument('--net_type', type=str, default='bbn_mix', help='model')
    parser.add_argument('---moduletype', type=str, default='GAP', help='Global Average pooling, Widely used in ResNet, Inception, DenseNet, etc.')
    parser.add_argument('--classifier', type=str, default='FC', help='classifier')
    parser.add_argument('--tmodel', type=str, default='all', help='orign | revise | all')
    
    # algorithm-specific parameters
    parser.add_argument('--mu', type=float, default=1e-3,
                        help='The hyper parameter for fedprox')
    parser.add_argument('--T', type=float, default=2.0,
                        help='')
    parser.add_argument('--threshold', type=float, default=1.1,
                        help='threshold to use copy or distillation, hyperparmeter for metafed')
    parser.add_argument('--lam', type=float, default=0.5,
                        help='init lam, hyperparmeter for metafed')
    parser.add_argument('--model_momentum', type=float,
                        default=0.5, help='hyperparameter for fedap')
    parser.add_argument('--num_of_feature', type=int, default=100, help='hyperparameter for creff')
    # args = parser.parse_args(args=[])  

    # Dispfl
    parser.add_argument('--dense_ratio', type=float, default=0.5,
                        help='local density ratio')
    parser.add_argument('--lr_decay', type=float, default=0.998, metavar='LR_decay',
                        help='learning rate decay')
    parser.add_argument("--cs", type = str, default='full')  
    parser.add_argument('--wd', help='weight decay parameter', type=float, default=5e-4)                  
    args = parser.parse_args()
    return args