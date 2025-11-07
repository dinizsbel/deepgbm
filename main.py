import argparse, os, logging, random, time
import numpy as np
import math
import time
import scipy.sparse
import lightgbm as lgb
import torch
import torch.nn as nn
# import torchvision
from torch.autograd import Variable

from train_models import *
import data_helpers as dh

parser = argparse.ArgumentParser(description = 'DeepGBM Models')
parser.add_argument('-data', type = str, default = 'YAHOO')
parser.add_argument('-model', type = str, default = 'deepgbm')

parser.add_argument('-batch_size', type = int, default = 128)
parser.add_argument('-test_batch_size', type = int, default = 50000)

parser.add_argument('-seed', type = str, default = '1')# '1,2,3,4,5'
parser.add_argument('-log_freq', type = int, default = 100)
parser.add_argument('-test_freq', type = int, default = 1000)

parser.add_argument('-l2_reg', type = float, default = 1e-6)
parser.add_argument('-l2_reg_opt', type = float, default = 5e-4)
# CORREÇÃO: Padrão alterado de 'None' para uma string vazia ''
parser.add_argument('-plot_title', type = str, default = '')

parser.add_argument('-emb_epoch', type = int, default = 1)
parser.add_argument('-emb_lr', type = float, default = 1e-3)
parser.add_argument('-emb_opt', type = str, default = "Adam")

parser.add_argument('-nslices', type = int, default = 10)
parser.add_argument('-ntrees', type = int, default = 100)

parser.add_argument('-tree_layers', type = str, default = "10,5")
parser.add_argument('-cate_layers', type = str, default = "32,32")

parser.add_argument('-maxleaf', type = int, default = 128)
parser.add_argument('-mindata', type = int, default = 40)
parser.add_argument('-tree_lr', type = float, default = 0.15)
parser.add_argument('-embsize', type = int, default = 20)
parser.add_argument('-cate_embsize', type = int, default = 4)

parser.add_argument('-lr', type = float, default = 1e-3)
parser.add_argument('-opt', type = str, default = 'AdamW')

parser.add_argument('-max_epoch', type = int, default = 50)
parser.add_argument('-loss_init', type = float, default = 1.0)
parser.add_argument('-loss_dr', type = float, default = 0.9)

parser.add_argument('-group_method', type = str, default = 'Random')
parser.add_argument('-feature_emb_size', type = int, default = 50)

parser.add_argument('-feat_per_group', type = int, default = 128)
parser.add_argument('-loss_de', type = int, default = 5)
parser.add_argument('-task', type = str, default = 'regression')
parser.add_argument('-kd_type', type = str, default = 'emb')


args = parser.parse_args()
assert(args.nslices <= args.ntrees)

plot_title = args.data + "_" + args.opt + "_s" + str(args.seed) + "_ns" + str(args.nslices) + "_nt" + str(args.ntrees)
plot_title += "_lf" + str(args.maxleaf) 
plot_title += "_lr" +str(args.lr) + "_lde" + str(args.loss_de) + "_ldr" + str(args.loss_dr)
plot_title += "_" + args.model
plot_title += "_emb" + str(args.embsize) + '_fpg' + str(args.feat_per_group)

# Esta linha agora é segura porque args.plot_title é sempre uma string
plot_title += '_' + args.plot_title 

# A concatenação final do group_method
plot_title += '_' + args.group_method

args.seeds = [int(x) for x in args.seed.split(',')]
random.seed(args.seeds[0])
np.random.seed(args.seeds[0])
torch.cuda.manual_seed_all(args.seeds[0])
    
def main():
    # Importação de data_helpers (dh) é assumida antes de main() ou dentro de train_models
    # Se train_models não importar dh, você deve importar dh aqui:
    # from data_helpers import DataHelper
    # dh = DataHelper() 
    
    cate_model_list = ['deepfm', 'pnn', 'wideNdeep', 'lr', 'fm']
    if args.model in cate_model_list:
        cate_data = dh.load_data(args.data+'_cate')
        # designed for fast cateNN
        cate_data = dh.trans_cate_data(cate_data)
        train_cateModels(args, cate_data, plot_title, key="")
    if "gbdt2nn" in args.model:
        num_data = dh.load_data(args.data+'_num')
        train_GBDT2NN(args, num_data, plot_title, key="", kd_type=args.kd_type)
    # main.py - Dentro de def main():

    elif args.model == "deepgbm":
        # 1. Carrega dados numéricos e recebe (train_tuple, test_tuple)
        num_data_packed = dh.load_data(args.data+'_num') 
        
        # *********** CORREÇÃO CRÍTICA AQUI (Desempacotamento) ***********
        # Desempacota os 2 tuplos em 4 arrays, ignorando o feature_sizes nos dados numéricos.
        # num_data_packed = ((trn_x, trn_y, sizes), (vld_x, vld_y, sizes))
        (trn_x_num, trn_y_num, _), (vld_x_num, vld_y_num, _) = num_data_packed
        
        # Empacota em um único tuplo de 4 arrays soltos, como train_DEEPGBM espera
        num_data = (trn_x_num, trn_y_num, vld_x_num, vld_y_num)
        # *******************************************************************
        
        # 2. Carrega e transforma dados categóricos
        cate_data = dh.load_data(args.data+'_cate')
        cate_data = dh.trans_cate_data(cate_data) # Esta chamada agora funciona!
    
        # 3. Chama a função de treino com 4 arrays numéricos e 2 tuplos categóricos
        train_DEEPGBM(args, num_data, cate_data, plot_title, key="")
    elif args.model == 'd1':
        num_data = dh.load_data(args.data+'_num')
        cate_data = dh.load_data(args.data+'_cate')
        # designed for fast cateNN
        cate_data = dh.trans_cate_data(cate_data)
        train_D1(args, num_data, cate_data, plot_title, key="")
if __name__ == '__main__':
    main()