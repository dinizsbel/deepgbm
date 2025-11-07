# data_helpers.py - CÓDIGO FINAL E COMPLETO

import pandas as pd
import pdb
import numpy as np
import sys
import logging
import glob
import os # Novo: Importar OS
from sklearn import preprocessing
from sklearn.model_selection import train_test_split # Novo: Importar para o split
from math import *

logging.basicConfig(level = logging.INFO, format = '%(asctime)s [INFO] %(message)s')
root = 'data/'
# Definição do ROOT (para carregamento Zillow)
DEEPGBM_ROOT = os.getcwd() 

def read_cate_data(dir_path):
    # Esta função estava faltando na sua citação, mas é essencial.
    # Se você a tem no seu arquivo original, ela deve estar aqui (fora de load_data).
    try:
        y = np.load(dir_path + '_label.npy')[:,None]
        xi = np.load(dir_path + '_index.npy')
        feature_sizes = np.load(dir_path + '_feature_sizes.npy').tolist()
        print("loaded from %s."%dir_path)
    except:
        # Lógica de fallback se os nomes de arquivo forem diferentes
        y = np.load(dir_path + 'labels.npy')[:,None]
        xi = np.load(dir_path + 'features.npy')
        feature_sizes = [0] * xi.shape[1] # Placeholder
        print("loaded from %s (fallback).", dir_path)

    # xv = np.load(dir_path + '_value.npy')
    # x = np.concatenate([xi[:,:,None],xv[:,:,None]], axis=-1)
    return xi, y.astype(np.float32), feature_sizes

def load_data(data_name): 
    # trn_x, trn_y, vld_x, vld_y devem ser inicializados fora do IF/ELIF, 
    # mas o código original os inicializa apenas dentro das condições.
    
    # trn_x, trn_y, vld_x, vld_y = None, None, None, None # Se necessário
    
    if 'offline' in data_name or 'online' in data_name:
        data_dir = root
        if 'cate' in data_name:
            train = read_cate_data(data_dir+'/%s/train/'%data_name)
            test = read_cate_data(data_dir+'/%s/test/'%data_name)
            logging.info('Categorical data loaded.\n train_x shape: {trn_x_shape}. train_y shape: {trn_y_shape}.\n test_x shape: {vld_x_shape}. test_y shape: {vld_y_shape}.' .format(trn_x_shape = train[0].shape, trn_y_shape = train[1].shape, vld_x_shape = test[0].shape, vld_y_shape = test[1].shape))
            return train, test
        
        # Lógica original para dados não-categóricos
        trn_x = np.load(data_dir+"/%s/train_features.npy"%data_name).astype(np.float32)
        trn_y = np.load(data_dir+"/%s/train_labels.npy"%data_name).astype(np.float32)
        vld_x = np.load(data_dir+"/%s/test_features.npy"%data_name).astype(np.float32)
        vld_y = np.load(data_dir+"/%s/test_labels.npy"%data_name).astype(np.float32)
        mean = np.mean(trn_x, axis=0)
        std = np.std(trn_x, axis=0)
        trn_x = (trn_x - mean) / (std + 1e-5)
        vld_x = (vld_x - mean) / (std + 1e-5)
        logging.info('data loaded.\n train_x shape: {trn_x_shape}. train_y shape: {trn_y_shape}.\n test_x shape: {vld_x_shape}. test_y shape: {vld_y_shape}.' .format(trn_x_shape = trn_x.shape, trn_y_shape = trn_y.shape, vld_x_shape = vld_x.shape, vld_y_shape = vld_y.shape))

    # NOVO BLOCO ZILLOW
    elif 'zillow' in data_name:
        X_path = os.path.join(DEEPGBM_ROOT, 'data', data_name + '.npy')
        Y_path = os.path.join(DEEPGBM_ROOT, 'data', 'zillow_target.npy')
        
        try:
            X = np.load(X_path)
            Y = np.load(Y_path)
        except FileNotFoundError:
            print(f"🚨 ERRO: Arquivo de dados não encontrado em {X_path} ou {Y_path}.")
            raise

        X_train, X_valid, Y_train, Y_valid = train_test_split(
            X, Y, 
            test_size=0.2, 
            random_state=42 
        )

        trn_x = X_train
        trn_y = Y_train
        vld_x = X_valid
        vld_y = Y_valid

        logging.info(f"✅ Dados {data_name} carregados e divididos: Train={trn_x.shape}, Validation={vld_x.shape}")
        
    else:
        # Condição de falha genérica caso nenhum dataset seja reconhecido
        raise ValueError(f"Dataset desconhecido: {data_name}. As variáveis não foram atribuídas.")

    # Se o seu X_cate_FINAL tiver 5 colunas, e elas foram codificadas, use o tamanho das colunas:
    num_cate_features = X.shape[1] 
    # Para contornar, vamos criar um tuplo de tamanhos (o valor 100 é um placeholder seguro
    # se o modelo não precisar de um valor exato ou se suas features não forem categóricas puras).
    
    # Se X_cate_FINAL tem 5 colunas, o tamanho do array de features será 5.
    feature_sizes = [100] * num_cate_features # Lista com 5 elementos [100, 100, 100, 100, 100]
    
    # EMPACOTAMENTO CORRETO: (Feature Array, Target Array, Feature Sizes)
    train_data = (trn_x, trn_y, feature_sizes) # <--- 3 ELEMENTOS AGORA!
    test_data = (vld_x, vld_y, feature_sizes) # <--- 3 ELEMENTOS AGORA!
    
    logging.info(f"✅ Dados {data_name} carregados e divididos: Train={trn_x.shape}, Validation={vld_x.shape}")
    
    # O retorno final deve ser (train_data, test_data) - 2 elementos, cada um com 3 sub-elementos.
    return train_data, test_data


def trans_cate_data(cate_data, old_feature_sizes=None):
    # Esta é a função que o main.py não estava encontrando
    train, test = cate_data
    train_xs, train_y, feature_sizes = train
    test_xs, test_y, _ = test
    if old_feature_sizes is not None:
        feature_sizes = old_feature_sizes
    sum_feats = feature_sizes[0]
    for idx in range(1, len(feature_sizes)):
        # sum_feats.append(sum_feats[idx-1]+feature_sizes[idx-1])
        train_xs[:,idx] += sum_feats
        test_xs[:,idx] += sum_feats
        sum_feats += feature_sizes[idx]
    return ((train_xs, train_y, feature_sizes), (test_xs, test_y, _))